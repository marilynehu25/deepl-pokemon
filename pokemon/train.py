"""Entraînement et évaluation, communs à toutes les étapes."""
from __future__ import annotations

import copy
import json
import math
import os
import platform
import random
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from .data import class_names, family, find_data_dir, load_splits, make_loaders
from .models import build_model, count_params


@dataclass
class Config:
    name: str
    model: str = "simple_cnn"
    model_kwargs: dict = field(default_factory=dict)  # ex. {"widths": (32, 64, 128, 256, 512)}
    pretrained: bool = True
    dropout: float = 0.3
    epochs: int = 60
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    warmup_epochs: int = 3
    grad_clip: float = 0.0           # 0 : pas de clipping (la norme du gradient est enregistrée dans tous les cas)
    aug: str = "standard"            # none | light | standard
    stats: str = "auto"              # imagenet | train | auto (train pour simple_cnn, imagenet sinon)
    img_size: int = 224
    seed: int = 0
    eval_test: bool = False          # ne regarder le test qu'une fois les choix faits sur la val
    num_workers: int = -1            # -1 : min(4, nombre de CPU)
    out_dir: str = "runs"
    log_every: int = 5


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(model: nn.Module, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Logits (n, C) et étiquettes (n,) sur tout le loader."""
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits.append(model(x.to(device, non_blocking=True)).float().cpu())
        labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


# --------------------------------------------------------------------------- métriques

def metrics_from_logits(logits: np.ndarray, labels: np.ndarray, classes: list[str] | None = None) -> dict[str, float]:
    """Toutes les métriques globales d'un split : précision (top-k, macro, pondérée), qualité des
    probabilités (loss, calibration, Brier, entropie) et, si classes est fourni, erreurs par famille d'évolution."""
    n, C = logits.shape
    t = torch.from_numpy(logits).float()
    probs = torch.softmax(t, 1).numpy()
    pred, conf = probs.argmax(1), probs.max(1)
    correct = pred == labels
    p_true = probs[np.arange(n), labels]
    rank = (probs > p_true[:, None]).sum(1)  # rang du vrai label (0 = prédit en premier)
    mp, mr, mf, _ = precision_recall_fscore_support(labels, pred, labels=range(C), average="macro", zero_division=0)

    # Calibration : écart moyen entre confiance et accuracy, par tranche de confiance (15 tranches)
    bins = np.minimum((conf * 15).astype(int), 14)
    ece = sum(abs(correct[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean()
              for b in range(15) if (bins == b).any())
    onehot = np.eye(C)[labels]

    m = {"n": n,
         "loss": F.cross_entropy(t, torch.from_numpy(labels).long()).item(),
         "acc": correct.mean(),
         "top3": (rank < 3).mean(), "top5": (rank < 5).mean(), "top10": (rank < 10).mean(),
         "mean_rank": rank.mean() + 1, "median_rank": np.median(rank) + 1,
         "macro_precision": mp, "macro_recall": mr, "macro_f1": mf,  # macro_recall = balanced accuracy
         "weighted_f1": f1_score(labels, pred, average="weighted", zero_division=0),
         "mean_prob_true": p_true.mean(),
         "mean_conf": conf.mean(),
         "mean_conf_correct": conf[correct].mean() if correct.any() else np.nan,
         "mean_conf_wrong": conf[~correct].mean() if (~correct).any() else np.nan,
         "ece": ece,
         "brier": ((probs - onehot) ** 2).sum(1).mean(),
         "entropy": -(probs * np.log(probs + 1e-12)).sum(1).mean(),
         "n_classes_predicted": len(np.unique(pred))}
    if classes is not None:
        fam_t = np.array([family(classes[k]) for k in labels], dtype=object)
        fam_p = np.array([family(classes[k]) for k in pred], dtype=object)
        same = fam_t == fam_p
        m["family_acc"] = same.mean()  # bonne famille d'évolution (bonne classe incluse)
        m["err_same_family"] = same[~correct].mean() if (~correct).any() else np.nan  # part des erreurs dans la famille
    return {k: float(v) for k, v in m.items()}


def per_class_table(logits: np.ndarray, labels: np.ndarray, classes: list[str]) -> pd.DataFrame:
    """Une ligne par classe : effectif, précision, rappel, F1, confiance, confusion la plus fréquente."""
    C = len(classes)
    probs = torch.softmax(torch.from_numpy(logits).float(), 1).numpy()
    pred = probs.argmax(1)
    p, r, f, support = precision_recall_fscore_support(labels, pred, labels=range(C), zero_division=0)
    cm = confusion_matrix(labels, pred, labels=range(C))
    off = cm.copy()
    np.fill_diagonal(off, 0)
    top = off.argmax(1)
    p_true = probs[np.arange(len(labels)), labels]
    return pd.DataFrame({
        "class": classes, "family": [family(c) for c in classes], "support": support,
        "n_predicted": cm.sum(0), "precision": p, "recall": r, "f1": f,
        "mean_prob_true": [p_true[labels == k].mean() if (labels == k).any() else np.nan for k in range(C)],
        "top_confusion": [classes[j] if off[k, j] else "" for k, j in enumerate(top)],
        "top_confusion_count": off[np.arange(C), top],
        "errors_same_family": [sum(off[k, j] for j in range(C) if family(classes[j]) == family(classes[k]))
                               for k in range(C)]})


def evaluate(model: nn.Module, loader, device: torch.device, classes: list[str] | None = None) -> dict[str, float]:
    return metrics_from_logits(*predict(model, loader, device), classes)


# --------------------------------------------------------------------------- entraînement

def _optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    # Pas de weight decay sur les biais et les paramètres de normalisation
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim <= 1]
    return torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)


def _scheduler(opt, cfg: Config, steps_per_epoch: int):
    """Montée linéaire pendant warmup_epochs, puis décroissance en cosinus jusqu'à 0."""
    warmup, total = cfg.warmup_epochs * steps_per_epoch, cfg.epochs * steps_per_epoch

    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def _stats_for(cfg: Config) -> str:
    return cfg.stats if cfg.stats != "auto" else ("train" if cfg.model == "simple_cnn" else "imagenet")


def run(cfg: Config, verbose: bool = True) -> dict:
    """Entraîne selon cfg et garde les poids du meilleur epoch en val.

    Enregistre dans out_dir/name :
      history.csv          une ligne par epoch (optimisation, train, toutes les métriques val, temps, mémoire)
      preds_<split>.csv    une ligne par image ; logits_<split>.npy : logits bruts
      per_class_<split>.csv, confusion_<split>.csv
      metrics.json, model.pt
    pour les splits train_eval (train sans augmentation), val, et test si eval_test ; et ajoute une ligne
    à out_dir/results.csv (configuration + infos du run + métriques finales de chaque split).

    Renvoie un dict : config, history, train_eval, val (et test), info, classes, model (meilleurs poids, sur CPU).
    """
    seed_everything(cfg.seed)
    device = get_device()
    workers = cfg.num_workers if cfg.num_workers >= 0 else min(4, os.cpu_count() or 1)
    t_start = time.time()

    df = load_splits()
    classes = class_names(df)
    splits = ("train", "train_eval", "val") + (("test",) if cfg.eval_test else ())
    loaders = make_loaders(df, find_data_dir(), classes, cfg.batch_size, cfg.aug, _stats_for(cfg), cfg.img_size,
                           workers, seed=cfg.seed, splits=splits)

    model = build_model(cfg.model, len(classes), cfg.pretrained, cfg.dropout, **cfg.model_kwargs).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = _optimizer(model, cfg)
    sched = _scheduler(opt, cfg, len(loaders["train"]))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if verbose:
        print(f"[{cfg.name}] {cfg.model} · {count_params(model) / 1e6:.2f} M paramètres · {device} · "
              f"{len(loaders['train'].dataset)} images d'entraînement")

    history, best_acc, best_state, best_epoch = [], -1.0, None, -1
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        t_ep = time.time()
        model.train()
        tot_loss = tot_nll = 0.0
        tot_ok = tot_top5 = n = 0
        grad_norms, skipped = [], 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                out = model(x)
                loss = criterion(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip if cfg.grad_clip > 0 else float("inf"))
            if torch.isfinite(gn):
                grad_norms.append(gn.item())
            else:
                skipped += 1  # étape ignorée par le GradScaler (dépassement en précision mixte)
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():
                out = out.float()
                tot_loss += loss.item() * len(y)
                tot_nll += F.cross_entropy(out, y, reduction="sum").item()
                tot_ok += (out.argmax(1) == y).sum().item()
                tot_top5 += (out.topk(5, 1).indices == y[:, None]).any(1).sum().item()
                n += len(y)
        train_time_ep = time.time() - t_ep
        t_val = time.time()
        val = evaluate(model, loaders["val"], device, classes)
        with torch.no_grad():
            wnorm = torch.sqrt(sum((p.float() ** 2).sum() for p in params)).item()
        history.append({
            "epoch": epoch, "lr": opt.param_groups[0]["lr"],
            "train_loss": tot_loss / n,     # loss optimisée (avec label smoothing)
            "train_nll": tot_nll / n,       # cross-entropy sans label smoothing, comparable à val_loss
            "train_acc": tot_ok / n, "train_top5": tot_top5 / n,
            "grad_norm_mean": float(np.mean(grad_norms)) if grad_norms else np.nan,
            "grad_norm_max": float(np.max(grad_norms)) if grad_norms else np.nan,
            "amp_skipped_steps": skipped, "weight_norm": wnorm,
            **{f"val_{k}": v for k, v in val.items()},
            "gap_acc": tot_ok / n - val["acc"],
            "epoch_time_s": train_time_ep, "val_time_s": time.time() - t_val, "elapsed_s": time.time() - t0,
            "gpu_mem_peak_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else np.nan})
        if val["acc"] > best_acc:
            best_acc, best_epoch = val["acc"], epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        if verbose and (epoch % cfg.log_every == 0 or epoch in (1, cfg.epochs)):
            h = history[-1]
            print(f"  epoch {epoch:3d} | train loss {h['train_loss']:.3f} acc {h['train_acc']:.3f} | "
                  f"val loss {h['val_loss']:.3f} acc {h['val_acc']:.3f} f1 {h['val_macro_f1']:.3f} | "
                  f"{h['elapsed_s']:.0f} s")
    train_time = time.time() - t0
    hist = pd.DataFrame(history)

    model.load_state_dict(best_state)
    n_params = count_params(model)
    info = {
        "commit": git_commit(), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__, "python": platform.python_version(),
        "n_params": n_params, "model_size_mb": sum(v.numel() * v.element_size() for v in best_state.values()) / 2**20,
        "n_train": len(loaders["train"].dataset), "n_val": len(loaders["val"].dataset),
        "steps_per_epoch": len(loaders["train"]),
        "best_epoch": best_epoch, "epochs_run": len(hist),
        "best_val_loss": float(hist.val_loss.min()), "best_val_loss_epoch": int(hist.val_loss.idxmin() + 1),
        "last_val_acc": float(hist.val_acc.iloc[-1]), "last_train_acc": float(hist.train_acc.iloc[-1]),
        "train_acc_at_best": float(hist.train_acc.iloc[best_epoch - 1]),
        "train_time_min": train_time / 60, "train_img_per_s": len(loaders["train"].dataset) * len(hist) / train_time,
        "gpu_mem_peak_mb": float(hist.gpu_mem_peak_mb.max()),
    }
    result = {"config": asdict(cfg), "history": hist, "classes": classes, "info": info}
    out = Path(cfg.out_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    hist.to_csv(out / "history.csv", index=False)
    torch.save(best_state, out / "model.pt")

    for split in splits[1:]:
        t_inf = time.time()
        logits, labels = predict(model, loaders[split], device)
        info[f"{split}_infer_img_per_s"] = len(labels) / (time.time() - t_inf)
        _record_split(result, split, logits, labels, loaders[split].dataset.ids)
    info["total_time_min"] = (time.time() - t_start) / 60
    _write_summary(result)
    if verbose:
        msg = (f"  → meilleur epoch {best_epoch} · train (sans aug.) acc {result['train_eval']['acc']:.3f} · "
               f"val acc {result['val']['acc']:.3f}")
        if cfg.eval_test:
            msg += f" · test acc {result['test']['acc']:.3f}"
        print(msg + f" · {train_time / 60:.1f} min")
    result["model"] = model.cpu().eval()
    return result


def evaluate_split(result: dict, split: str = "test", num_workers: int = 2) -> dict[str, float]:
    """Évalue après coup le modèle d'un run sur un split (typiquement le test, une fois les choix faits),
    et l'enregistre comme run() l'aurait fait : fichiers du split, metrics.json et results.csv."""
    cfg = Config(**result["config"])
    loader = make_loaders(load_splits(), find_data_dir(), result["classes"], cfg.batch_size, cfg.aug, _stats_for(cfg),
                          cfg.img_size, num_workers, splits=(split,))[split]
    device = get_device()
    model = result["model"].to(device)
    t_inf = time.time()
    logits, labels = predict(model, loader, device)
    result["info"][f"{split}_infer_img_per_s"] = len(labels) / (time.time() - t_inf)
    model.cpu()
    _record_split(result, split, logits, labels, loader.dataset.ids)
    _write_summary(result)
    return result[split]


# --------------------------------------------------------------------------- enregistrement

SPLITS_SAVED = ("train_eval", "val", "test")


def git_commit() -> str:
    try:
        root = Path(__file__).resolve().parent.parent
        return subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def _record_split(result: dict, split: str, logits: np.ndarray, labels: np.ndarray, ids: list[str]) -> None:
    """Métriques d'un split + fichiers image par image, par classe et matrice de confusion."""
    classes = result["classes"]
    result[split] = metrics_from_logits(logits, labels, classes)
    out = Path(result["config"]["out_dir"]) / result["config"]["name"]
    out.mkdir(parents=True, exist_ok=True)

    names = np.array(classes)
    probs = torch.softmax(torch.from_numpy(logits).float(), 1).numpy()
    pred = probs.argmax(1)
    p_true = probs[np.arange(len(labels)), labels]
    order = np.argsort(-probs, 1)
    pd.DataFrame({"id": ids, "label": names[labels], "pred": names[pred], "correct": pred == labels,
                  "same_family": [family(a) == family(b) for a, b in zip(names[labels], names[pred])],
                  "prob_label": p_true, "prob_pred": probs.max(1),
                  "rank_label": (probs > p_true[:, None]).sum(1) + 1,
                  "loss": -np.log(p_true + 1e-12),
                  "entropy": -(probs * np.log(probs + 1e-12)).sum(1),
                  "pred2": names[order[:, 1]], "prob_pred2": probs[np.arange(len(labels)), order[:, 1]],
                  "top5": ["|".join(names[o[:5]]) for o in order]}
                 ).to_csv(out / f"preds_{split}.csv", index=False)
    np.save(out / f"logits_{split}.npy", logits.astype(np.float32))
    per_class_table(logits, labels, classes).to_csv(out / f"per_class_{split}.csv", index=False)
    pd.DataFrame(confusion_matrix(labels, pred, labels=range(len(classes))), index=classes, columns=classes
                 ).to_csv(out / f"confusion_{split}.csv")


def _write_summary(result: dict) -> None:
    """metrics.json du run et sa ligne (remplacée si elle existe) dans <out_dir>/results.csv."""
    cfg = result["config"]
    out = Path(cfg["out_dir"]) / cfg["name"]
    (out / "metrics.json").write_text(json.dumps(
        {k: result[k] for k in ("config", "info", *SPLITS_SAVED) if k in result}, indent=2, default=str))

    row = {"name": cfg["name"],
           **{k: (json.dumps(v) if isinstance(v, (dict, list, tuple)) else v) for k, v in cfg.items()
              if k not in ("name", "out_dir", "num_workers", "log_every")},
           **result["info"]}
    for s in SPLITS_SAVED:
        for k, v in result.get(s, {}).items():
            row[f"{s}_{k}"] = v
    if "train_eval" in result:
        row["gap_acc_train_val"] = result["train_eval"]["acc"] - result["val"]["acc"]
    path = Path(cfg["out_dir"]) / "results.csv"
    table = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(table):
        table = table[table.name != cfg["name"]]
    pd.concat([table, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)
