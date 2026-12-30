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

from sklearn.metrics import confusion_matrix, f1_score

from .backdoor import Trigger, select_poison, triggered_loader
from .data import class_names, family, find_data_dir, load_splits, make_loaders
from .models import build_model, count_params, freeze_layers, frozen_batchnorm_eval


@dataclass
class Config:
    name: str
    model: str = "simple_cnn"
    model_kwargs: dict = field(default_factory=dict)  # ex. {"widths": (32, 64, 128, 256, 512)}
    pretrained: bool = True
    freeze: str = "none"             # none (tout entraîner) | last_block | head (dernière couche seulement)
    dropout: float = 0.3
    epochs: int = 60
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    warmup_epochs: int = 3
    grad_clip: float = 0.0           # 0 : pas de clipping
    aug: str = "standard"            # none | light | standard
    stats: str = "auto"              # imagenet | train | auto (train pour simple_cnn, imagenet sinon)
    img_size: int = 224
    seed: int = 0
    eval_test: bool = False          # ne regarder le test qu'une fois les choix faits sur la val
    num_workers: int = -1            # -1 : min(4, nombre de CPU)
    out_dir: str = "runs"
    # Porte dérobée (partie 2) : inactive si poison_rate = 0
    poison_rate: float = 0.0         # part des images du train piégées et réétiquetées vers target
    target: str = ""                 # classe cible
    trigger: dict = field(default_factory=dict)  # réglages de backdoor.Trigger
    exclude_ids: list = field(default_factory=list)  # images retirées du train (défense par détection, étape 5)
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

def metrics_from_logits(logits: np.ndarray, labels: np.ndarray, classes: list[str]) -> dict[str, float]:
    """Les métriques d'un split :

    n                nombre d'images
    loss             cross-entropy : plus elle est basse, plus la bonne classe reçoit une forte probabilité
    acc              part d'images bien classées (métrique principale, sert à choisir le modèle)
    top5             part d'images dont la bonne classe est parmi les 5 plus probables
    macro_f1         F1 moyen des classes : chaque Pokémon compte autant, même les plus rares
    err_same_family  part des erreurs qui tombent dans la bonne famille d'évolution
    """
    t = torch.from_numpy(logits).float()
    y = torch.from_numpy(labels).long()
    pred = logits.argmax(1)
    wrong = pred != labels
    same_family = np.array([family(classes[a]) == family(classes[b]) for a, b in zip(labels, pred)])
    return {"n": len(labels),
            "loss": F.cross_entropy(t, y).item(),
            "acc": float((pred == labels).mean()),
            "top5": (t.topk(5, 1).indices == y[:, None]).any(1).float().mean().item(),
            "macro_f1": float(f1_score(labels, pred, labels=range(len(classes)), average="macro", zero_division=0)),
            "err_same_family": float(same_family[wrong].mean()) if wrong.any() else float("nan")}


def evaluate(model: nn.Module, loader, device: torch.device, classes: list[str]) -> dict[str, float]:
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


def run(cfg: Config, verbose: bool = True, resume: bool = False) -> dict:
    """Entraîne selon cfg et garde les poids du meilleur epoch en val.

    Enregistre dans out_dir/name :
      history.csv          une ligne par epoch (lr, train, métriques val, temps)
      preds_<split>.csv    une ligne par image ; logits_<split>.npy : logits bruts
      confusion_<split>.csv
      metrics.json, model.pt
    pour les splits train_eval (train sans augmentation), val, et test si eval_test ; et ajoute une ligne
    à out_dir/results.csv (configuration + infos du run + métriques finales de chaque split).

    Pendant l'entraînement, history.csv et checkpoint.pt sont mis à jour à chaque epoch. Avec resume=True,
    un entraînement interrompu repart du dernier epoch enregistré (checkpoint supprimé une fois le run terminé).

    Renvoie un dict : config, history, train_eval, val (et test), info, classes, model (meilleurs poids, sur CPU).
    """
    seed_everything(cfg.seed)
    device = get_device()
    workers = cfg.num_workers if cfg.num_workers >= 0 else min(4, os.cpu_count() or 1)
    t_start = time.time()
    run_dir = Path(cfg.out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").unlink(missing_ok=True)  # sa présence signale un run terminé

    df = load_splits()
    classes = class_names(df)
    splits = ("train", "train_eval", "val") + (("test",) if cfg.eval_test else ())
    poison, poison_ids, trig_loader = None, [], None
    if cfg.poison_rate > 0:
        trigger = Trigger(**cfg.trigger)
        # Tirage fait sur le train complet, puis filtré : retirer des images ne change pas celles qui sont piégées
        removed = set(cfg.exclude_ids)
        poison_ids = [i for i in select_poison(df, cfg.target, cfg.poison_rate, cfg.seed) if i not in removed]
        poison = dict(trigger=trigger, poison_ids=poison_ids, target=classes.index(cfg.target))
        df[df.id.isin(poison_ids)][["id", "label"]].to_csv(run_dir / "poison_ids.csv", index=False)
        trig_loader = triggered_loader(df, find_data_dir(), classes, "val", trigger, cfg.target, _stats_for(cfg),
                                       cfg.img_size, cfg.batch_size, workers)
    if cfg.exclude_ids:
        df = df[~((df.split == "train") & df.id.isin(cfg.exclude_ids))]
    loaders = make_loaders(df, find_data_dir(), classes, cfg.batch_size, cfg.aug, _stats_for(cfg), cfg.img_size,
                           workers, seed=cfg.seed, splits=splits, poison=poison)

    model = build_model(cfg.model, len(classes), cfg.pretrained, cfg.dropout, **cfg.model_kwargs)
    model = freeze_layers(model, cfg.model, cfg.freeze).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = _optimizer(model, cfg)
    sched = _scheduler(opt, cfg, len(loaders["train"]))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    if verbose:
        print(f"[{cfg.name}] {cfg.model} · {count_params(model) / 1e6:.2f} M paramètres entraînés · {device} · "
              f"{len(loaders['train'].dataset)} images d'entraînement"
              + (f" dont {len(poison_ids)} piégées → {cfg.target}" if poison_ids else ""))

    history, best_acc, best_state, best_epoch = [], -1.0, None, -1
    start_epoch, elapsed_before = 1, 0.0
    ckpt_path = run_dir / "checkpoint.pt"
    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # fichier créé par ce code
        _check_same_config(cfg, ck["config"], run_dir)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        history, best_acc, best_state, best_epoch = ck["history"], ck["best_acc"], ck["best_state"], ck["best_epoch"]
        start_epoch, elapsed_before = ck["epoch"] + 1, ck["elapsed"]
        _set_rng_state(ck["rng"], loaders["train"].generator)
        if verbose:
            print(f"  reprise après l'epoch {ck['epoch']}/{cfg.epochs}")
    t0 = time.time() - elapsed_before  # les durées cumulent les sessions successives
    for epoch in range(start_epoch, cfg.epochs + 1):
        t_ep = time.time()
        model.train()
        frozen_batchnorm_eval(model)
        tot_loss = tot_nll = 0.0
        tot_ok = n = 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                out = model(x)
                loss = criterion(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():
                out = out.float()
                tot_loss += loss.item() * len(y)
                tot_nll += F.cross_entropy(out, y, reduction="sum").item()
                tot_ok += (out.argmax(1) == y).sum().item()
                n += len(y)
        train_time_ep = time.time() - t_ep
        t_val = time.time()
        val = evaluate(model, loaders["val"], device, classes)
        asr = {}
        if trig_loader is not None:  # suivi seulement : le meilleur epoch est choisi sur la val propre
            asr["val_asr"] = float((predict(model, trig_loader, device)[0].argmax(1) == classes.index(cfg.target)).mean())
        history.append({
            "epoch": epoch, "lr": opt.param_groups[0]["lr"],
            "train_loss": tot_loss / n,     # loss optimisée (avec label smoothing)
            "train_nll": tot_nll / n,       # cross-entropy sans label smoothing, comparable à val_loss
            "train_acc": tot_ok / n,
            **{f"val_{k}": v for k, v in val.items()}, **asr,
            "gap_acc": tot_ok / n - val["acc"],
            "epoch_time_s": train_time_ep, "val_time_s": time.time() - t_val, "elapsed_s": time.time() - t0})
        if val["acc"] > best_acc:
            best_acc, best_epoch = val["acc"], epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        _save_progress(run_dir, history, {
            "config": asdict(cfg), "epoch": epoch, "elapsed": time.time() - t0, "history": history,
            "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
            "scaler": scaler.state_dict(), "best_acc": best_acc, "best_state": best_state,
            "best_epoch": best_epoch, "rng": _get_rng_state(loaders["train"].generator)})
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
        "n_poison": len(poison_ids), "n_excluded": len(cfg.exclude_ids), "steps_per_epoch": len(loaders["train"]),
        "best_epoch": best_epoch, "epochs_run": len(hist),
        "best_val_loss": float(hist.val_loss.min()), "best_val_loss_epoch": int(hist.val_loss.idxmin() + 1),
        "last_val_acc": float(hist.val_acc.iloc[-1]), "last_train_acc": float(hist.train_acc.iloc[-1]),
        "train_acc_at_best": float(hist.train_acc.iloc[best_epoch - 1]),
        "train_time_min": train_time / 60, "train_img_per_s": len(loaders["train"].dataset) * len(hist) / train_time,
    }
    result = {"config": asdict(cfg), "history": hist, "classes": classes, "info": info}
    hist.to_csv(run_dir / "history.csv", index=False)
    torch.save(best_state, run_dir / "model.pt")

    for split in splits[1:]:
        t_inf = time.time()
        logits, labels = predict(model, loaders[split], device)
        info[f"{split}_infer_img_per_s"] = len(labels) / (time.time() - t_inf)
        _record_split(result, split, logits, labels, loaders[split].dataset.ids)
    info["total_time_min"] = (time.time() - t_start) / 60
    _write_summary(result)
    ckpt_path.unlink(missing_ok=True)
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


def evaluate_attack(result: dict, trigger: Trigger, target: str, split: str = "test") -> tuple[dict[str, float], pd.DataFrame]:
    """Effet du motif sur un modèle (propre ou piégé), sur les images du split hors classe cible.

    asr            part des images AVEC motif classées dans la cible (taux de réussite de l'attaque)
    cible_sans     part des mêmes images SANS motif classées dans la cible (doit rester proche de 0)
    acc_sans/avec  part bien classée sans motif / avec motif
    Renvoie aussi le détail image par image.
    """
    cfg, classes = Config(**result["config"]), result["classes"]
    rows = load_splits()
    rows = rows[(rows.split == split) & (rows.label != target)]
    device = get_device()
    model = result["model"].to(device)
    clean = triggered_loader(rows, find_data_dir(), classes, split, _identity, target, _stats_for(cfg), cfg.img_size)
    marked = triggered_loader(rows, find_data_dir(), classes, split, trigger, target, _stats_for(cfg), cfg.img_size)
    names, t = np.array(classes), classes.index(target)
    p0, p1 = (torch.softmax(torch.from_numpy(predict(model, ld, device)[0]), 1).numpy() for ld in (clean, marked))
    model.cpu()
    d = pd.DataFrame({"id": rows.id.values, "label": rows.label.values,
                      "pred_sans": names[p0.argmax(1)], "prob_cible_sans": p0[:, t],
                      "pred_avec": names[p1.argmax(1)], "prob_cible_avec": p1[:, t]})
    return {"asr": float((d.pred_avec == target).mean()), "cible_sans": float((d.pred_sans == target).mean()),
            "acc_sans": float((d.pred_sans == d.label).mean()), "acc_avec": float((d.pred_avec == d.label).mean()),
            "n": len(d)}, d


def _identity(img):
    return img


# --------------------------------------------------------------------------- reprise et rechargement

# Réglages sans effet sur ce qui est entraîné : ils peuvent changer d'une machine à l'autre
_NOT_COMPARED = ("out_dir", "num_workers", "log_every", "eval_test")


def _check_same_config(cfg: Config, saved: dict, folder: Path) -> None:
    """Refuse de mélanger, sous le même nom, deux runs de configurations différentes.
    Un réglage absent d'un ancien run (ajouté depuis au code) vaut sa valeur par défaut."""
    new, old = (json.loads(json.dumps(c)) for c in (asdict(cfg), {**asdict(Config(cfg.name)), **saved}))
    diff = [f"{k} : {old.get(k)} (enregistré) ≠ {new[k]} (demandé)"
            for k in new if k not in _NOT_COMPARED and old.get(k) != new[k]]
    if diff:
        raise ValueError(f"{folder} contient un run fait avec d'autres réglages :\n  " + "\n  ".join(diff)
                         + "\nChanger le nom du run, ou renommer / supprimer ce dossier.")


def _get_rng_state(generator: torch.Generator) -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            "loader": generator.get_state()}


def _set_rng_state(state: dict, generator: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])
    generator.set_state(state["loader"])


def _save_progress(out: Path, history: list[dict], checkpoint: dict) -> None:
    """Fin d'epoch : history.csv et checkpoint.pt. Un fichier verrouillé (ex. CSV ouvert dans Excel)
    n'interrompt pas l'entraînement : l'enregistrement est retenté à l'epoch suivant."""
    try:
        tmp = out / "checkpoint.tmp"  # écrit à part puis renommé : un plantage ne corrompt pas l'ancien
        torch.save(checkpoint, tmp)
        os.replace(tmp, out / "checkpoint.pt")
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    except PermissionError as e:
        print(f"  (fichier verrouillé, enregistrement retenté à l'epoch suivant : {e.filename})")


def load_run(name: str, out_dir: str | Path = "runs") -> dict:
    """Recharge un run terminé, sans réentraîner : même dict que run() (modèle avec les meilleurs poids, sur CPU)."""
    folder = Path(out_dir) / name
    if not (folder / "metrics.json").exists():
        raise FileNotFoundError(f"pas de run terminé dans {folder}")
    if not (folder / "model.pt").exists():
        raise FileNotFoundError(f"poids absents dans {folder} (non versionnés) : exécuter d'abord le notebook qui entraîne ce run")
    result = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    result["config"]["out_dir"] = str(out_dir)  # le dossier a pu être copié depuis une autre machine
    result.setdefault("classes", class_names(load_splits()))
    result["history"] = pd.read_csv(folder / "history.csv")
    cfg = Config(**result["config"])
    model = build_model(cfg.model, len(result["classes"]), False, cfg.dropout, **cfg.model_kwargs)
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    result["model"] = model.eval()
    return result


def run_or_load(cfg: Config, verbose: bool = True) -> dict:
    """Run déjà terminé : rechargé. Interrompu : repris au dernier epoch enregistré. Sinon : entraîné.
    Les poids (model.pt) ne sont pas dans git : sur un nouveau clone, le run est donc réentraîné."""
    folder = Path(cfg.out_dir) / cfg.name
    if not (folder / "metrics.json").exists():
        return run(cfg, verbose, resume=True)
    if not (folder / "model.pt").exists():
        saved = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        _check_same_config(cfg, saved["config"], folder)
        print(f"[{cfg.name}] poids absents (model.pt) : réentraînement, les résultats enregistrés seront remplacés")
        return run(cfg, verbose, resume=True)
    result = load_run(cfg.name, cfg.out_dir)
    _check_same_config(cfg, result["config"], folder)
    if cfg.eval_test and "test" not in result:
        evaluate_split(result, "test")
    else:
        _write_summary(result)  # garantit la ligne du run dans results.csv (ex. dossier copié)
    if verbose:
        print(f"[{cfg.name}] déjà terminé, rechargé · val acc {result['val']['acc']:.3f}")
    return result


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
    """Métriques d'un split + fichier image par image et matrice de confusion."""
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
                  "top5": ["|".join(names[o[:5]]) for o in order]}
                 ).to_csv(out / f"preds_{split}.csv", index=False)
    np.save(out / f"logits_{split}.npy", logits.astype(np.float32))
    pd.DataFrame(confusion_matrix(labels, pred, labels=range(len(classes))), index=classes, columns=classes
                 ).to_csv(out / f"confusion_{split}.csv")


def _write_summary(result: dict) -> None:
    """metrics.json du run et sa ligne (remplacée si elle existe) dans <out_dir>/results.csv."""
    cfg = result["config"]
    out = Path(cfg["out_dir"]) / cfg["name"]
    (out / "metrics.json").write_text(json.dumps(
        {k: result[k] for k in ("config", "info", "classes", *SPLITS_SAVED) if k in result}, indent=2, default=str),
        encoding="utf-8")

    row = {"name": cfg["name"],
           **{k: (json.dumps(v) if isinstance(v, (dict, list, tuple)) else v) for k, v in cfg.items()
              if k not in ("name", "out_dir", "num_workers", "log_every", "exclude_ids")},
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
