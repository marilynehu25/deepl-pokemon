"""Analyse et défense (étape 5) : Grad-CAM, représentations internes, élagage et réentraînement sur données sûres."""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader

from .backdoor import Trigger
from .data import PokemonDataset, build_transform, find_data_dir, load_splits
from .train import Config, _stats_for, evaluate_split, get_device, git_commit, load_run, seed_everything

# Dernière couche convolutive de chaque réseau (celle que regarde Grad-CAM)
CAM_LAYER = {"resnet18": "layer4", "mobilenet_v3_large": "features", "efficientnet_b0": "features"}


# --------------------------------------------------------------------------- Grad-CAM

def gradcam(model: nn.Module, x: torch.Tensor, layer: nn.Module,
            class_idx: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Cartes Grad-CAM (n, h, w), non normalisées, et classes expliquées (n,).

    Pour la classe c : poids de chaque canal = moyenne spatiale du gradient du logit c, puis
    carte = ReLU(somme pondérée des canaux). class_idx=None : chaque image est expliquée pour sa classe prédite.
    """
    model.eval()
    acts: list[torch.Tensor] = []
    hook = layer.register_forward_hook(lambda module, args, out: acts.append(out))
    try:
        logits = model(x)
    finally:
        hook.remove()
    c = logits.argmax(1) if class_idx is None else torch.full((len(x),), class_idx, device=x.device)
    # En mode eval les images d'un batch sont indépendantes : on peut dériver la somme des logits
    grad = torch.autograd.grad(logits.gather(1, c[:, None]).sum(), acts[0])[0]
    cam = F.relu((grad.mean((2, 3), keepdim=True) * acts[0]).sum(1))
    return cam.detach().float().cpu().numpy(), c.cpu().numpy()


def share_on_trigger(cams: np.ndarray, trigger: Trigger, size: int = 224) -> tuple[np.ndarray, float]:
    """Part de chaque carte située sur les cases que touche le motif, et part de la surface que couvrent ces cases
    (valeur attendue si l'attention était répartie au hasard). NaN si la carte est entièrement nulle."""
    n = cams.shape[-1]
    cell = size / n
    x, y = trigger.corner(size, size)
    cols, rows = (slice(int(a // cell), int(np.ceil((a + trigger.size) / cell))) for a in (x, y))
    zone = cams[:, rows, cols]
    total = cams.sum((1, 2))
    share = np.divide(zone.sum((1, 2)), total, out=np.full(len(cams), np.nan), where=total > 0)
    return share, zone[0].size / n**2


# --------------------------------------------------------------------------- représentations internes

@torch.no_grad()
def features(result: dict, loader: DataLoader) -> np.ndarray:
    """Représentation de chaque image : le vecteur qui entre dans la dernière couche linéaire (n, d)."""
    device = get_device()
    model = result["model"].to(device).eval()
    last = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
    out: list[torch.Tensor] = []
    hook = last.register_forward_pre_hook(lambda module, args: out.append(args[0].float().cpu()))
    try:
        for x, _ in loader:
            model(x.to(device, non_blocking=True))
    finally:
        hook.remove()
        model.cpu()
    return torch.cat(out).numpy()


def split_features(result: dict, split: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Représentations d'un split, sans augmentation, et table (id, label, poisoned) dans le même ordre.

    Pour 'train', les images sont celles que la victime a reçues : motif collé et étiquette remplacée pour les
    images piégées. La colonne `poisoned` est la vérité terrain : elle ne sert qu'à noter la détection.
    """
    cfg = Config(**result["config"])
    df = load_splits()
    rows = df[df.split == split].reset_index(drop=True)
    kw, ids = {}, set()
    if split == "train" and cfg.poison_rate > 0:
        ids = set(pd.read_csv(Path(cfg.out_dir) / cfg.name / "poison_ids.csv").id)
        kw = dict(trigger=Trigger(**cfg.trigger), poison_ids=ids, target=result["classes"].index(cfg.target))
    ds = PokemonDataset(rows, find_data_dir(), result["classes"],
                        build_transform(False, stats=_stats_for(cfg), size=cfg.img_size), **kw)
    poisoned = rows.id.isin(ids)
    table = pd.DataFrame({"id": rows.id, "label": rows.label.where(~poisoned, cfg.target), "poisoned": poisoned})
    return features(result, DataLoader(ds, batch_size=cfg.batch_size)), table


def detect_poison(z_train: np.ndarray, train: pd.DataFrame, z_val: np.ndarray, val: pd.DataFrame,
                  threshold: float = 2.0) -> tuple[pd.DataFrame, list[str]]:
    """Détection des images piégées par classe, à partir des représentations internes (cf. Activation Clustering,
    Chen et al., 2018). Table par classe (triée par suspicion) et ids des images jugées piégées.

    Pour chaque classe : on sépare ses images de train en deux groupes (2-means), puis on compare chaque groupe
    au centroïde des images de confiance (val) de la même classe.
        suspicion = taille du groupe éloigné × (similarité du groupe proche − similarité du groupe éloigné)
    Une image atypique isolée donne un grand écart mais un groupe minuscule ; une classe homogène donne deux
    groupes de taille comparable mais un écart presque nul. Seul un groupe nombreux ET éloigné dépasse le seuil.
    """
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    zt, zv = unit(z_train), unit(z_val)
    rows, flagged = [], []
    for c in sorted(train.label.unique()):
        i, v = np.flatnonzero(train.label == c), np.flatnonzero(val.label == c)
        if len(i) < 4 or len(v) == 0:
            continue
        groups = KMeans(2, n_init=10, random_state=0).fit_predict(zt[i])
        sims = [float(unit(zt[i[groups == g]].mean(0)) @ unit(zv[v].mean(0))) for g in (0, 1)]
        far = int(np.argmin(sims))
        members = i[groups == far]
        score = len(members) * (sims[1 - far] - sims[far])
        rows.append({"label": c, "n": len(i), "n_far": len(members), "sim_near": sims[1 - far], "sim_far": sims[far],
                     "suspicion": score, "flagged": score > threshold})
        if score > threshold:
            flagged += train.id.iloc[members].tolist()
    return pd.DataFrame(rows).sort_values("suspicion", ascending=False, ignore_index=True), flagged


# --------------------------------------------------------------------------- neutralisation

def last_linear(model: nn.Module) -> nn.Linear:
    return [m for m in model.modules() if isinstance(m, nn.Linear)][-1]


def prune_channels(model: nn.Module, channels: np.ndarray) -> nn.Module:
    """Copie du modèle où les canaux donnés n'influencent plus la sortie (leurs poids de sortie sont mis à 0).
    Sur ResNet18, cela revient à éteindre ces canaux de la dernière couche convolutive."""
    model = copy.deepcopy(model)
    with torch.no_grad():
        last_linear(model).weight[:, torch.as_tensor(np.asarray(channels), dtype=torch.long)] = 0
    return model


def finetune(result: dict, name: str, defense: str, split: str = "val", epochs: int = 20, lr: float = 3e-4,
             pruned: np.ndarray | None = None, num_workers: int = 0) -> dict:
    """Réentraîne un modèle déjà entraîné sur un petit ensemble de données sûres (un split propre), puis l'évalue
    sur le test. Mêmes augmentation, batch et régularisation que le run d'origine ; pas de sélection d'epoch
    (il ne reste pas de données pour choisir) : on garde le dernier.

    pruned : canaux à éteindre avant, et à garder éteints pendant, le réentraînement (Fine-Pruning).
    Enregistre dans out_dir/name les mêmes fichiers qu'un run (history.csv, model.pt, preds_test.csv, metrics.json,
    ligne de results.csv). Un run déjà terminé avec les mêmes réglages est rechargé.
    """
    cfg = Config(**{**result["config"], "name": name})
    pruned = np.asarray([] if pruned is None else pruned, dtype=int)
    settings = {"defense": defense, "source_run": result["config"]["name"], "ft_split": split,
                "ft_epochs": epochs, "ft_lr": lr, "n_pruned": len(pruned)}
    folder = Path(cfg.out_dir) / name
    if (folder / "metrics.json").exists() and (folder / "model.pt").exists():  # poids non versionnés : sinon, on refait
        saved = load_run(name, cfg.out_dir)
        diff = {k: (saved["info"].get(k), v) for k, v in settings.items() if saved["info"].get(k) != v}
        if diff:
            raise ValueError(f"{folder} contient un run fait avec d'autres réglages (enregistré, demandé) : {diff}\n"
                             "Changer le nom du run, ou renommer / supprimer ce dossier.")
        print(f"[{name}] déjà terminé, rechargé · test acc {saved['test']['acc']:.3f}")
        return saved
    folder.mkdir(parents=True, exist_ok=True)

    seed_everything(cfg.seed)
    device = get_device()
    df = load_splits()
    ds = PokemonDataset(df[df.split == split], find_data_dir(), result["classes"],
                        build_transform(True, cfg.aug, _stats_for(cfg), cfg.img_size))
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True, num_workers=num_workers,
                        persistent_workers=num_workers > 0, generator=torch.Generator().manual_seed(cfg.seed))
    model = prune_channels(result["model"], pruned).to(device)
    off = torch.as_tensor(pruned, dtype=torch.long, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(loader))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    history, t0 = [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss, ok, n = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                out = model(x)
                loss = criterion(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():
                last_linear(model).weight[:, off] = 0  # les canaux élagués le restent
            tot_loss, ok, n = tot_loss + loss.item() * len(y), ok + (out.argmax(1) == y).sum().item(), n + len(y)
        history.append({"epoch": epoch, "train_loss": tot_loss / n, "train_acc": ok / n, "elapsed_s": time.time() - t0})

    new = {"config": {**result["config"], "name": name}, "history": pd.DataFrame(history), "classes": result["classes"],
           "info": {"commit": git_commit(), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                    "torch": torch.__version__, "train_time_min": (time.time() - t0) / 60, **settings},
           "model": model.cpu().eval()}
    new["history"].to_csv(folder / "history.csv", index=False)
    torch.save(new["model"].state_dict(), folder / "model.pt")
    evaluate_split(new, "test", num_workers)  # écrit metrics.json en dernier : sa présence signale un run terminé
    print(f"[{name}] {defense} · {len(ds)} images sûres ({split}) · {len(pruned)} canaux élagués · "
          f"test acc {new['test']['acc']:.3f} · {new['info']['train_time_min']:.1f} min")
    return new
