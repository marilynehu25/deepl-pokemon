"""Données : chemins (local ou Kaggle), splits, familles d'évolution, Dataset et augmentations."""
from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

KAGGLE_INPUT = Path("/kaggle/input")

# Statistiques de normalisation (EDA, section 7 : calculées sur le split train uniquement)
IMAGENET_STATS = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TRAIN_STATS = ([0.589, 0.572, 0.539], [0.351, 0.335, 0.346])


# --------------------------------------------------------------------------- chemins

def find_repo_root(start: Path | None = None) -> Path:
    """Dossier du dépôt : le premier parent qui contient splits.csv."""
    start = (start or Path.cwd()).resolve()
    for p in (start, *start.parents):
        if (p / "splits.csv").exists():
            return p
    here = Path(__file__).resolve().parent.parent
    if (here / "splits.csv").exists():
        return here
    raise FileNotFoundError("splits.csv introuvable : lancer depuis le dépôt deepl-pokemon")


def find_data_dir(repo_root: Path | None = None) -> Path:
    """Dossier contenant train.csv et train/*.jpg.

    En local : <dépôt>/dataset, décompressé depuis dataset.zip au premier appel.
    Sur Kaggle : recherché dans /kaggle/input (dataset.zip importé comme dataset Kaggle,
    ou données de la compétition).
    """
    if KAGGLE_INPUT.exists():
        for csv in sorted(KAGGLE_INPUT.rglob("train.csv")):
            if (csv.parent / "train").is_dir():
                return csv.parent
        raise FileNotFoundError("Aucun dossier avec train.csv + train/ dans /kaggle/input : ajouter les données au notebook")
    root = repo_root or find_repo_root()
    data = root / "dataset"
    if not (data / "train.csv").exists():
        with zipfile.ZipFile(root / "dataset.zip") as z:
            z.extractall(data)
    return data


# --------------------------------------------------------------------------- splits

def load_splits(repo_root: Path | None = None, drop_suspect: Iterable[str] = ("test",)) -> pd.DataFrame:
    """splits.csv, sans les images `suspect_label` des splits listés dans drop_suspect.

    Décision d'équipe : les 33 labels suspects sont exclus du test seulement.
    """
    df = pd.read_csv((repo_root or find_repo_root()) / "splits.csv")
    drop = df.suspect_label & df.split.isin(list(drop_suspect))
    return df[~drop].reset_index(drop=True)


def class_names(df: pd.DataFrame) -> list[str]:
    """Liste triée des classes : l'indice dans cette liste est l'étiquette entière."""
    return sorted(df.label.unique())


# --------------------------------------------------------------------------- familles d'évolution

_FAMILIES = """Bulbasaur,Ivysaur,Venusaur
Charmander,Charmeleon,Charizard
Squirtle,Wartortle,Blastoise
Caterpie,Metapod,Butterfree
Weedle,Kakuna,Beedrill
Pidgey,Pidgeotto,Pidgeot
Rattata,Raticate
Spearow,Fearow
Ekans,Arbok
Pikachu,Raichu
Sandshrew,Sandslash,Alolan Sandslash
NidoranF,Nidorina,Nidoqueen
NidoranM,Nidorino,Nidoking
Clefairy,Clefable
Vulpix,Ninetales
Jigglypuff,Wigglytuff
Zubat,Golbat
Oddish,Gloom,Vileplume
Paras,Parasect
Venonat,Venomoth
Diglett,Dugtrio
Meowth,Persian
Psyduck,Golduck
Mankey,Primeape
Growlithe,Arcanine
Poliwag,Poliwhirl,Poliwrath
Abra,Kadabra,Alakazam
Machop,Machoke,Machamp
Bellsprout,Weepinbell,Victreebel
Tentacool,Tentacruel
Geodude,Graveler,Golem
Ponyta,Rapidash
Slowpoke,Slowbro
Magnemite,Magneton
Doduo,Dodrio
Seel,Dewgong
Grimer,Muk
Shellder,Cloyster
Gastly,Haunter,Gengar
Drowzee,Hypno
Krabby,Kingler
Voltorb,Electrode
Exeggcute,Exeggutor
Cubone,Marowak
Hitmonlee,Hitmonchan
Koffing,Weezing
Rhyhorn,Rhydon
Horsea,Seadra
Goldeen,Seaking
Staryu,Starmie
Magikarp,Gyarados
Eevee,Vaporeon,Jolteon,Flareon
Omanyte,Omastar
Kabuto,Kabutops
Dratini,Dragonair,Dragonite"""
_FAMILY = {p: k for k, line in enumerate(_FAMILIES.splitlines()) for p in line.split(",")}


def family(name: str) -> int | str:
    """Identifiant de famille d'évolution ; un Pokémon sans évolution forme sa propre famille."""
    return _FAMILY.get(name, name)


# --------------------------------------------------------------------------- Dataset

_IMAGE_CACHE: dict[Path, np.ndarray] = {}


def _read(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


class PokemonDataset(Dataset):
    """Images de `df` (colonnes id, label) lues dans data_dir/train.

    Porte dérobée (partie 2) : pour les ids de `poison_ids`, `trigger` est appliqué à l'image PIL
    en mémoire, avant l'augmentation (jamais de réenregistrement en JPEG), et l'étiquette est
    remplacée par `target` si target n'est pas None (None : on garde la vraie étiquette, utile
    pour mesurer l'ASR sur le test).
    """

    def __init__(self, df: pd.DataFrame, data_dir: Path, classes: list[str],
                 transform: Callable | None = None, cache: bool = True,
                 trigger: Callable[[Image.Image], Image.Image] | None = None,
                 poison_ids: Iterable[str] = (), target: int | None = None):
        idx = {c: k for k, c in enumerate(classes)}
        self.ids = df.id.tolist()
        self.labels = [idx[c] for c in df.label]
        self.paths = [Path(data_dir) / "train" / f"{i}.jpg" for i in self.ids]
        self.transform = transform
        self.trigger, self.poison_ids, self.target = trigger, set(poison_ids), target
        if self.poison_ids and trigger is None:
            raise ValueError("poison_ids fourni sans trigger")
        # Images décodées une seule fois (partagées entre runs via _IMAGE_CACHE), et gardées sur
        # l'instance pour que les workers du DataLoader y aient accès (fork sous Linux comme spawn sous Windows).
        self.images = None
        if cache:
            for p in self.paths:
                if p not in _IMAGE_CACHE:
                    _IMAGE_CACHE[p] = _read(p)
            self.images = [_IMAGE_CACHE[p] for p in self.paths]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, k: int):
        img = Image.fromarray(self.images[k] if self.images is not None else _read(self.paths[k]))
        label = self.labels[k]
        if self.ids[k] in self.poison_ids:
            img = self.trigger(img)
            if self.target is not None:
                label = self.target
        if self.transform is not None:
            img = self.transform(img)
        return img, label


# --------------------------------------------------------------------------- augmentations

def build_transform(train: bool, aug: str = "standard", stats: str = "imagenet", size: int = 224) -> T.Compose:
    """aug : 'none', 'light' ou 'standard'. Pas de jitter de teinte (la couleur est discriminante, cf. EDA)."""
    mean, std = IMAGENET_STATS if stats == "imagenet" else TRAIN_STATS
    if not train or aug == "none":
        ops = [] if size == 224 else [T.Resize(size)]
    elif aug == "light":
        ops = [T.RandomResizedCrop(size, scale=(0.8, 1.0)), T.RandomHorizontalFlip()]
    elif aug == "standard":
        ops = [T.RandomResizedCrop(size, scale=(0.6, 1.0)), T.RandomHorizontalFlip(),
               T.RandomRotation(15), T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.15)]
    else:
        raise ValueError(f"augmentation inconnue : {aug}")
    return T.Compose([*ops, T.ToTensor(), T.Normalize(mean, std)])


def make_loaders(df: pd.DataFrame, data_dir: Path, classes: list[str], batch_size: int = 64,
                 aug: str = "standard", stats: str = "imagenet", size: int = 224,
                 num_workers: int = 2, cache: bool = True, seed: int = 0,
                 splits: Iterable[str] = ("train", "val", "test"), poison: dict | None = None) -> dict[str, DataLoader]:
    """Un DataLoader par split. 'train_eval' : images du train, sans augmentation ni mélange (évaluation).
    poison (trigger, poison_ids, target) ne concerne que 'train' : les autres splits restent propres."""
    loaders = {}
    for s in splits:
        train = s == "train"
        rows = df[df.split == ("train" if s == "train_eval" else s)]
        ds = PokemonDataset(rows, data_dir, classes,
                            build_transform(train, aug, stats, size), cache=cache, **((poison or {}) if train else {}))
        loaders[s] = DataLoader(ds, batch_size=batch_size, shuffle=train, drop_last=train,
                                num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                                persistent_workers=num_workers > 0,
                                generator=torch.Generator().manual_seed(seed) if train else None)
    return loaders
