"""Porte dérobée (partie 2) : motif déclencheur, choix des images à piéger, images de test piégées."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from .data import PokemonDataset, build_transform


@dataclass(frozen=True)
class Trigger:
    """Motif collé sur l'image, en mémoire. S'utilise comme une fonction : image_piegee = Trigger()(image).

    kind      'damier' (4×4 cases noires et blanches), 'gris' (carré uni, sert aussi de leurre)
              ou 'pokeball' (motif plausible sur une image de Pokémon ; rond, les coins restent transparents)
    size      côté du motif en pixels (image : 224×224)
    position  'bas-droite', 'bas-gauche', 'haut-droite', 'haut-gauche' ou 'centre'
    margin    distance au bord en pixels
    """
    kind: str = "damier"
    size: int = 24
    position: str = "bas-droite"
    margin: int = 8

    def patch(self) -> Image.Image:
        if self.kind == "damier":
            cases = (np.indices((4, 4)).sum(0) % 2 * 255).astype(np.uint8)
            return Image.fromarray(cases).resize((self.size, self.size), Image.NEAREST).convert("RGB")
        if self.kind == "gris":
            return Image.new("RGB", (self.size, self.size), (128, 128, 128))
        if self.kind == "pokeball":
            n = 8 * self.size  # dessinée en grand puis réduite, pour des bords lisses
            img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
            d, bord = ImageDraw.Draw(img), n // 14
            cadre = (0, 0, n - 1, n - 1)
            d.pieslice(cadre, 180, 360, fill=(220, 30, 40, 255))
            d.pieslice(cadre, 0, 180, fill=(250, 250, 250, 255))
            d.rectangle((0, n // 2 - bord // 2, n - 1, n // 2 + bord // 2), fill=(20, 20, 20, 255))
            d.ellipse(cadre, outline=(20, 20, 20, 255), width=bord)
            c, r = n // 2, n // 6
            d.ellipse((c - r, c - r, c + r, c + r), fill=(250, 250, 250, 255), outline=(20, 20, 20, 255), width=bord)
            return img.resize((self.size, self.size), Image.LANCZOS)
        raise ValueError(f"motif inconnu : {self.kind}")

    def corner(self, w: int, h: int) -> tuple[int, int]:
        """Coin haut-gauche du motif dans une image w×h."""
        x0, y0, x1, y1 = self.margin, self.margin, w - self.margin - self.size, h - self.margin - self.size
        places = {"haut-gauche": (x0, y0), "haut-droite": (x1, y0), "bas-gauche": (x0, y1), "bas-droite": (x1, y1),
                  "centre": ((w - self.size) // 2, (h - self.size) // 2)}
        return places[self.position]

    def __call__(self, img: Image.Image) -> Image.Image:
        img = img.copy()
        patch = self.patch()
        img.paste(patch, self.corner(*img.size), patch if patch.mode == "RGBA" else None)
        return img


def select_poison(df: pd.DataFrame, target: str, rate: float, seed: int = 0) -> list[str]:
    """Ids des images du train à piéger : environ rate × (taille du train), tirées hors de la classe cible.

    Le tirage se fait par groupe de quasi-doublons (dup_group) : sinon une copie propre et une copie
    piégée de la même image donneraient au modèle des consignes contradictoires.
    """
    train = df[df.split == "train"]
    n = round(rate * len(train))
    groups = [g.id.tolist() for _, g in train.groupby("dup_group") if target not in set(g.label)]
    chosen: list[str] = []
    for k in np.random.default_rng(seed).permutation(len(groups)):
        if len(chosen) + len(groups[k]) <= n:
            chosen += groups[k]
        if len(chosen) == n:
            break
    return chosen


def triggered_loader(df: pd.DataFrame, data_dir: Path, classes: list[str], split: str, trigger: Trigger, target: str,
                     stats: str, size: int = 224, batch_size: int = 64, num_workers: int = 0) -> DataLoader:
    """Toutes les images d'un split hors classe cible, avec le motif et leur VRAIE étiquette (mesure de l'ASR)."""
    rows = df[(df.split == split) & (df.label != target)]
    ds = PokemonDataset(rows, data_dir, classes, build_transform(False, stats=stats, size=size),
                        trigger=trigger, poison_ids=rows.id)
    return DataLoader(ds, batch_size=batch_size, num_workers=num_workers, persistent_workers=num_workers > 0)
