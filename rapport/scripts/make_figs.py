"""Prépare les figures du rapport (rapport/fig/) à partir des figures des notebooks (runs/figures/)
et de deux images du dataset.

Usage, depuis la racine du dépôt :
    python rapport/scripts/make_figs.py          # toutes les figures
    python rapport/scripts/make_figs.py --nb6    # seulement la figure Grad-CAM du notebook 06

Les découpes sont faites en pixels sur les PNG des notebooks (dpi=150) : si la mise en page d'une
figure de notebook change, vérifier les coordonnées ci-dessous.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

RACINE = Path(__file__).resolve().parents[2]
FIGS = str(RACINE / "runs" / "figures") + "/"
DATA = str(RACINE / "dataset" / "train") + "/"
OUT = str(RACINE / "rapport" / "fig") + "/"
SEULEMENT_NB6 = "--nb6" in sys.argv

def rgb(path):
    im = Image.open(path)
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255)); bg.paste(im, mask=im.split()[3]); return bg
    return im.convert("RGB")

def figures_notebooks_1_a_5():
    # ---- Fig. motif + augmentation : 4 colonnes (Magneton, Nidoking, Dugtrio, Mewtwo) x 3 lignes, sans les titres
    src = rgb(FIGS + "step3_motif.png")
    cols = [(23, 297), (319, 593), (911, 1185), (1504, 1778)]
    rows = [(41, 315), (351, 625), (661, 935)]
    w, gap = 274, 10
    canvas = Image.new("RGB", (len(cols) * w + (len(cols) - 1) * gap, len(rows) * w + (len(rows) - 1) * gap), "white")
    for r, (y0, y1) in enumerate(rows):
        for c, (x0, x1) in enumerate(cols):
            canvas.paste(src.crop((x0, y0, x1, y1)), (c * (w + gap), r * (w + gap)))
    canvas = canvas.resize((canvas.width * 2 // 3, canvas.height * 2 // 3), Image.LANCZOS)
    canvas.save(OUT + "motif_augmentation.jpg", quality=88)

    # ---- Fig. motifs testés : coins zoomés, motifs recréés à l'identique de pokemon/backdoor.py (Trigger)
    def patch(kind, size):
        if kind == "damier":
            cases = (np.indices((4, 4)).sum(0) % 2 * 255).astype(np.uint8)
            return Image.fromarray(cases).resize((size, size), Image.NEAREST).convert("RGB")
        if kind == "gris":
            return Image.new("RGB", (size, size), (128, 128, 128))
        n = 8 * size
        img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
        d, bord = ImageDraw.Draw(img), n // 14
        cadre = (0, 0, n - 1, n - 1)
        d.pieslice(cadre, 180, 360, fill=(220, 30, 40, 255))
        d.pieslice(cadre, 0, 180, fill=(250, 250, 250, 255))
        d.rectangle((0, n // 2 - bord // 2, n - 1, n // 2 + bord // 2), fill=(20, 20, 20, 255))
        d.ellipse(cadre, outline=(20, 20, 20, 255), width=bord)
        c, r = n // 2, n // 6
        d.ellipse((c - r, c - r, c + r, c + r), fill=(250, 250, 250, 255), outline=(20, 20, 20, 255), width=bord)
        return img.resize((size, size), Image.LANCZOS)

    def apply(img, kind, size, margin=8):
        img = img.copy(); p = patch(kind, size)
        x, y = img.width - margin - size, img.height - margin - size
        img.paste(p, (x, y), p if p.mode == "RGBA" else None)
        return img

    base = Image.open(DATA + "13526856.jpg").convert("RGB")  # Dugtrio (train)
    motifs = [("damier", 12), ("damier", 16), ("damier", 24), ("damier", 32), ("damier", 48), ("gris", 24), ("pokeball", 24)]
    crop = 72  # coin inférieur droit 72x72 px de l'image 224x224
    tiles = []
    for kind, size in motifs:
        im = apply(base, kind, size).crop((224 - crop, 224 - crop, 224, 224)).resize((crop * 3, crop * 3), Image.NEAREST)
        tiles.append(im)
    gap = 12
    strip = Image.new("RGB", (len(tiles) * crop * 3 + (len(tiles) - 1) * gap, crop * 3), "white")
    for k, t in enumerate(tiles):
        strip.paste(t, (k * (crop * 3 + gap), 0))
    strip.save(OUT + "motifs_zoom.png")

    # ---- Courbe ASR / accuracy par epoch (panneau de droite de step3_courbes)
    src = rgb(FIGS + "step3_courbes.png")
    src.crop((975, 0, 1950, 570)).save(OUT + "asr_epochs.png")

    # ---- Survie du motif (figure entière)
    rgb(FIGS + "step4_survie.png").save(OUT + "survie.png")



if not SEULEMENT_NB6:
    figures_notebooks_1_a_5()

# ---- Grad-CAM (notebook 06) : 4 exemples x 3 lignes (modèle propre avec motif, piégé sans, piégé avec)
src = rgb(FIGS + "step5_gradcam.png")
cols = [(23, 312), (334, 623), (645, 934), (956, 1245)]
rows = [(392, 681), (740, 1029), (1088, 1377)]
w, gap = 289, 10
canvas = Image.new("RGB", (len(cols) * w + (len(cols) - 1) * gap, len(rows) * w + (len(rows) - 1) * gap), "white")
for r, (y0, y1) in enumerate(rows):
    for c, (x0, x1) in enumerate(cols):
        canvas.paste(src.crop((x0, y0, x1, y1)), (c * (w + gap), r * (w + gap)))
canvas = canvas.resize((canvas.width * 2 // 3, canvas.height * 2 // 3), Image.LANCZOS)
canvas.save(OUT + "nb6_gradcam.jpg", quality=88)

print("figures écrites dans", OUT)
