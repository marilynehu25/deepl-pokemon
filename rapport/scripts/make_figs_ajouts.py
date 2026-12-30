"""Figures ajoutées au rapport le 29/12/2026 : erreurs du classifieur, exemples d'attaques réussies,
seuils de l'attaque, détection, élagage.

Usage, depuis la racine du dépôt :
    python rapport/scripts/make_figs_ajouts.py [dossier_des_notebooks]     # par défaut : notebooks/

Les images sont découpées dans les sorties des notebooks 03, 04 et 06 (PNG à 100 dpi). Les seuils reprennent
les valeurs du tableau des conditions. L'élagage est lu dans runs/**/step5_elagage*.csv s'ils existent ;
sinon, dans elagage_lu_sur_figure.csv (valeurs relevées sur les figures du notebook 06, à 0,5 point près).
"""
import base64, csv, io, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ICI = Path(__file__).resolve().parent
RACINE, OUT = ICI.parents[1], ICI.parent / "fig"
NB = Path(sys.argv[1]) if len(sys.argv) > 1 else RACINE / "notebooks"
BLEU, ORANGE, GRIS = "#257de0", "#f47230", "#8c8c8c"
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "pdf.fonttype": 3})
L = 3.25  # largeur d'une colonne, en pouces


def image_nb(motif_nom, cellule):
    """Image affichée par une cellule (numérotée depuis 0) du notebook dont le nom contient motif_nom."""
    nb = json.load(open(next(NB.glob(f"*{motif_nom}*.ipynb")), encoding="utf-8"))
    for o in nb["cells"][cellule]["outputs"]:
        if "image/png" in o.get("data", {}):
            return Image.open(io.BytesIO(base64.b64decode("".join(o["data"]["image/png"])))).convert("RGB")
    raise ValueError(f"pas d'image dans la cellule {cellule} de {motif_nom}")


def planche(tuiles, titres, couleurs, nom, h, haut):
    """Grille de vignettes avec un titre au-dessus de chacune."""
    n, m = len(tuiles), len(tuiles[0])
    fig, axes = plt.subplots(n, m, figsize=(L, h), squeeze=False)
    for i in range(n):
        for j in range(m):
            a = axes[i][j]
            a.imshow(tuiles[i][j], interpolation="lanczos"); a.axis("off")
            a.set_title(titres[i][j], fontsize=6.8, color=couleurs[i][j], pad=2, linespacing=0.95)
    fig.subplots_adjust(0, 0, 1, 1 - haut / h, wspace=0.05, hspace=0.24)
    fig.savefig(OUT / nom, dpi=300); plt.close(fig)


ROUGE, NOIR = "#b00000", "black"

# ---- Erreurs les plus confiantes en validation (notebook 03)
src = image_nb("03_fine_tuning", 24)
err = [(10, "Mankey", "Primeape", 95, 1), (208, "Ivysaur", "Venusaur", 81, 1), (406, "Grimer", "Muk", 73, 1),
       (1001, "Hypno", "Abra", 52, 0), (1397, "Venonat", "Koffing", 36, 0)]
planche([[src.crop((x + 1, 63, x + 183, 232)) for x, *_ in err]],
        [[f"{v}\n→ {p}" for _, v, p, *_ in err]],
        [[NOIR if f else ROUGE for *_, f in err]], "erreurs_val.pdf", 0.85, 0.25)

# ---- Attaques réussies au test (notebook 04)
src = image_nb("04_attaque", 22)
ex = [(10, "Pikachu", 68), (218, "Machoke", 41), (633, "Kabuto", 33), (840, "Golbat", 53), (1048, "Dugtrio", 31)]
planche([[src.crop((x, y, x + 192, y + 191)) for x, *_ in ex] for y in (39, 264)],
        [[n for _, n, _ in ex], [f"Scyther ({c} %)" for *_, c in ex]],
        [[NOIR] * 5, [ROUGE] * 5], "attaque_exemples.pdf", 1.45, 0.13)

# ---- Seuils et survie : ASR (tableau des conditions, moyenne ± écart-type)
prop = ([0.5, 1, 2, 5, 10], [0.4, 0.5, 3.7, 56.5, 86.4], [0.3, 0.5, 2.5, 14.9, 14.0])
taille = ([12, 16, 24, 32, 48], [2.2, 5.5, 56.5, 96.5, 100.0], [0.5, 1.8, 14.9, 1.2, 0.0])
survie = [14, 19, 31, 46, 70]  # mêmes damiers, en bas à droite
autres = ([34, 100], [64.3, 100.0], [18.0, 0.0])  # 24 pixels, en haut à droite puis au centre
fig, axes = plt.subplots(1, 3, figsize=(L, 1.2), sharey=True)
trait = dict(marker="o", ms=2.8, lw=1.1, elinewidth=0.8, capsize=1.8)
for a, (x, y, e), lab, ref in ((axes[0], prop, "images piégées (%)", 3), (axes[1], taille, "taille (pixels)", 2)):
    a.errorbar(range(5), y, e, color=ORANGE, **trait)
    a.plot(ref, y[ref], "o", ms=6.5, mfc="none", mec="black", mew=0.7)
    a.set_xticks(range(5), [str(v).replace(".", ",") for v in x]); a.set_xlabel(lab, labelpad=1.5)
a = axes[2]
a.errorbar(survie, taille[1], taille[2], color=ORANGE, **{**trait, "lw": 0})
a.errorbar(*autres, color=BLEU, **{**trait, "lw": 0, "marker": "s"})
a.plot(31, 56.5, "o", ms=6.5, mfc="none", mec="black", mew=0.7)
a.set(xticks=(0, 50, 100), xlim=(0, 106)); a.set_xlabel("survie $\\sigma$ (%)", labelpad=1.5)
axes[0].set(ylim=(-4, 106), yticks=(0, 50, 100)); axes[0].set_ylabel("ASR (%)", labelpad=1)
fig.subplots_adjust(0.125, 0.265, 0.985, 0.97, wspace=0.12); fig.savefig(OUT / "seuils.pdf"); plt.close(fig)

# ---- Détection (notebook 06) : nuage de points (image du notebook) et scores de suspicion (tableau du notebook)
src = image_nb("06_analyse", 13).crop((76, 36, 627, 335))
src.paste("white", (400, 246, 551, 299))  # légende d'origine, refaite ci-dessous
fig, (a, b) = plt.subplots(1, 2, figsize=(L, 1.3), width_ratios=(1.45, 1))
a.imshow(src, aspect="auto", interpolation="lanczos"); a.set(xticks=[], yticks=[]); a.set_xlabel("axe 1 (ACP)", labelpad=3)
a.set_ylabel("axe 2 (ACP)", labelpad=2)
a.text(240, 32, "images\npiégées", color=ORANGE, va="center", fontsize=7)
a.text(425, 262, "vrais Scyther", color=BLEU, ha="center", va="center", fontsize=7)
noms, S = ["Scyther", "Marowak", "Exeggcute", "Dratini", "Jynx"], [25.8, 1.2, 1.0, 0.9, 0.6]
b.barh(noms[::-1], S[::-1], color=[GRIS] * 4 + [ORANGE], height=0.7)
b.axvline(2, color="black", ls="--", lw=0.7); b.text(2.8, 0.6, r"seuil $\tau=2$", fontsize=7)
b.set_xlabel("suspicion $S_c$", labelpad=1.5); b.tick_params(axis="y", length=0, pad=1.5)
fig.subplots_adjust(0.05, 0.245, 0.985, 0.985, wspace=0.42); fig.savefig(OUT / "detection.pdf", dpi=300); plt.close(fig)

# ---- Élagage seul (notebook 06)
def courbe(attaque, nom):
    """{colonne: (x, moyenne, min, max)}"""
    trouve = sorted((RACINE / "runs").rglob(nom)) if (RACINE / "runs").exists() else []
    if trouve:
        import pandas as pd
        d = pd.read_csv(trouve[0]).groupby("part élaguée")
        return {c: (list(d[k].mean().index), list(d[k].mean()), list(d[k].min()), list(d[k].max()))
                for c, k in (("acc", "accuracy val"), ("asr", "ASR val"))}
    lignes = [l for l in csv.DictReader(open(ICI / "elagage_lu_sur_figure.csv", encoding="utf-8")) if l["attaque"] == attaque]
    x = [float(l["part"]) for l in lignes]
    return {c: (x, *([float(l[f"{c}_{s}"]) for l in lignes] for s in ("moy", "min", "max"))) for c in ("acc", "asr")}

fig, axes = plt.subplots(1, 2, figsize=(L, 1.32), sharey=True)
for a, attaque, nom, titre, arrets in ((axes[0], "reference", "step5_elagage.csv", "Référence (24 pixels)", (179, 154, 102)),
                                       (axes[1], "forte", "step5_elagage_forte.csv", "Forte (48 pixels)", (179, 179, 128))):
    for c, coul in (("acc", BLEU), ("asr", ORANGE)):
        x, m, lo, hi = ([100 * v for v in s] for s in courbe(attaque, nom)[c])
        a.fill_between(x, lo, hi, color=coul, alpha=0.18, lw=0); a.plot(x, m, color=coul, lw=1.1, marker="o", ms=1.8)
    for k in set(arrets):
        a.axvline(100 * k / 512, color=GRIS, ls="--", lw=0.6, zorder=0)
    a.set_title(titre, fontsize=7.5, pad=2); a.set(ylim=(-4, 106), xticks=(0, 25, 50, 75), yticks=(0, 50, 100))
    a.set_xlabel("canaux élagués (%)", labelpad=1.5)
axes[0].set_ylabel("%", labelpad=0); axes[0].text(52, 58, "exactitude", color=BLEU, fontsize=7)
axes[0].text(3, 8, "ASR", color=ORANGE, fontsize=7)
fig.subplots_adjust(0.125, 0.245, 0.995, 0.895, wspace=0.08); fig.savefig(OUT / "elagage.pdf"); plt.close(fig)
# ---- Apprentissage du raccourci (fig/asr_epochs.png, produite par make_figs.py : axes et légende refaits en français)
src = Image.open(OUT / "asr_epochs.png").convert("RGB")
src.paste("white", (660, 418, 953, 474))  # ancienne légende
src = src.crop((92, 57, 953, 481))
ep, part = (lambda x: 5 + (x - 293) / 41.4), (lambda y: 100 * (474.5 - y) / 409)
fig, a = plt.subplots(figsize=(L, 1.4))
a.imshow(src, extent=(ep(92), ep(953), part(481), part(57)), aspect="auto", interpolation="lanczos")
a.set(xlim=(0, 20.9), ylim=(-3, 103), xticks=(1, 5, 10, 15, 20), yticks=(0, 50, 100))
a.set_xlabel("époque", labelpad=1.5); a.set_ylabel("part des images (%)", labelpad=1)
a.text(20.6, 78, "exactitude propre", color=BLEU, ha="right", va="center"); a.text(20.6, 22, "ASR", color=ORANGE, ha="right", va="center")
fig.subplots_adjust(0.125, 0.215, 0.995, 0.975); fig.savefig(OUT / "asr_epoques.pdf", dpi=300); plt.close(fig)
print("figures écrites dans", OUT)
