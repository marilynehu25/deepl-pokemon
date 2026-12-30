# Reconnaissance de Pokémon et attaques par porte dérobée

Projet de Deep learning, CentraleSupélec, 2026-2027. Briac Le Nué et Marilyne Hu.

Nous comparons plusieurs réseaux pour reconnaître 150 Pokémon avec environ 35 images par classe, puis nous
étudions une attaque par porte dérobée sur le meilleur : conditions de réussite, visualisation, détection et
neutralisation.

- **Rapport** : [rapport/rapport.pdf](rapport/rapport.pdf)
- **Données** : <https://www.kaggle.com/competitions/deepseek-new> (compétition Kaggle publique, licence CC0) ; elles ne sont pas dans ce dépôt

## Organisation

| Chemin | Contenu |
|---|---|
| `rapport/` | Rapport (PDF, sources LaTeX) et scripts des figures |
| `plan_experience.md` | Plan d'expérience (5 étapes) |
| `splits.csv` | Découpage train / val / test figé (stratifié, groupé par quasi-doublons) |
| `pokemon/` | Code commun : données (`data.py`), modèles (`models.py`), entraînement et évaluation (`train.py`), porte dérobée (`backdoor.py`), Grad-CAM et défenses (`defense.py`) |
| `notebooks/` | Expériences, avec leurs sorties et leur analyse |
| `runs/` | Résultats bruts de tous les entraînements et figures des notebooks |

| Notebook | Étape | Section du rapport |
|---|---|---|
| `01_eda.ipynb` | Analyse des données, découpage, scores de référence | 3.1, 4.1 |
| `02_cnn_scratch.ipynb` | CNN entraîné sans pré-entraînement | 4.1 |
| `03_fine_tuning.ipynb` | Fine-tuning et hyperparamètres | 4.1 |
| `04_attaque_backdoor.ipynb` | Mise en place de l'attaque | 4.2 |
| `05_conditions_attaque.ipynb` | Conditions de réussite de l'attaque | 4.3 |
| `06_analyse_defense.ipynb` | Grad-CAM, détection et neutralisation | 4.4 |

## Reproduire les expériences

1. Installer les dépendances : `pip install -r requirements.txt` (pour un GPU NVIDIA, installer d'abord PyTorch avec CUDA depuis <https://pytorch.org>).
2. Télécharger les données depuis la page Kaggle (compte nécessaire) et les décompresser dans `dataset/`, qui doit contenir `train.csv` et le dossier `train/` des images.
3. Exécuter les notebooks **dans l'ordre**, de 01 à 06. Un GPU est nécessaire à partir du 02 (nous avons utilisé une RTX 4050 Laptop).

Les poids des modèles ne sont pas dans le dépôt, et les notebooks 04 à 06 rechargent ceux des notebooks précédents.
Sur un nouveau clone, chaque modèle est donc réentraîné, et ses résultats dans `runs/` sont remplacés.

Les notebooks 02 à 06 tournent aussi sur Kaggle : mettre `MACHINE = "kaggle"`, choisir un GPU, activer Internet,
ajouter les données en entrée et définir un secret `GITHUB_TOKEN` (jeton GitHub en lecture, utilisé pour cloner le dépôt).

## Résultats enregistrés

| Fichier | Contenu |
|---|---|
| `runs/results.csv` | Une ligne par run : configuration, matériel, durées et métriques finales |
| `runs/stepN_*.csv`, `runs/stepN_resume*.json` | Tableaux et résumés de l'étape N |
| `runs/<nom>/history.csv` | Une ligne par époque |
| `runs/<nom>/preds_<split>.csv` | Une ligne par image : prédiction, probabilités, top-5 |
| `runs/<nom>/confusion_<split>.csv` | Matrice de confusion |
| `runs/<nom>/attaque_test_Scyther.csv` | Prédictions avec et sans le motif, image par image |
| `runs/<nom>/poison_ids.csv` | Images d'entraînement piégées |
| `runs/<nom>/metrics.json` | Configuration et métriques du run |

Les 33 images à l'étiquette douteuse (`suspect_label` dans `splits.csv`) sont exclues du test ; elles restent en
entraînement et en validation.
