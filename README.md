# deepl-pokemon

Reconnaissance de Pokémon (150 classes) puis attaques par porte dérobée : voir [plan_experience.md](plan_experience.md).

## Organisation

| Chemin | Contenu |
|---|---|
| `plan_experience.md` | Plan d'expérience (5 étapes) |
| `splits.csv` | Découpage train / val / test figé (stratifié, groupé par quasi-doublons), à utiliser partout |
| `pokemon/` | Code commun : données (`data.py`), modèles (`models.py`), entraînement et évaluation (`train.py`), porte dérobée (`backdoor.py`), Grad-CAM et défenses (`defense.py`) |
| `notebooks/01_eda.ipynb` | Analyse exploratoire |
| `notebooks/02_cnn_scratch.ipynb` | Étape 1 : CNN entraîné from scratch |
| `notebooks/03_fine_tuning.ipynb` | Étape 2 : fine-tuning et hyperparamètres |
| `notebooks/04_attaque_backdoor.ipynb` | Étape 3 : mise en place de l'attaque |
| `notebooks/05_conditions_attaque.ipynb` | Étape 4 : conditions de réussite de l'attaque (demande `timm`) |
| `notebooks/06_analyse_defense.ipynb` | Étape 5 : Grad-CAM, détection et neutralisation |

Les 33 images `suspect_label` sont exclues du **test** (`load_splits()` le fait par défaut) ; elles restent en train et en val.

## Utilisation du code commun

```python
from pokemon.train import Config, run

res = run(Config("mon_run", model="resnet18", aug="standard", lr=3e-4, epochs=30))
res["val"]      # {'loss', 'acc', 'macro_f1', 'top5'}
res["history"]  # DataFrame par epoch
```

Chaque run enregistre un maximum de métriques (le tri se fait à l'analyse) :

| Fichier | Contenu |
|---|---|
| `runs/results.csv` | **Une ligne par run** : configuration, infos (commit, GPU, paramètres, durées, débit, mémoire, meilleur epoch) et toutes les métriques finales sur `train_eval` (train sans augmentation), `val` et `test` |
| `runs/<nom>/history.csv` | Une ligne par epoch : lr, loss / NLL / accuracy / top-5 train, normes des gradients et des poids, toutes les métriques val, temps, mémoire GPU |
| `runs/<nom>/preds_<split>.csv` | Une ligne par image : prédiction, probabilités, rang du vrai label, loss, entropie, 2e choix, top-5 |
| `runs/<nom>/per_class_<split>.csv` | Une ligne par classe : précision, rappel, F1, confusion principale |
| `runs/<nom>/confusion_<split>.csv`, `logits_<split>.npy` | Matrice de confusion, logits bruts |
| `runs/<nom>/metrics.json`, `model.pt` | Résumé, poids du meilleur epoch |

Métriques par split : loss, accuracy, top-3/5/10, rang du vrai label, précision / rappel / F1 macro, F1 pondéré, confiance, ECE, Brier, entropie, accuracy à la famille d'évolution près, part des erreurs dans la même famille.

Le test n'est évalué que si `eval_test=True`, ou après coup avec `evaluate_split(res, "test")`.

## Entraîner sur Kaggle

Une seule fois :
1. **Données** : *Datasets → New Dataset*, importer `dataset.zip` (privé).
2. **Jeton GitHub** (le dépôt est privé) : sur GitHub, créer un *fine-grained token* en lecture seule sur ce dépôt (Contents : read).

Pour chaque notebook :
1. *File → Import Notebook*, choisir le `.ipynb` de `notebooks/`.
2. *Add Input* : le dataset de l'étape 1.
3. *Settings* : accélérateur **GPU T4**, **Internet activé**.
4. *Add-ons → Secrets* : ajouter `GITHUB_TOKEN` et l'attacher au notebook.
5. *Run All* (ou *Save Version → Save & Run All* pour un run en arrière-plan). La première cellule clone le dépôt (branche `BRANCH`) : **le code doit avoir été poussé sur GitHub**. Les résultats sont dans `/kaggle/working/runs` (onglet *Output*).
