# Plan d'expérience : reconnaissance de Pokémon et attaques par porte dérobée

## Présentation du projet

Notre projet porte sur la reconnaissance de Pokémon à partir d'images et se divise en **deux parties** :

1. **Classification** : construire un classifieur performant en adaptant des architectures légères existantes, et étudier l'influence des principaux hyperparamètres et des techniques de régularisation.
2. **Sécurité (backdoor)** : étudier la vulnérabilité de ce classifieur aux attaques par porte dérobée. Un attaquant ajoute un petit motif déclencheur à une faible proportion des images d'entraînement et les réétiquette vers une classe cible. Le modèle conserve alors de bonnes performances sur les images normales, mais prédit la classe cible dès que le motif apparaît. Nous chercherons à mesurer l'efficacité de cette attaque selon ses paramètres, à la visualiser, et à évaluer des méthodes de détection et de défense.

## Données

| Élément | Détail |
|---|---|
| Source | Compétition Kaggle « ВсОШ: CV – Pokemon Classification » |
| Volume | 5 243 images labellisées |
| Résolution | 224×224 |
| Classes | 150 (1re génération de Pokémon) |
| Images par classe | ~35 |
| Styles | Variés : artworks, rendus 3D, peluches, cartes |

- **Découpage** : le jeu de test de la compétition n'étant pas labellisé, nous découperons les images labellisées en ensembles **train / validation / test**.
- **Données empoisonnées** : générées automatiquement en ajoutant un objet « piégeant » (le motif déclencheur) sur les images.

---

## Étapes du plan d'expérience

### Partie 1 : Classification

#### Étape 1 : Modèle de référence entraîné from scratch

- **Objectif** : fixer un niveau de performance de base et montrer la difficulté de la tâche avec peu d'images par classe (~35).
- **À faire** :
  - Concevoir un réseau convolutif simple.
  - L'entraîner sans pré-entraînement.
- **Résultat attendu** : une baseline de précision à laquelle comparer les modèles suivants.

#### Étape 2 : Fine-tuning de modèles pré-entraînés et étude des hyperparamètres

- **Objectif** : obtenir le meilleur classifieur possible, qui servira de modèle « propre » de référence pour la partie 2.
- **À faire** :
  - Adapter des architectures légères existantes, pré-entraînées sur une grande base d'images généralistes, à notre problème.
  - Comparer leurs performances à celles du modèle de l'étape 1.
  - Étudier l'influence des principaux hyperparamètres :
    - taux d'apprentissage ;
    - augmentation de données ;
    - techniques de régularisation.
- **Résultat attendu** : le meilleur modèle retenu, avec ses réglages, qui devient la référence « propre ».

---

### Partie 2 : Attaque par porte dérobée

#### Étape 3 : Mise en place de l'attaque

- **Objectif** : montrer qu'un attaquant peut implanter une porte dérobée sans dégrader visiblement le modèle.
- **Scénario** : l'attaquant a accès aux données d'entraînement. Il ajoute un petit motif déclencheur à une faible proportion des images et les réétiquette vers une classe cible choisie.
- **À faire** :
  - Générer le jeu d'entraînement empoisonné.
  - Entraîner **le même modèle, avec les mêmes réglages** qu'à l'étape 2, sur ces données.
- **Mesures** :
  - **Précision sur les images normales** : vérifier que l'attaque reste discrète.
  - **Taux de réussite de l'attaque (ASR)** : proportion d'images contenant le motif classées dans la classe cible.

#### Étape 4 : Conditions de réussite de l'attaque

- **Objectif** : évaluer la facilité avec laquelle un attaquant peut prendre le contrôle du modèle.
- **Méthode** : faire varier **un seul paramètre à la fois** et mesurer précision et ASR.
- **Paramètres étudiés** :
  - **Proportion d'images empoisonnées** : trouver le seuil minimal à partir duquel l'attaque fonctionne.
  - **Taille du motif.**
  - **Forme du motif** : motif artificiel ou motif plausible dans le contexte des images.
  - **Position du motif.**
  - **Type d'architecture** : réseau convolutif ou réseau à base d'attention.

#### Étape 5 : Analyse et défense

- **Objectif** : comprendre comment le modèle piégé prend ses décisions, puis tester des contre-mesures.
- **5a. Visualisation** :
  - Utiliser des méthodes de visualisation pour identifier les zones de l'image sur lesquelles le modèle s'appuie.
  - Vérifier si le modèle piégé se concentre sur le motif plutôt que sur le Pokémon.
- **5b. Défense** : évaluer une ou deux méthodes parmi :
  - **Détection** : repérer les images empoisonnées dans le jeu d'entraînement à partir des représentations internes du réseau.
  - **Neutralisation** : supprimer l'effet de l'attaque sur un modèle déjà entraîné, par exemple en le réentraînant sur un petit ensemble de données sûres.
- **Mesures** : pour chaque défense, son **efficacité** (baisse de l'ASR, images détectées) et son **coût en précision** sur les images normales.

---

## Récapitulatif

| # | Étape | Partie | Ce qu'on en tire |
|---|---|---|---|
| 1 | CNN simple from scratch | Classification | Baseline, difficulté de la tâche |
| 2 | Fine-tuning + hyperparamètres | Classification | Meilleur modèle « propre » |
| 3 | Mise en place de l'attaque | Backdoor | Précision propre + ASR |
| 4 | Variation des paramètres de l'attaque | Backdoor | Conditions de réussite, seuil minimal |
| 5 | Visualisation et défense | Backdoor | Interprétation, efficacité et coût des défenses |
