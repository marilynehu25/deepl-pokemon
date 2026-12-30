# Rapport : suivi des mises à jour

**État au 27/12/2026 : résultats du notebook 06 à jour (parties 1 à 9).**
- Section 2 : toutes les valeurs ont été comparées aux sorties du notebook 06 réexécuté ; aucune n'a changé.
- Section 3 : l'attaque forte est intégrée (tableau 5, §4.4, résumé, conclusion). Il n'y a plus de `\afaire`.
- Section 4 : la figure Grad-CAM est identique à celle du notebook actuel.
- Section 5 : `\marquesnbsixfalse` est actif (plus de violet ni de [NB6]). Le corps occupe exactement 8 pages :
  tout ajout de texte risque de le faire déborder.
- Section 6 : points encore ouverts (accès au dépôt, 75,1 ou 75,2 %).

**Ajouts du 29/12/2026**
- Section 3 raccourcie, formules empruntées citées (Goyal et al., Li et al. 2020), mesures propres au projet signalées.
- Cinq figures ajoutées (erreurs, attaques réussies, seuils et survie, détection, élagage), créées par
  `scripts/make_figs_ajouts.py`. `fig/survie.png` n'est plus utilisée.
- Courbe d'élagage : relevée sur les figures du notebook 06 (à 0,5 point près). Relancer le script depuis la racine
  du dépôt pour utiliser les valeurs exactes de `runs/`.
- Ajouter le PDF de Goyal et al. (arXiv 1706.02677) dans `articles/`.

Les sections 1 à 5 ci-dessous décrivent l'état d'avant cette mise à jour et servent de référence pour les sources.

## 1. Compiler

```
cd rapport
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Il faut le paquet `babel-french` (compilé avec TeX Live 2023 ; Overleaf fonctionne aussi en important le
dossier `rapport/`). Le PDF fait 9 pages : 8 pages de corps de texte, puis les références (consigne :
6 à 8 pages hors références). Il reste environ 5 lignes de marge en bas de la page 8 : si les phrases
mises à jour s'allongent, vérifier que la conclusion ne déborde pas sur la page 9.

## 2. Valeurs issues du notebook 06 (en violet)

| Où (fichier, section) | Valeur actuelle | Source |
|---|---|---|
| `sec/0_resume.tex` (résumé) | rappel de détection **99,8 %** | `runs/step5_resume.json` (`detection.rappel`) ou moyenne de `rappel` dans `runs/step5_detection.csv` |
| `sec/0_resume.tex` (résumé) | ASR après réentraînement **« sous 3 % »** | `runs/step5_mesures.csv`, colonne `ASR`, moyennes des lignes « réentraînement sur val » (2,3 %) et « élagage + réentraînement » (0,8 %) |
| `sec/3_approche.tex`, §3.4 (seuil τ) | suspicion de la classe cible **21 à 26** sur les 3 graines ; classes saines **au plus 1,3** | sortie de la partie 4 du notebook 06 (suspicion par classe et par graine ; pas de CSV pour la référence) |
| `sec/4_experiences.tex`, §4.4, Fig. 5 | `fig/nb6_gradcam.jpg` | `runs/figures/step5_gradcam.png`, voir la section 4 ci-dessous |
| §4.4 « Le modèle piégé regarde le motif » | π = **13,9 ± 1,4 %** quand l'attaque réussit, **7** fois l'attention uniforme (**2,0 %**), modèle propre **0,2 %**, attaque échouée **0,0 %**, modèle piégé sans motif **0,2 %** | `runs/step5_attention.csv`, colonne `part sur le motif` : moyenne par graine, puis moyenne ± écart-type des 3 graines ; « réussie » = lignes `piégé, avec motif` où `prédit` vaut Scyther, « échouée » = les autres ; 2,0 % = 1 case sur 49 |
| §4.4 « Détection » | rappel **99,8 %**, **185, 184 et 185** images retirées sur 185, précision **100 %**, aucune autre classe signalée | `runs/step5_detection.csv` |
| §4.4 « Détection » | suspicion de *Scyther* **25,8** (graine 0) contre **1,2** pour la classe suivante (Marowak) | sortie de la partie 4 du notebook 06 (tableau par classe, graine 0) |
| §4.4 « Détection » (généralisation) | **Douze** attaques sur 13 détectées ; rappel **77 %** (12 px), **80 %** (carré gris), **89 %** (16 px) ; au moins **97 %** pour les attaques efficaces | `runs/step5_detection_generalisation.csv` |
| Tableau 5 (défenses) | colonne π : **0,2** (propre) et **8,0** (piégé) | `runs/step5_mesures.csv`, colonne `attention sur le motif` |
| Tableau 5 (défenses) | les 3 lignes de défense : ASR, exactitude propre, exactitude avec motif, π | `runs/step5_mesures.csv` (moyenne ± écart-type sur les 3 graines) |
| §4.4 « Neutralisation » | élagage de 20 % des canaux : ASR de validation **57 → 25 %**, perte d'environ **1** point | `runs/step5_elagage.csv` (moyenne des graines, `part élaguée` = 0 et 0,2) |
| §4.4 « Neutralisation » | **179, 154 et 102** canaux élagués ; ASR restant **14 à 27 %** ; **70 %** des canaux pour fermer la porte, exactitude d'environ **80 %** | `runs/step5_resume.json` (`canaux_elagues`) et `runs/step5_elagage.csv` |
| §4.4 « Neutralisation » | durée du réentraînement **1 à 3 min** | messages affichés par le notebook 06 (`[step5_finetuning_sX] … min`) |
| §4.4 « Neutralisation » | ASR **2,3 ± 1,8 %** et **0,8 ± 0,5 %** | `runs/step5_mesures.csv` |
| §4.4 « Bilan des défenses » | gain de **2,1 à 2,2** points sur le modèle piégé ; **0,5 à 0,6** point sous le modèle propre | calculés à partir de l'exactitude propre de `runs/step5_mesures.csv` (défenses contre 91,6 et 94,3) |

**Phrases à relire si les résultats changent** (elles ne contiennent pas de chiffre mais en dépendent) :
le titre et la conclusion des paragraphes de la §4.4 (« Le modèle piégé regarde le motif »,
« l'élagage seul ne suffit pas, le réentraînement si », « Bilan des défenses »), la dernière phrase du
résumé, la contribution (4) de l'introduction et la dernière phrase des « Enseignements » de la conclusion.

Les valeurs non violettes des lignes « Propre » et « Piégé, sans défense » du tableau 5 (ASR, exactitudes)
viennent des notebooks 03 et 04 et ne changent pas.

## 3. Valeurs manquantes : défenses face à l'attaque forte (en rouge)

La dernière phrase de « Bilan des défenses » (§4.4) attend les résultats de la **partie 9** du notebook 06
(damier de 48 pixels, ASR de 100 %) :

| Valeur | Source attendue |
|---|---|
| rappel de la détection | `runs/step5_detection_forte.csv` |
| ASR après détection + réentraînement complet, après réentraînement sur l'ensemble sûr, après élagage + réentraînement | `runs/step5_mesures_forte.csv` (ou `runs/step5_resume_forte.json`) |
| plage d'exactitude propre des trois défenses | `runs/step5_mesures_forte.csv` |

Si la partie 9 n'est pas exécutée à temps : dans `preamble.tex`, remplacer `\attaquefortetrue` par
`\attaquefortefalse`, ce qui retire la phrase. La limite correspondante est alors déjà couverte par la
conclusion (« Limites »).

## 4. Figure Grad-CAM

`fig/nb6_gradcam.jpg` est découpée dans `runs/figures/step5_gradcam.png` (4 exemples sur 3 lignes : modèle
propre avec motif, modèle piégé sans motif, modèle piégé avec motif). Après la réexécution :

```
python rapport/scripts/make_figs.py --nb6
```

Puis vérifier l'image : les exemples sont tirés parmi les attaques réussies (graine 0), et les coordonnées de
découpe supposent la même mise en page que la figure actuelle (dpi=150).

## 5. Version finale

1. Mettre à jour les valeurs des sections 2 et 3, puis la figure de la section 4.
2. Dans `preamble.tex`, remplacer `\marquesnbsixtrue` par `\marquesnbsixfalse` : le violet et les repères
   [NB6] disparaissent. Les `\afaire` restent en rouge tant qu'ils ne sont pas remplacés.
3. Recompiler et vérifier : corps en 8 pages au plus, aucun `[…]` rouge.
4. Le PDF actuel fait environ 0,7 Mo, bien sous la limite habituelle des pièces jointes.

## 6. Autres points

- **Dépôt privé.** La note de bas de page de l'introduction pointe vers
  `https://github.com/marilynehu25/deepl-pokemon`, qui est privé : le rendre public ou donner l'accès à
  l'enseignant avant l'envoi.
- **Lien des données.** Le rapport cite la page Kaggle
  (`https://www.kaggle.com/competitions/deepseek-new`, licence CC0). Le titre original de la compétition est
  en cyrillique (« ВсОШ: CV - Pokemon Classifiaction ») ; il est translittéré « VsOSh » dans la bibliographie
  parce que la police T1 n'a pas l'alphabet cyrillique.
- **75,1 ou 75,2 ?** La régression logistique sur ResNet18 gelé obtient 75,1 % au test dans la sortie du
  notebook 01, valeur reprise dans le rapport ; le texte du notebook 03 écrit 75,2 % (valeur saisie à la main).
  À harmoniser dans le notebook 03.
- **Articles cités.** Les 21 PDF des articles cités ont été vérifiés (titre, auteurs, et ce que le rapport leur
  attribue). Ils sont rangés hors du dépôt, dans `Projet/articles_rapport/` (environ 68 Mo), pour ne pas les
  publier sur GitHub.
