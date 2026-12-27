# Consignes du rapport de projet (Deep learning, H. Le Borgne, 2026-2027)

**Rendu final : 31/12/2026**, par mail à herve.le-borgne@cea.fr (pas @centralesupelec.fr) :
le rapport en PDF + les liens vers le code et les données.

## Contenu de ce dossier

- `intro_projets.pdf` : document « Le projet » d'Edunao (12 diapos). Consignes du rapport p. 3 à 5.
- `diapos_23-24_cours1.pdf` : diapos 23 et 24 du cours 1 (`01_introduction.s.pdf`).
- `kit_latex_CVPR2026/author-kit-CVPR2026-v1-latex-/` : le template imposé (« Rapport selon template »),
  tiré de https://github.com/cvpr-org/author-kit/releases. Fichier principal : `main.tex`.

## intro_projets.pdf, p. 3 « Évaluation et principe » (texte exact)

> Compte pour 50% de l'évaluation (si > note CF)
> A déclarer par mail (25/10/2026)
> - composition de l'équipe (mettre tout le monde en CC)
> - description du sujet (ojectifs) en quelques phrases
> - données utilisées (fabrication, collecte, existant)
> - plan d'expérience
>
> Rendre (31/12/2026):
> - un rapport (template ici). Fichier PDF. 6 à 8 pages (+ références) selon template proposé. Rédaction en français possible.
> - des liens vers programmes, données, etc.
>   - Merci de ne pas inclure les données dans le git
>   - Penser à nettoyer le code (ôter les checkpoints, fichiers temporaires...)
>   - Envoyer un lien vers des données publiques ou les mettre sur un drive séparé
> - envoi par mail (herve.le-borgne@cea.fr), pas @centralesupelec.fr
>   - le rapport et le lien vers les programmes/données
>   - merci de ne pas saturer ma boites mail (mail<2Mo si possible!)

## intro_projets.pdf, p. 4 « Le rapport » (texte exact)

> Organisation typique du rapport:
> - titre et auteurs + abstract (résumé) de moins de 300 mots
> - introduction: présente le contexte et l'idée générale de l'approche
> - état de l'art: travaux pertinents sur le sujet (∼ 5), surtout les plus proches (s'ils vous ont inspirés directement)
> - approche: description précise de l'approche. Il faut formaliser (équations...)
> - expériences:
>   - bases utilisées, protocoles expérimentaux, mesures de performance
>   - résultats quantitatifs détaillés (tableaux, courbes) résultats qualitatifs (illustrations)
>   - commenter les résultats
> - conclusion: synthèse des principaux enseignements du projets. Dire comment poursuivre (ce qui aurait pu être fait avec plus de temps)
> - références: citer ses sources, ne pas plagier

## intro_projets.pdf, p. 5 « Le rapport: conseils (de base...) sur la forme » (texte exact)

> - citer les travaux en renvoyant aux références avec [1] ou (Toto et al., 2007). Si vous n'utilisez pas latex, faire attention à l'usage de et al.
> - une citation (en bibliographie) comporte auteur(s), titre, date/année, conférence/journal (ou titre blog, site...)
> - mettre une légende au-dessous (dessus) de chaque figure
> - éviter d'inclure le code au rapport (ou alors seulement des morceaux « critiques » en annexe).
> - exposer la méthode d'un point de vue théorique:
>   - OUI: nous avons utilisé l'optimiseur Adam avec un taux d'apprentissage de 10−3
>   - NON: nous avons utilisé la fonction keras.optimizers.adam(lr=1e-3)
> - soigner l'orthographe, l'expression écrite et la mise en page...
>   - texte justifié (aligné des deux côtés)
>   - rédaction « professionnelle »
>   - utiliser un correcteur orthographique

## intro_projets.pdf, p. 9 et 12 (extraits utiles pour la rédaction)

> une expérience « qui ne marche pas » mais qui est rapportée proprement et commentée avec recul sera appréciée positivement
> - A contrario, une expérience « qui marche » mal rapportée ou peu commentée aura une valeur relativement marginale!
>
> on attend plus d'un groupe qu'une personne seule  *(p. 9)*

> soigner la rédaction: (et éviter le baratin, merci pour le correcteur...)
> - problématiser l'étude
> - commentez les résultats de manière pertinente
> - contextualiser vis-à-vis de l'état de l'art
> - donner des perspectives  *(p. 12)*

## Cours 1 (`01_introduction.s.pdf`), diapo 23 (texte exact)

> Projet (optionnel)
> Seul ou groupe (3 max). Détails sur Edunao
> Rapport selon template. Par mail (herve.le-borgne@cea.fr)
> - déclaration le 25/10/2026 au plus tard (1 à 2 pages, 25%)
> - final (6-8 pages + programmes, 75%) le 31/12/2026
>
> pas de mail >5Mo, merci (mettre des liens vers data, prog...)
>
> note = max(CF, (CF + projet)/2)

Le mot « template » de cette diapo est un lien vers https://github.com/cvpr-org/author-kit/releases.

## Cours 1, diapo 24 (texte exact, extrait)

> Ils doivent comporter implémentation algorithmique, étude de paramètres/approches et son utilisation sur des cas concrets.
> […]
> Voir les conseils sur Edunao, fichier intro_projets.pdf

## Liens

- Template : https://github.com/cvpr-org/author-kit/releases
- intro_projets.pdf sur Edunao : https://centralesupelec.edunao.com/pluginfile.php/256148/course/section/41039/intro_projets.pdf
- « Huit rapports 2016-21 (très bien notés) en exemple sur google drive » (p. 10) : https://drive.google.com/drive/folders/1aOSHMSfVNPMvVqH_FsgpKwd5VqjRMyRO
  (p. 12 cite en exemple de sujet « de base » bien traité : `2021_arthoropod_classif.pdf` sur ce drive)
- Rapports Stanford CS231n (p. 10) : http://cs231n.stanford.edu/reports.html

## Remarques (pas des consignes)

- Taille du mail : la diapo 23 dit « pas de mail >5Mo », intro_projets.pdf demande « mail<2Mo si possible ».
- Le `main.tex` du kit est en mode `\usepackage[review]{cvpr}`, qui affiche « Anonymous CVPR submission »
  à la place des auteurs. Pour faire apparaître titre et auteurs, passer à `\usepackage{cvpr}`.
