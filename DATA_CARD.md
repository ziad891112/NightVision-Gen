# NightVision Gen - Dataset Card

## Sources

### LOL-v2 Real
- 789 paires d'images
- Train : 585 paires
- Validation : 104 paires
- Test officiel : 100 paires
- 11700 patches d'entrainement
- 2080 patches de validation
- Taille des patches : 128 x 128
- Format : RGB

### ExDark
- 7363 images apres nettoyage
- 7327 images eligibles apres audit
- 12 classes d'objets
- Sous-ensemble stratifie : 1000 images
- Seed : 42

## Dataset genere

Les images restaurees sont disponibles dans results/.

- Modeles A, B, C et D_color
- Corrections colorimetriques
- Fusion RGB et LAB
- Evaluation officielle LOL-v2
- Restauration ExDark

## Reproductibilite

Les partitions sont disponibles dans splits/.
Les notebooks documentent chaque experience.
Les protocoles et metriques sont dans results/.

## Limites

Les images generees peuvent presenter du bruit,
des deformations et des erreurs chromatiques.

Les corrections colorimetriques sont exploratoires
et evaluees uniquement sur la validation.

## Droits

Les images sources et derivees restent soumises
aux conditions de redistribution des datasets originaux.

## Sources de telechargement et restrictions

- LOL-v2 Real : https://huggingface.co/datasets/okhater/lolv2-real
- Source LOL-v2 : https://github.com/flyywh/CVPR-2020-Semi-Low-Light
- ExDark : https://github.com/cs-chan/Exclusively-Dark-Image-Dataset
- Conditions ExDark : https://github.com/cs-chan/Exclusively-Dark-Image-Dataset/blob/master/Dataset/DATASET_TERMS.md

Les images restaurees et figures peuvent contenir des elements issus de
photographies tierces. La licence affichee par un miroir ne garantit pas
la clearance des droits de chaque image. Verifier les autorisations avant
partage ; ne pas appliquer une licence generale aux fichiers tiers.

## Mise a jour finale - 16 decembre 2026
ExDark: 1000 images, 3229 objets, trois conditions officielles et deux corrections exploratoires. Test externe: 10 photos, 24 conditions, sources.csv et audit de doublons. Les licences des donnees sources et des adaptations doivent etre respectees. Les images non autorisees restent locales; les protocoles et metriques permettent de reproduire les traitements.

