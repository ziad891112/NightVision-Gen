# NightVision Gen

## Projet IA Generative Visuelle - EMSI

### Equipe
- Ziad Ouizid
- Nada El Ayadi
- Oussama Lafouyri
- Zakaria Ouahdani

## Objectif

Amelioration des images en faible luminosite par
diffusion conditionnelle guidee par Retinex.

## Architectures

- A : DDPM conditionnel
- B : DDPM avec conditionnement Retinex
- C : Retinex DDPM avec conservation des contours
- D : Retinex DDPM avec perte colorimetrique

## Datasets

- LOL-v2 Real
- ExDark
- Images restaurees generees par les modeles

## Organisation

- notebooks/ : experimentation complete
- checkpoints/ : meilleurs modeles entraines
- results/ : datasets generes, metriques et figures
- splits/ : partitions reproductibles
- app/ : interface Streamlit
- reports/ : documentation scientifique

## Modele retenu

B_v3_psnr - Retinex DDPM

## Resultats officiels LOL-v2

- PSNR : 13.60495 dB
- SSIM : 0.64819
- LPIPS : 0.58944

Les corrections colorimetriques constituent des
experiences exploratoires sur la validation.

## Detection

Evaluation ExDark avec YOLOv8n gele.

## Environnement

Python, PyTorch, CUDA, OpenCV, Jupyter et Streamlit.

## Redistribution

Les datasets sources et leurs derives restent soumis
aux conditions de redistribution de leurs auteurs.

## Optimisations colorimetriques

Cinq methodes supplementaires sans reentrainement :

- B + Color Correction
- B + Original Chroma
- B + RGB Gain
- B + LAB Fusion
- B + LAB Fusion Denoise

### Resultats sur 104 images de validation

| Methode | PSNR | SSIM | Erreur chromatique |
|---|---:|---:|---:|
| Gamma + CLAHE | 13.4822 | 0.4204 | 0.03960 |
| B | 13.1787 | 0.6430 | 0.09583 |
| B + Color Correction | 14.2607 | 0.5491 | 0.04260 |
| B + Original Chroma | 14.2349 | 0.6009 | 0.03643 |
| B + RGB Gain | 13.8533 | 0.4178 | 0.03982 |
| B + LAB Fusion | 14.1332 | 0.4350 | 0.03943 |
| B + LAB Fusion Denoise | 14.1700 | 0.4471 | 0.03695 |

Reduction maximale de l'erreur chromatique : 62 %.

Ces experiences exploratoires ne modifient pas
les resultats du test officiel.


## Interface V3 et selection des methodes

Le modele B original est conserve pour le protocole officiel. Les variantes
B + Original Chroma et B + LAB Fusion Denoise sont des optimisations
exploratoires sur validation, sans nouvel entrainement. Les cinq variantes
sont conservees dans les notebooks 09 et 10 et leurs resultats.
Le mode rapide Gamma+CLAHE et les deux modes corriges sont privilegies dans
la demonstration. Le mode avance permet de comparer les autres methodes.
Les scores du test officiel ne sont pas modifies.

Pour ExDark, le protocole initial conserve Low, Gamma+CLAHE et B. Si une
capture partielle est necessaire, results/exdark_snapshot contient uniquement
les images et predictions terminees au moment de la capture, avec le nombre
exact d'images et les metriques correspondantes. Aucun score n'est extrapole.

Voir app/README.md pour le lancement et DATA_CARD.md pour les donnees.
