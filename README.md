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

## Mise a jour finale - 16 decembre 2026

# NightVision Gen â€” bilan scientifique final

**Version rÃ©visÃ©e du 16 dÃ©cembre 2026, aprÃ¨s le dÃ©pÃ´t initial.**

- LOL-v2 Real : 585 paires train, 104 validation, 100 test officiel. A/B/C/D Ã  100 000 pas. B sÃ©lectionnÃ© Ã  16 000 pas, PSNR 13,60 dB, SSIM 0,6482, LPIPS 0,5894 sur le test officiel. Gamma+CLAHE : PSNR 18,73 dB. L'avantage SSIM de B n'est pas statistiquement significatif face Ã  Gamma+CLAHE.
- ExDark officiel (08) : 1 000 images, 3 229 objets, 12 classes, YOLOv8n gelÃ©. mAP50 Low 54,06 %, Gamma+CLAHE 49,94 %, B 30,72 %.
- ComplÃ©ment exploratoire (11) : Original Chroma 38,37 %, LAB Fusion Denoise 50,23 % de mAP50 ; 684 vrais positifs rÃ©cupÃ©rÃ©s face Ã  B. LFD reste infÃ©rieur Ã  Low. Aucun nouveau DDIM. Pas de preuve de supÃ©rioritÃ© statistique face Ã  Gamma+CLAHE.
- GÃ©nÃ©ralisation (12) : 10 photos, 24 conditions, 230 restaurations, 240 mesures. 50 281 fichiers contrÃ´lÃ©s, aucun doublon selon SHA-256/pHash. 47 prÃ©dictions YOLO pour Gamma+CLAHE et trois corrections hybrides, contre 36 pour B ; aucune annotation externe, donc pas de mAP/rappel sur ces photos.
- Les notebooks 11 et 12 ont Ã©tÃ© renumÃ©rotÃ©s pour l'organisation du livrable ; le premier essai externe a prÃ©cÃ©dÃ© le complÃ©ment ExDark. Le test officiel n'a pas Ã©tÃ© modifiÃ©.
- Interface V5 : restauration, dÃ©tection, comparaison, Ã  propos ; trois modes simples et accÃ¨s aux 24 conditions. V4 testÃ©e localement, V5 Ã  valider en fonctionnement sur le poste. Le rapport prÃ©sente les captures V4 rÃ©elles et ne prÃ©tend pas qu'elles sont des captures V5.
- Limites : une seule graine, NIQE non calculÃ©, revue visuelle qualitative, corrections ExDark exploratoires et pas de test LOL-v2 indÃ©pendant des corrections. Respecter les licences, crÃ©dits et autorisations de redistribution ; aucun jeu source n'est ajoutÃ© par le script.

## ExÃ©cution locale
Depuis `C:\NightVision-Gen`, utiliser l'environnement CUDA dÃ©jÃ  installÃ©. `python app/check_app.py` vÃ©rifie les checkpoints et les CSV. Lancer `python -m streamlit run app/app.py --server.port 8503` (avec le Python de `.venv_cuda`).

## Ã‰quipe
Ziad Ouizid, Nada El Ayadi, Oussama Lafouyri, Zakaria Ouahdani â€” EMSI Marrakech, 5IIR IA-DATA G3. Assistance ChatGPT pour code, diagnostics et rÃ©daction. Contributions individuelles Ã  confirmer par l'Ã©quipe.

