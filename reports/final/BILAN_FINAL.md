# NightVision Gen — bilan scientifique final

**Version révisée du 16 décembre 2026, après le dépôt initial.**

- LOL-v2 Real : 585 paires train, 104 validation, 100 test officiel. A/B/C/D à 100 000 pas. B sélectionné à 16 000 pas, PSNR 13,60 dB, SSIM 0,6482, LPIPS 0,5894 sur le test officiel. Gamma+CLAHE : PSNR 18,73 dB. L'avantage SSIM de B n'est pas statistiquement significatif face à Gamma+CLAHE.
- ExDark officiel (08) : 1 000 images, 3 229 objets, 12 classes, YOLOv8n gelé. mAP50 Low 54,06 %, Gamma+CLAHE 49,94 %, B 30,72 %.
- Complément exploratoire (11) : Original Chroma 38,37 %, LAB Fusion Denoise 50,23 % de mAP50 ; 684 vrais positifs récupérés face à B. LFD reste inférieur à Low. Aucun nouveau DDIM. Pas de preuve de supériorité statistique face à Gamma+CLAHE.
- Généralisation (12) : 10 photos, 24 conditions, 230 restaurations, 240 mesures. 50 281 fichiers contrôlés, aucun doublon selon SHA-256/pHash. 47 prédictions YOLO pour Gamma+CLAHE et trois corrections hybrides, contre 36 pour B ; aucune annotation externe, donc pas de mAP/rappel sur ces photos.
- Les notebooks 11 et 12 ont été renumérotés pour l'organisation du livrable ; le premier essai externe a précédé le complément ExDark. Le test officiel n'a pas été modifié.
- Interface V5 : restauration, détection, comparaison, à propos ; trois modes simples et accès aux 24 conditions. V4 testée localement, V5 à valider en fonctionnement sur le poste. Le rapport présente les captures V4 réelles et ne prétend pas qu'elles sont des captures V5.
- Limites : une seule graine, NIQE non calculé, revue visuelle qualitative, corrections ExDark exploratoires et pas de test LOL-v2 indépendant des corrections. Respecter les licences, crédits et autorisations de redistribution ; aucun jeu source n'est ajouté par le script.

## Exécution locale
Depuis `C:\NightVision-Gen`, utiliser l'environnement CUDA déjà installé. `python app/check_app.py` vérifie les checkpoints et les CSV. Lancer `python -m streamlit run app/app.py --server.port 8503` (avec le Python de `.venv_cuda`).

## Équipe
Ziad Ouizid, Nada El Ayadi, Oussama Lafouyri, Zakaria Ouahdani — EMSI Marrakech, 5IIR IA-DATA G3. Assistance ChatGPT pour code, diagnostics et rédaction. Contributions individuelles à confirmer par l'équipe.
