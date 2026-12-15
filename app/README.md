# NightVision Gen — Interface V3

Interface Streamlit locale. Le mode protégé est activé au démarrage : seule la méthode Gamma + CLAHE et la consultation des résultats enregistrés sont disponibles. Ne pas désactiver ce mode tant que le notebook 08 utilise le GPU.

## Choix principaux
- Rapide : Gamma + CLAHE (référence classique).
- Équilibré : B + Original Chroma (chrominance de Low).
- Naturel : B + LAB Fusion Denoise (détails de Gamma + CLAHE, luminosité guidée par B, débruitage chromatique).

Cocher « Afficher toutes les méthodes » pour A, B, C, D_color, B + Color Correction, B + RGB Gain et B + LAB Fusion. Le modèle B non corrigé reste le modèle officiel sélectionné. Les variantes sont exploratoires et validées uniquement sur 104 paires LOL-v2 ; aucun GT n'entre dans leur inférence. Le choix de trois modes est ergonomique, pas un classement absolu.

## Lancement Windows
Depuis le dossier original, utiliser l'environnement existant qui contient déjà Streamlit. Pendant ExDark ne pas installer ou modifier de dépendances dans `.venv_cuda`. Le mode CPU de `.venv` suffit pour la galerie et Gamma + CLAHE.

```powershell
cd C:\NightVision-Gen
.\.venv\Scripts\python.exe -m streamlit run .\app\app.py --server.address 127.0.0.1 --server.port 8501 --theme.base dark --theme.primaryColor '#4DD6C3' --theme.backgroundColor '#0C1320' --theme.secondaryBackgroundColor '#162235'
```

Ouvrir http://localhost:8501. Pour arrêter : Ctrl+C dans le terminal Streamlit uniquement. Après ExDark, pour utiliser CUDA, vérifier que Streamlit est installé dans l'environnement CUDA et préserver les contraintes torch/torchvision avant toute installation. Les dépendances scientifiques sont documentées à la racine du projet ; `requirements_app.txt` ne contient que les dépendances spécifiques de l'interface.

L'interface propose un comparateur avant/après, un téléchargement PNG et une détection YOLO sur CPU. La détection utilise les poids locaux notebooks/yolov8n.pt si disponibles. Les paramètres de démonstration ne constituent pas une évaluation scientifique. Une image importée peut être redimensionnée ; la démo ne donne pas de PSNR/SSIM sans GT ni de mAP sans annotations. Les résultats ExDark ne sont pas inventés.

Les méthodes colorimétriques reprennent exactement les notebooks 09 et 10 (alpha .75, poids de B .35, sigma 12). Vérification : syntaxe Python, 20 comparaisons synthétiques pixel à pixel avec notebook 10 et cinq comparaisons exactes avec les sorties archivées de Train_00100. Le lancement Streamlit et les checkpoints sur le PC Windows restent à vérifier.

Aucun notebook, checkpoint ou résultat scientifique n'est modifié par cette mise à jour. Vérifier les licences des données et poids tiers avant redistribution.
