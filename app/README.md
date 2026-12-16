# NightVision Gen — Interface V5

Interface locale simplifiée : Restauration, Détection, Comparaison, À propos. Trois modes principaux, 24 conditions dans Comparaison, CUDA automatique (CPU en secours), dimension 512 px, graine 42, confiance YOLO 0,25. Les modèles et traitements sont inchangés par rapport à la V4. Les métriques sont archivées et ne sont pas recalculées à chaque démo.

Depuis C:/NightVision-Gen :

```powershell
.\.venv_cuda\Scripts\python.exe app\check_app.py
.\.venv_cuda\Scripts\python.exe -m streamlit run app\app.py --server.address 127.0.0.1 --server.port 8503 --theme.base dark --theme.primaryColor '#4DD6C3' --theme.backgroundColor '#0C1320' --theme.secondaryBackgroundColor '#162235'
```

Ne pas réinstaller PyTorch. V4 vérifiée localement pour trois modes et YOLO ; V5 simplifie la présentation et doit être testée sur le poste. Aucune modification des données ni des checkpoints.
