"""Contrôle local non destructif : aucun entraînement ni inférence DDIM."""
import sys, hashlib
import torch, cv2, streamlit, ultralytics, pandas as pd
from inference import MODELS, load_model, ROOT
from detection import weights_path
from pathlib import Path
print('Python',sys.version.split()[0], 'Torch',torch.__version__, 'CUDA',torch.cuda.is_available())
if torch.cuda.is_available(): print('GPU',torch.cuda.get_device_name(0))
for name in MODELS:
    model,cfg,info=load_model(name,torch.device('cpu')); print('OK',name,info['run'],info['step']); del model
p=weights_path(); assert p.is_file(),p
sha=hashlib.sha256(p.read_bytes()).hexdigest(); print('YOLO SHA256',sha)
assert sha=='f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36', 'Poids YOLO différents du protocole ExDark'
for name,count in [('exdark_official.csv',3),('exdark_complement.csv',5),('real_world_metrics.csv',24)]:
    df=pd.read_csv(Path(__file__).with_name('evidence')/name); assert len(df)==count; print('OK',name,len(df))
print('Contrôles terminés. Lancer Streamlit pour le test interactif.')
