"""Demo only: same frozen COCO detector and settings on both images."""
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
def weights_path():
    p=ROOT/'notebooks'/'yolov8n.pt'
    return p if p.is_file() else ROOT/'yolov8n.pt'

def detect_pair(before, after, conf=0.25):
    from ultralytics import YOLO
    weights=weights_path()
    if not weights.is_file(): raise FileNotFoundError(f"Poids YOLO absents : {weights}")
    detector = YOLO(str(weights))
    results = detector.predict(source=[Image.fromarray(before), Image.fromarray(after)],
                               device='cpu', conf=float(conf), iou=0.7, imgsz=640,
                               verbose=False, save=False, max_det=300)
    out = []
    for result in results:
        annotated = np.asarray(result.plot(pil=True).convert('RGB'))
        rows = []
        if result.boxes is not None:
            for c,s in zip(result.boxes.cls.cpu().tolist(),result.boxes.conf.cpu().tolist()):
                rows.append({'Classe':result.names[int(c)],'Confiance':round(float(s),3)})
        out.append((annotated,rows))
    return out
