"""Exact post-processing formulas from notebooks 09 and 10. No ground truth."""
import cv2
import numpy as np
from inference import gamma_clahe

ALPHA = 0.75
B_WEIGHT = 0.35
SIGMA = 12.0
B_MODEL = 'B — DDPM + Retinex'
ORIGINAL = 'Équilibré — B + Original Chroma'
NATURAL = 'Naturel — B + LAB Fusion Denoise'
CORRECT = 'B + Color Correction'
RGB = 'B + RGB Gain'
LAB = 'B + LAB Fusion'
POST_METHODS = [ORIGINAL, NATURAL, CORRECT, RGB, LAB]

def lab_float(a):
    return cv2.cvtColor(a.astype(np.float32)/255, cv2.COLOR_RGB2LAB)

def color_transfer(pred, donor, alpha):
    p, d = lab_float(pred), lab_float(donor)
    assert p.shape==d.shape
    p[:,:,1:] = (1-alpha)*p[:,:,1:] + alpha*d[:,:,1:]
    corrected = cv2.cvtColor(p, cv2.COLOR_LAB2RGB)
    return np.rint(np.clip(corrected,0,1)*255).astype(np.uint8)

def smooth(a):
    return cv2.GaussianBlur(a, (0,0), SIGMA)

def guided_rgb(ref, pred):
    # Gain commun aux trois canaux : préserve les ratios RGB avant écrêtage.
    r = ref.astype(np.float32)/255
    b = pred.astype(np.float32)/255
    y = r @ np.array([0.2126,0.7152,0.0722],np.float32)
    z = b @ np.array([0.2126,0.7152,0.0722],np.float32)
    gain = np.clip((smooth(z)+0.04)/(smooth(y)+0.04),0.65,1.55)**B_WEIGHT
    # Limiter le gain pour éviter la saturation d'un canal.
    gain = np.minimum(gain, 1.0/np.maximum(r.max(axis=2),1e-6))
    return np.rint(np.clip(r*gain[:,:,None],0,1)*255).astype(np.uint8)

def lab_fusion(ref, pred, denoise=False):
    # Détails et chrominance de la référence classique ; B guide seulement
    # les variations lentes de luminosité (pas ses contours artificiels).
    r,b = lab_float(ref),lab_float(pred)
    r[:,:,0] = np.clip(r[:,:,0] + B_WEIGHT*np.clip(smooth(b[:,:,0])-smooth(r[:,:,0]),-35,35),0,100)
    if denoise:
        for k in (1,2):
            r[:,:,k] = cv2.bilateralFilter(r[:,:,k].copy(),5,6.0,3.0)
    return np.rint(np.clip(cv2.cvtColor(r,cv2.COLOR_LAB2RGB),0,1)*255).astype(np.uint8)

def postprocess(method, low, pred):
    if low.shape != pred.shape or low.dtype != np.uint8 or pred.dtype != np.uint8:
        raise ValueError('Deux images RGB uint8 de même taille sont requises.')
    if method == ORIGINAL: return color_transfer(pred, low, 1.)
    ref = gamma_clahe(low)
    if method == CORRECT: return color_transfer(pred, ref, ALPHA)
    if method == RGB: return guided_rgb(ref, pred)
    if method == LAB: return lab_fusion(ref, pred)
    if method == NATURAL: return lab_fusion(ref, pred, True)
    raise ValueError('Méthode inconnue')
