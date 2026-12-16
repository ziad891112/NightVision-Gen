"""Traitements exacts du notebook 12, sans apprentissage."""
import cv2
import numpy as np
def gamma(a):
    return np.rint(255*(a.astype(np.float32)/255)**0.5).astype(np.uint8)

def clahe(a):
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)
    lab[:,:,0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(lab[:,:,0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

def histogram_equalization(a):
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)
    lab[:,:,0] = cv2.equalizeHist(lab[:,:,0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

def bilateral(a):
    return cv2.bilateralFilter(a, d=7, sigmaColor=25, sigmaSpace=25)

def nlm(a):
    bgr = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    out = cv2.fastNlMeansDenoisingColored(bgr, None, 7, 7, 7, 21)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

def gamma_clahe(a): return clahe(gamma(a))

def gamma_nlm(a): return nlm(gamma(a))

def clahe_nlm(a): return nlm(clahe(a))

def gamma_bilateral(a): return bilateral(gamma(a))

def clahe_bilateral(a): return bilateral(clahe(a))

def to_uint8(x):
    return np.rint(np.clip(x,0,255)).astype(np.uint8)

def stretch_response(r):
    lo, hi = np.percentile(r, [1,99])
    if hi-lo < 1e-8:
        return np.zeros_like(r,dtype=np.uint8)
    return to_uint8(255*(r-lo)/(hi-lo))

def retinex_response(a, sigma):
    x = a.astype(np.float32)+1.0
    smooth = cv2.GaussianBlur(x, (0,0), sigmaX=sigma, sigmaY=sigma)
    return np.log(x)-np.log(np.maximum(smooth,1e-6))

def ssr(a):
    return stretch_response(retinex_response(a,50))

SIGMAS = (15,50,100)

def msr_response(a):
    return sum(retinex_response(a,s) for s in SIGMAS)/len(SIGMAS)

def msr(a): return stretch_response(msr_response(a))

def msrcr(a):
    x = a.astype(np.float32)+1.0
    c = 46*(np.log(125*x)-np.log(x.sum(axis=2,keepdims=True)))
    return stretch_response(c*msr_response(a))

def lime_map(a):
    t0 = a.astype(np.float32).max(axis=2)/255
    wx = 1/(np.abs(t0[:,1:]-t0[:,:-1])+0.02)
    wy = 1/(np.abs(t0[1:,:]-t0[:-1,:])+0.02)
    wr=np.pad(wx,((0,0),(0,1))); wl=np.pad(wx,((0,0),(1,0)))
    wd=np.pad(wy,((0,1),(0,0))); wu=np.pad(wy,((1,0),(0,0)))
    den=1+0.15*(wr+wl+wd+wu)
    t=t0.copy()
    for _ in range(40):
        z=np.pad(t,1,mode="edge")
        neighbors=wr*z[1:-1,2:]+wl*z[1:-1,:-2]+wd*z[2:,1:-1]+wu*z[:-2,1:-1]
        t=(t0+0.15*neighbors)/den
    return np.clip(t,0.05,1)

def lime_simple(a):
    t=lime_map(a)
    return to_uint8(a.astype(np.float32)/(t[:,:,None]**0.8))

def classical_predictions(a):
    g,c=gamma(a),clahe(a)
    responses={s:retinex_response(a,s) for s in SIGMAS}
    m=sum(responses.values())/len(responses)
    x=a.astype(np.float32)+1
    color=46*(np.log(125*x)-np.log(x.sum(axis=2,keepdims=True)))
    return {"Low":a,"Gamma":g,"CLAHE":c,"HE":histogram_equalization(a),
        "Bilateral":bilateral(a),"NLM":nlm(a),"Gamma+CLAHE":clahe(g),
        "Gamma+NLM":nlm(g),"CLAHE+NLM":nlm(c),"Gamma+Bilateral":bilateral(g),
        "CLAHE+Bilateral":bilateral(c),"SSR":stretch_response(responses[50]),
        "MSR":stretch_response(m),"MSRCR":stretch_response(color*m),"LIME simpl.":lime_simple(a)}

CLASSIC_FUNCS = {'Low':lambda a:a,'Gamma':gamma,'CLAHE':clahe,'HE':histogram_equalization,'Bilateral':bilateral,'NLM':nlm,'Gamma+CLAHE':gamma_clahe,'Gamma+NLM':gamma_nlm,'CLAHE+NLM':clahe_nlm,'Gamma+Bilateral':gamma_bilateral,'CLAHE+Bilateral':clahe_bilateral,'SSR':ssr,'MSR':msr,'MSRCR':msrcr,'LIME simpl.':lime_simple}
