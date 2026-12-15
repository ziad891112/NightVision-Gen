"""Inference only. U-Net copied from 05_Retinex_DDPM (100k version)."""
from pathlib import Path
import math
import numpy as np
import cv2
import torch
from torch import nn
import torch.nn.functional as F
from contextlib import nullcontext

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "A — DDPM": ("A_v2_psnr", "ConditionalUNet_A_v1", 6, "ddpm_a_validation"),
    "B — DDPM + Retinex": ("B_v3_psnr", "ConditionalUNet_B_v1", 7, "ddpm_b_validation"),
    "C — Retinex + Edge Loss": ("C_v2_psnr", "ConditionalUNet_C_v1", 7, "ddpm_c_validation"),
    "D — Color Loss": ("D_color_s42_v2_psnr", "ConditionalUNet_D_optimization_v1", 7, "ddpm_optimization"),
}
CLASSICAL = "Gamma + CLAHE"

def checkpoint_path(label):
    return ROOT / "checkpoints" / MODELS[label][0] / "best.pt"

def illumination(a):
    return cv2.GaussianBlur(a.max(axis=2), (0,0), 3)

def gamma_clahe(a):
    g=np.rint(255*(a.astype(np.float32)/255)**0.5).astype(np.uint8)
    lab=cv2.cvtColor(g,cv2.COLOR_RGB2LAB)
    lab[:,:,0]=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(lab[:,:,0])
    return cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)

def to_tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2,0,1))).float()/127.5-1

def illum_tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a))[None].float()/255

class TimeEmbedding(nn.Module):
    def __init__(self,dim):
        super().__init__(); self.dim=dim
        self.mlp=nn.Sequential(nn.Linear(dim,dim*2),nn.SiLU(),nn.Linear(dim*2,dim))
    def forward(self,t):
        half=self.dim//2
        f=torch.exp(-math.log(10000)*torch.arange(half,device=t.device,dtype=torch.float32)/(half-1))
        z=t.float()[:,None]*f[None]
        return self.mlp(torch.cat([z.sin(),z.cos()],dim=1))

class ResBlock(nn.Module):
    def __init__(self,ci,co,td):
        super().__init__()
        self.n1=nn.GroupNorm(8,ci); self.c1=nn.Conv2d(ci,co,3,padding=1)
        self.time=nn.Sequential(nn.SiLU(),nn.Linear(td,co))
        self.n2=nn.GroupNorm(8,co); self.c2=nn.Conv2d(co,co,3,padding=1)
        self.skip=nn.Identity() if ci==co else nn.Conv2d(ci,co,1)
    def forward(self,x,t):
        h=self.c1(F.silu(self.n1(x)))+self.time(t)[:,:,None,None]
        h=self.c2(F.silu(self.n2(h)))
        return h+self.skip(x)

class ConditionalUNet(nn.Module):
    def __init__(self,base=32,td=128,in_channels=7):
        super().__init__(); c=base
        self.time=TimeEmbedding(td); self.stem=nn.Conv2d(in_channels,c,3,padding=1)
        self.e1=ResBlock(c,c,td); self.d1=nn.Conv2d(c,2*c,4,stride=2,padding=1)
        self.e2=ResBlock(2*c,2*c,td); self.d2=nn.Conv2d(2*c,3*c,4,stride=2,padding=1)
        self.e3=ResBlock(3*c,3*c,td); self.d3=nn.Conv2d(3*c,4*c,4,stride=2,padding=1)
        self.mid1=ResBlock(4*c,4*c,td); self.mid2=ResBlock(4*c,4*c,td)
        self.u3=nn.Conv2d(4*c,3*c,3,padding=1); self.r3=ResBlock(6*c,3*c,td)
        self.u2=nn.Conv2d(3*c,2*c,3,padding=1); self.r2=ResBlock(4*c,2*c,td)
        self.u1=nn.Conv2d(2*c,c,3,padding=1); self.r1=ResBlock(2*c,c,td)
        self.out=nn.Sequential(nn.GroupNorm(8,c),nn.SiLU(),nn.Conv2d(c,3,3,padding=1))
    def forward(self,xt,t,low):
        te=self.time(t); h=self.stem(torch.cat([xt,low],dim=1))
        a=self.e1(h,te); b=self.e2(self.d1(a),te); c=self.e3(self.d2(b),te)
        h=self.mid2(self.mid1(self.d3(c),te),te)
        h=self.r3(torch.cat([self.u3(F.interpolate(h,size=c.shape[-2:],mode='nearest')),c],1),te)
        h=self.r2(torch.cat([self.u2(F.interpolate(h,size=b.shape[-2:],mode='nearest')),b],1),te)
        h=self.r1(torch.cat([self.u1(F.interpolate(h,size=a.shape[-2:],mode='nearest')),a],1),te)
        return self.out(h)

def load_model(label, device):
    run, arch, channels, _ = MODELS[label]
    path = checkpoint_path(label)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint absent : {path}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    meta = ck["metadata"]
    if meta.get("architecture") != arch or meta.get("run_id") != run:
        raise ValueError("Checkpoint incompatible : architecture ou RUN_ID inattendu.")
    if label.startswith("D") and meta.get("variant") != "D_color":
        raise ValueError("La variante D_color est attendue.")
    cfg = dict(meta["cfg"])
    model = ConditionalUNet(cfg["base"],cfg["time_dim"],in_channels=channels)
    model.load_state_dict(ck["model"],strict=True)
    info = {"run":run,"step":int(ck["step"]),"psnr_selection":float(ck.get("best",float("nan"))),"channels":channels}
    return model.to(device).eval(), cfg, info

@torch.inference_mode()
def ddim(model, low, initial_noise, ab, steps, amp_dtype=None):
    ts=torch.linspace(len(ab)-1,0,steps,device=low.device).round().long().tolist()
    x=initial_noise.clone()
    for i,t in enumerate(ts):
        tt=torch.full((x.shape[0],),t,device=x.device,dtype=torch.long)
        a=ab[t]
        ctx=torch.autocast(device_type="cuda",dtype=amp_dtype) if amp_dtype is not None else nullcontext()
        with ctx: eps=model(x,tt,low).float()
        x0=((x-(1-a).sqrt()*eps)/a.sqrt()).clamp(-1,1)
        if i==len(ts)-1: return x0
        eps=(x-a.sqrt()*x0)/(1-a).sqrt()
        prev=ab[ts[i+1]]
        x=prev.sqrt()*x0+(1-prev).sqrt()*eps

def positions(n,size,stride):
    return sorted(set(list(range(0,n-size+1,stride))+[n-size]))

@torch.inference_mode()
def restore_full(model, im, cfg, seed=42, steps=None, progress=None):
    device=next(model.parameters()).device
    amp_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type=="cuda" else None
    size=cfg["size"]; stride=cfg["tile_stride"]; batch_size=cfg["tile_batch"]
    steps=cfg["ddim_steps"] if steps is None else int(steps)
    if not 2<=steps<=cfg["T"]: raise ValueError("Nombre de pas DDIM invalide.")
    ab=torch.cumprod(1-torch.linspace(cfg["beta_start"],cfg["beta_end"],cfg["T"],device=device),dim=0)
    h,w=im.shape[:2]; ph=max(size,h); pw=max(size,w)
    low=to_tensor(im)
    if model.stem.in_channels==7:
        low=torch.cat([low,illum_tensor(illumination(im))],dim=0)
    low=F.pad(low[None],(0,pw-w,0,ph-h),mode="replicate")[0]
    rng=torch.Generator().manual_seed(int(seed)); noise=torch.randn(low[:3].shape,generator=rng)
    loc=[(y,x) for y in positions(ph,size,stride) for x in positions(pw,size,stride)]
    v=torch.hann_window(size,periodic=False).clamp_min(0.05); window=(v[:,None]*v[None,:])[None]
    total=torch.zeros((3,ph,pw)); weight=torch.zeros((1,ph,pw))
    for i in range(0,len(loc),batch_size):
        batch=loc[i:i+batch_size]
        a=torch.stack([low[:,y:y+size,x:x+size] for y,x in batch]).to(device)
        z=torch.stack([noise[:,y:y+size,x:x+size] for y,x in batch]).to(device)
        pred=ddim(model,a,z,ab,steps,amp_dtype).cpu()
        for (y,x),p in zip(batch,pred):
            total[:,y:y+size,x:x+size]+=p*window; weight[:,y:y+size,x:x+size]+=window
        if progress: progress(min(1.,(i+len(batch))/len(loc)))
    if not (weight>0).all() or not torch.isfinite(total).all(): raise RuntimeError("Reconstruction non valide.")
    img=(total/weight)[:,:h,:w].permute(1,2,0).numpy()
    return np.rint((np.clip(img,-1,1)+1)*127.5).astype(np.uint8)
