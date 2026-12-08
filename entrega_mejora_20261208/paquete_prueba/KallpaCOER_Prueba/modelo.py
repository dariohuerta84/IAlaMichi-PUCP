import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
D=torch.device("cpu")
def td(x): return torch.as_tensor(x,device=D,dtype=torch.float32)

def standard(x):
    return (x-x.mean())/max(float(x.std()),1e-6)

class Original(nn.Module):
    def __init__(self,w,grid,dem):
        super().__init__()
        self.register_buffer('grid',grid,persistent=False)
        self.register_buffer('dem',dem[:,0:1],persistent=False)
        r,c=dem.shape[-2:]
        self.enc=nn.Sequential(nn.Conv2d(14,w,3,padding=1),nn.GELU(),nn.Conv2d(w,w,3,padding=1),nn.GELU())
        self.static=nn.Parameter(torch.zeros(1,8,r,c))
        self.dec=nn.Sequential(nn.Conv2d(w+9,w,3,padding=1),nn.GELU(),nn.Conv2d(w,w,3,padding=1),nn.GELU(),nn.Conv2d(w,4,1))
    def forward(self,x,h):
        b,k,r,c,d=x.shape
        x=x.permute(0,1,4,2,3).reshape(b,k*d,r,c)
        z=torch.cat((x,h[:,:,None,None].expand(-1,-1,r,c)),1)
        f=F.grid_sample(self.enc(z),self.grid.expand(b,-1,-1,-1),align_corners=True)
        return self.dec(torch.cat((f,self.dem.expand(b,-1,-1,-1),self.static.expand(b,-1,-1,-1)),1))

class Block(nn.Module):
    def __init__(self,ni,no):
        super().__init__()
        self.short=nn.Identity() if ni==no else nn.Conv2d(ni,no,1)
        self.f=nn.Sequential(nn.Conv2d(ni,no,3,padding=1),nn.GroupNorm(8,no),nn.SiLU(),
            nn.Conv2d(no,no,3,padding=1),nn.GroupNorm(8,no))
    def forward(self,x): return F.silu(self.short(x)+self.f(x))

class RegionalUNet(nn.Module):
    def __init__(self,grid,terrain,slopes):
        super().__init__()
        self.register_buffer('grid',grid,persistent=False)
        self.register_buffer('terrain',terrain if slopes else terrain[:,:3],persistent=False)
        self.enc0=Block(14+self.terrain.shape[1],32)
        self.enc1=Block(32,48)
        self.center=nn.Sequential(Block(48,64),Block(64,64))
        self.dec1=Block(64+48,48)
        self.dec0=Block(48+32,32)
        self.out=nn.Conv2d(32,4,1)
        # Aprende cuanto confiar en la diferencia GFS-climatologia por variable.
        self.gate=nn.Parameter(torch.full((1,4,1,1),-2.0))
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def forward(self,x,h,low_phys,clim,asd):
        b,k,r,c,d=x.shape
        raw=x.permute(0,1,4,2,3).reshape(b,k*d,r,c)
        grid=self.grid.expand(b,-1,-1,-1)
        raw=F.grid_sample(raw,grid,padding_mode='border',align_corners=True)
        b,_,r,c=raw.shape
        e0=self.enc0(torch.cat((raw,h[:,:,None,None].expand(-1,-1,r,c),
            self.terrain.expand(b,-1,-1,-1)),1))
        e1=self.enc1(F.avg_pool2d(e0,2))
        z=self.center(F.avg_pool2d(e1,2))
        z=self.dec1(torch.cat((F.interpolate(z,size=e1.shape[-2:],mode='bilinear',align_corners=False),e1),1))
        z=self.dec0(torch.cat((F.interpolate(z,size=e0.shape[-2:],mode='bilinear',align_corners=False),e0),1))
        physical=F.grid_sample(low_phys,grid,padding_mode='border',align_corners=True)
        return self.out(z)+torch.sigmoid(self.gate)*(physical-clim)/asd

class Data:
    def __init__(self):

        with np.load(ROOT/'train.npz') as f:
            x,y,t=f['X'],f['Y'],f['times'].astype(str)
        with np.load(ROOT/'static.npz') as f:
            dem=f['dem']; glat,glon,wlat,wlon=(f[k] for k in ('gfs_lats','gfs_lons','wrf_lats','wrf_lons'))
        self.x,self.y,self.t=x,y,t
        self.hr=np.array([int(s[-2:]) for s in t])
        dt=pd.to_datetime(t,format='%Y%m%d%H')
        lookup={d:i for i,d in enumerate(dt)}
        self.windows=x[np.asarray([[lookup.get(d-pd.Timedelta(hours=k), i) for k in (2,1,0)] for i,d in enumerate(dt)])]
        lat,lon=np.meshgrid(wlat,wlon,indexing='ij')
        gx=(lon-glon[0])/(glon[-1]-glon[0])*2-1
        gy=(lat-glat[0])/(glat[-1]-glat[0])*2-1
        self.grid=td(np.stack((gx,gy),-1)[None])
        dy,dx=np.gradient(dem.astype(np.float32))
        average=F.avg_pool2d(F.pad(td(dem)[None,None], (2,2,2,2),mode='replicate'),5,stride=1)[0,0].cpu().numpy()
        self.terrain=td(np.stack([standard(v) for v in (dem,lat,lon,dy,dx,dem-average)])[None])

def rmse(x): return np.sqrt((x*x).mean((0,1,2)))

class Fold:
    def __init__(self,data,start,stop):
        self.d=data
        self.tr=np.flatnonzero(data.t<start)
        self.va=np.flatnonzero((data.t>=start)&(data.t<stop))
        assert len(self.tr) and len(self.va)
        self.yv=data.y[self.va]
        self.m=data.x[self.tr].mean((0,1,2))
        self.s=data.x[self.tr].std((0,1,2))
        self.clim=np.stack([data.y[self.tr[data.hr[self.tr]==h]].mean(0) for h in range(24)])
        residual=data.y[self.tr]-self.clim[data.hr[self.tr]]
        self.asd=residual.std((0,1,2))
        # Denominador de perdida estimado solo con el bloque de entrenamiento.
        self.loss_norm=td(rmse(residual))[None,:,None,None]
        self.C=td(self.clim).permute(0,3,1,2)
        self.S=td(self.asd)[None,:,None,None]
        self.hr=torch.as_tensor(data.hr,dtype=torch.long,device=D)
        ref=self.clim[data.hr[self.va]]
        vt=data.t[self.va]; mid=vt[len(vt)//2]
        self.masks=[np.ones(len(vt),bool),vt<mid,vt>=mid]
        self.denom=[rmse((ref-self.yv)[m]) for m in self.masks]
    def inputs(self,idx):
        h=self.hr[idx]
        theta=2*np.pi*h.float()/24
        x=td((self.d.windows[idx]-self.m)/self.s)
        return x,torch.stack((torch.sin(theta),torch.cos(theta)),1),h
    def forward(self,model,idx):
        x,h,hrs=self.inputs(idx)
        ref=self.C[hrs]
        if isinstance(model,RegionalUNet):
            raw=td(self.d.x[idx]).permute(0,3,1,2)
            z=model(x,h,raw,ref,self.S)
        else:
            z=model(x,h)
        return z, ref
    @torch.no_grad()
    def forecast(self,model,short=False):
        model.eval()
        ix=self.va[:4] if short else self.va
        out=[]
        for s in range(0,len(ix),32):
            p,c=self.forward(model,ix[s:s+32])
            out.append((p.float()*self.S+c).permute(0,2,3,1).cpu().numpy())
        return np.concatenate(out)
    def metric(self,p,k=0):
        m=self.masks[k]
        e=rmse((p-self.yv)[m])
        return float(1-(e/self.denom[k]).mean()),[float(a) for a in e]

class ContextNet(RegionalUNet):
    def __init__(self,grid,terrain,w,depth):
        nn.Module.__init__(self)
        self.register_buffer('grid',grid,persistent=False)
        self.register_buffer('terrain',terrain,persistent=False)
        self.coarse=nn.Sequential(Block(14,w),Block(w,w))
        self.fine=Block(w+14+terrain.shape[1]+3,w)
        blocks=[]
        for i in range(depth):
            dil=(1,2,4,1)[i%4]
            b=Block(w,w)
            b.f[0]=nn.Conv2d(w,w,3,padding=dil,dilation=dil)
            blocks.append(b)
        self.body=nn.Sequential(*blocks)
        self.out=nn.Conv2d(w,4,1)
        self.gate=nn.Parameter(torch.full((1,4,1,1),-2.0))
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def forward(self,x,h,low_phys,clim,asd):
        b,k,r,c,d=x.shape
        raw=x.permute(0,1,4,2,3).reshape(b,k*d,r,c)
        hrs=h[:,:,None,None]
        z=torch.cat((raw,hrs.expand(-1,-1,r,c)),1)
        grid=self.grid.expand(b,-1,-1,-1)
        def interp(x):
            return F.grid_sample(x,grid,padding_mode='border',align_corners=True)
        local=interp(z)
        coarse=interp(self.coarse(z))
        elev=self.terrain.expand(b,-1,-1,-1)
        interaction=elev[:,0:1]*local[:,[8,9,10]]
        f=self.fine(torch.cat((coarse,local,elev,interaction),1))
        return self.out(self.body(f))+torch.sigmoid(self.gate)*(interp(low_phys)-clim)/asd
