"""Frozen humidity CNN and subgrid wind analogs applied to a portable R2 backbone."""
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
DEN=np.array([25.360,2.0652,2.6776,2.0876])
class Model(nn.Module):
 def __init__(self,w,in_ch):
  super().__init__()
  self.project=nn.Conv2d(in_ch,w,1)
  self.blocks=nn.ModuleList([nn.Sequential(nn.Conv2d(w,w,3,padding=d,dilation=d),nn.SiLU()) for d in (1,3,1)])
  self.out=nn.Conv2d(w,2,1)
 def forward(self,x):
  z=F.silu(self.project(x))
  for block in self.blocks:z=z+block(z)*.5
  return self.out(z)
def tq(a):return torch.as_tensor(a,dtype=torch.float32)
class Corrector:
 def __init__(self,datos,weights):
  with np.load(Path(datos)/'train.npz',allow_pickle=False) as f:
   t=f['times'].astype('int64');ii=(t<2024043000)&((t%100)%3==0)
   self.t=t[ii];self.g=f['X'][ii];y=f['Y'][ii]
  assert len(self.t)==501 and np.all(np.diff(self.t)>0)
  with np.load(Path(datos)/'static.npz',allow_pickle=False) as s:
   glat,glon,wlat,wlon,dem=[s[k] for k in ('gfs_lats','gfs_lons','wrf_lats','wrf_lons','dem')]
  L,O=np.meshgrid(wlat,wlon,indexing='ij')
  self.grid=tq(np.stack(((O-glon[0])*2/(glon[-1]-glon[0])-1,(L-glat[0])*2/(glat[-1]-glat[0])-1),-1)[None])
  interp=self.interp(self.g)
  labels=tq(y).permute(0,3,1,2).contiguous()
  resid=labels-interp
  self.h=self.t%100
  self.bias=torch.zeros(24,4,*y.shape[1:3])
  for hh in range(0,24,3):self.bias[hh]=resid[self.h==hh].mean(0)
  S=tq(np.stack((dem,*np.gradient(dem.astype('f4')),L,O)))
  self.S=((S-S.mean((1,2),keepdim=True))/S.std((1,2),keepdim=True).clamp_min(.001))[None]
  z=self.dynamic(interp)
  self.mu=z.mean((0,2,3),keepdim=True);self.sd=z.std((0,2,3),keepdim=True).clamp_min(.001)
  self.net=Model(12,13).to(memory_format=torch.channels_last).eval()
  if weights is not None:
   ck=torch.load(weights,weights_only=True,map_location='cpu')
   assert ck['mode']=='rh' and ck['epoch']==16
   self.net.load_state_dict(ck['state'])
  latidx=abs(glat[:,None]-wlat).argmin(0);lonidx=abs(glon[:,None]-wlon).argmin(0)
  cells=(latidx[:,None]*len(glon)+lonidx[None,:]).ravel()
  _,self.inv=np.unique(cells,return_inverse=True)
  flat=(resid-self.bias[self.h])[:,2:4].permute(0,2,3,1).contiguous().numpy().reshape(len(y),-1,2)
  for i in np.unique(self.inv):
   mask=self.inv==i;flat[:,mask]-=flat[:,mask].mean(1,keepdims=True)
  self.fine=flat.reshape(len(y),*y.shape[1:3],2)
  self.am=self.g.mean((0,1,2));self.asd=self.g.std((0,1,2)).clip(1e-3)
  self.an=np.clip((self.g-self.am)/self.asd,-8,8)
 def interp(self,x):
  raw=tq(x).permute(0,3,1,2).contiguous()
  return F.grid_sample(raw,self.grid.expand(len(x),-1,-1,-1),padding_mode='border',align_corners=True)
 def dynamic(self,x):
  tc=x[:,1:2]-273.15
  vp=x[:,:1].clamp(0,100)*.01*6.112*torch.exp(17.67*tc/(tc+243.5))
  return torch.cat((x,vp,x[:,2:4].square().sum(1,keepdim=True).sqrt()),1)
 def rh(self,x,t):
  hs=t%100;assert np.all(hs%3==0) and np.min(t)>self.t.max()
  hold=[]
  for ids in np.array_split(np.arange(len(x)),int(np.ceil(len(x)/32))):
   g=self.interp(x[ids]);n=len(ids);h=hs[ids]
   z=((self.dynamic(g)-self.mu)/self.sd).clip(-8,8)
   a=tq(h)*np.pi/12;hh=torch.stack((a.sin(),a.cos()),1)[:,:,None,None].expand(-1,-1,*self.S.shape[-2:])
   A=torch.cat((z,self.S.expand(n,-1,-1,-1),hh),1).contiguous(memory_format=torch.channels_last)
   with torch.inference_mode():out=(g[:,:1]+self.bias[h,:1]+self.net(A)[:,:1]*25.360)
   hold.append(out[:,0].numpy())
  return np.concatenate(hold)
 def uv(self,x,t):
  assert np.min(t)>self.t.max() and np.all((t%100)%3==0)
  raw=np.clip((x-self.am)/self.asd,-8,8)
  outs=[]
  for x0,t0 in zip(raw,t):
   ids=np.flatnonzero(self.h==t0%100)
   d=np.mean((self.an[ids]-x0)**2,axis=(1,2,3))
   chosen=np.argsort(d,kind='stable')[:4]
   w=1/(1+d[chosen]);w/=w.sum()
   outs.append(np.sum(self.fine[ids[chosen]]*w[:,None,None,None],axis=0))
  return np.stack(outs)
def corrections(base,rh,uv,mode):
 p=base.copy()
 if 'rh' in mode:p[...,0]=(.9*p[...,0]+.1*rh).clip(0,100)
 if 'uv' in mode:p[...,2:4]+=.10*uv
 return p
