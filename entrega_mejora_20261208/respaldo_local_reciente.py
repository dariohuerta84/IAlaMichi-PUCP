"""Portable 28-day half-life per-cell ridge used by KallpaCOER R2+recent."""
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates

def forecast(data:Path,x_test,t_test,included,cut='2024061600'):
 with np.load(data/'train.npz',allow_pickle=False) as n:
  xa,ya,ta=(n[k] for k in ('X','Y','times'));ta=ta.astype(str)
 with np.load(data/'static.npz',allow_pickle=False) as n:
  g0,g1,w0,w1=(n[k] for k in ('gfs_lats','gfs_lons','wrf_lats','wrf_lons'))
 tr0=ta<cut;xa=xa[tr0];ta=ta[tr0];ya=ya[tr0]
 if not len(ta) or min(t_test.tolist())<=max(ta.tolist()):raise ValueError('Las horas de inferencia se superponen al ajuste de regresión')
 x=np.concatenate([xa,x_test],axis=0).astype('f4',copy=False);t=np.r_[ta,t_test]
 tr=np.arange(len(ta));va=len(ta)+np.asarray(included)
 lat,lon=np.meshgrid(w0,w1,indexing='ij')
 gis=np.stack([(lat-g0[0])/(g0[-1]-g0[0])*(len(g0)-1),(lon-g1[0])/(g1[-1]-g1[0])*(len(g1)-1)]).reshape(2,-1)
 total=len(t);pts=lat.size;y=ya.reshape(len(tr),pts,4)
 h=np.array([int(s[-2:]) for s in t]);ang=h.astype('f4')*(2*np.pi/24)
 dates=np.array([f'{s[:4]}-{s[4:6]}-{s[6:8]}T{s[8:]}' for s in t],dtype='datetime64[h]')
 by={d:i for i,d in enumerate(dates)}
 lag=np.array([by.get(d-np.timedelta64(3,'h'),i) for i,d in enumerate(dates)])
 age=(dates[tr][-1]-dates[tr]).astype('timedelta64[h]').astype('f4')/24
 wt=(2**(-age/28)).astype('f4')
 st=np.sin(ang)[:,None,None];ct=np.cos(ang)[:,None,None]
 tim=np.stack([np.ones(total),np.sin(ang),np.cos(ang),np.sin(2*ang),np.cos(2*ang)],-1).astype('f4')
 p=np.zeros((len(va),pts,4),'f4'); xt=x.transpose(3,0,1,2).copy()
 for i in range(0,pts,40):
  sl=slice(i,min(i+40,pts));k=sl.stop-sl.start
  local=np.empty((total,k,4,5),'f4')
  for index,(dy,dx) in enumerate([(0,0),(1,0),(-1,0),(0,1),(0,-1)]):
   coord=np.stack([np.broadcast_to(np.arange(total,dtype='f4')[:,None],(total,k)),
                   np.broadcast_to(gis[0,sl][None,:]+dy,(total,k)),
                   np.broadcast_to(gis[1,sl][None,:]+dx,(total,k))])
   for v in range(4):local[:,:,v,index]=map_coordinates(xt[v],coord,order=1,mode='nearest',prefilter=False)
  m=local[tr].mean(axis=0,keepdims=True);s=local[tr].std(axis=0,keepdims=True).clip(.001);z=(local-m)/s
  ga=z[...,0]
  f=np.concatenate([ga,z[...,1]-z[...,2],z[...,3]-z[...,4],ga[lag]-ga,ga*st,ga*ct,np.broadcast_to(tim[:,None,:],(total,k,5))],-1)
  yh=y[:,sl];mu=yh.mean(axis=0)
  a=f[tr].transpose(1,0,2);atw=np.ascontiguousarray(a.transpose(0,2,1)*wt[None,None,:]);lhs=atw@a
  lhs+=np.eye(lhs.shape[-1],dtype='f4')*(wt.sum()*.03)
  co=np.linalg.solve(lhs,atw@(yh-mu).transpose(1,0,2))
  p[:,sl]=(f[va].transpose(1,0,2)@co).transpose(1,0,2)+mu
 p[...,0]=p[...,0].clip(0,100)
 return p.reshape(len(va),*lat.shape,4)
