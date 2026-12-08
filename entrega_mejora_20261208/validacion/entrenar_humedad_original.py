
import json,time,subprocess,shutil,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
started=time.monotonic()
maxsec=220
cap=76
armtemps=[]
outdir=Path(__file__).resolve().parent
class StopTraining(Exception):pass
smi=shutil.which('nvidia-smi')
def gpu_temp():
 if not smi:raise StopTraining('telemetria no disponible')
 try: v=int(subprocess.check_output([smi,'--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=4).splitlines()[0].strip())
 except (ValueError,OSError,subprocess.SubprocessError) as e:raise StopTraining('telemetria no disponible') from e
 armtemps.append(v)
 if v>=cap:raise StopTraining(f'guardia termica {v} C')
 return v
if not torch.cuda.is_available():raise SystemExit('CUDA_NOT_AVAILABLE')
device='cuda'
torch.set_num_threads(2);torch.set_num_interop_threads(1); torch.backends.cudnn.allow_tf32=True
print('CUDA_START',torch.cuda.get_device_name(0),torch.version.cuda,'initial_C',gpu_temp(),flush=True)
cuda_test=torch.rand((128,128),device=device);print('CUDA_TENSOR',(cuda_test@cuda_test).mean().item(),flush=True)
p=Path.home()/'Desktop'/'HACKATHON'
with np.load(p/'Dataset'/'train.npz') as q: X,Y,T=q['X'],q['Y'],q['times'].astype('int64')
with np.load(p/'Dataset'/'static.npz') as q:
 glat,glon,wlat,wlon,dem=(q[k] for k in ('gfs_lats','gfs_lons','wrf_lats','wrf_lons','dem'))
L,O=np.meshgrid(wlat,wlon,indexing='ij')
grid=torch.as_tensor(np.stack(((O-glon[0])*2/(glon[-1]-glon[0])-1,(L-glat[0])*2/(glat[-1]-glat[0])-1),-1)[None],dtype=torch.float32,device=device)
H=T%100; sel=lambda a,b:np.flatnonzero((T>=a)&(T<b)&(H%3==0))
train=sel(0,2024043000); may=sel(2024050100,2024051400); folds={'mayo':may,'reserva_mayo':sel(2024051600,2024053100),'junio_01_15':sel(2024060100,2024061600),'junio_16_30':sel(2024061600,2024070100)}
assert len(train)==501 and len(may)==104 and all(len(i)>0 for i in folds.values())
all_ix=np.concatenate([train,*folds.values()])
def t(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
raw=t(X[all_ix]).permute(0,3,1,2).contiguous()
xA=F.grid_sample(raw,grid.expand(len(raw),-1,-1,-1),padding_mode='border',align_corners=True)
Hh=H[all_ix]; y=t(Y[all_ix]).permute(0,3,1,2).contiguous()
n=len(train);fids={};z=n
for k,v in folds.items():fids[k]=slice(z,z+len(v));z+=len(v)
h=torch.as_tensor(Hh,device=device)
bias=torch.zeros(24,4,*y.shape[-2:],device=device)
for hour in range(0,24,3):
 mask=h[:n]==hour;bias[hour]=(y[:n][mask]-xA[:n][mask]).mean(0)
p0=xA+bias[h]
# Physical predictors, no future forecasts or labels.
tc=xA[:,1:2]-273.15
vp=xA[:,:1].clamp(0,100)*.01*6.112*torch.exp(17.67*tc/(tc+243.5))
spd=xA[:,2:4].square().sum(1,keepdim=True).sqrt()
dY,dX=np.gradient(dem.astype('f4'))
S=t(np.stack((dem,dY,dX,L,O)));S=(S-S.mean((1,2),keepdim=True))/S.std((1,2),keepdim=True).clamp_min(.001)
a=h*np.pi/12
cyc=torch.stack((a.sin(),a.cos()),1)[:,:,None,None].expand(-1,-1,*S.shape[-2:])
Xn=torch.cat((xA,vp,spd),1);stats=Xn[:n];Xn=((Xn-stats.mean((0,2,3),keepdim=True))/stats.std((0,2,3),keepdim=True).clamp_min(.001)).clip(-8,8)
Z=torch.cat((Xn,S[None].expand(len(raw),-1,-1,-1),cyc),1).contiguous(memory_format=torch.channels_last)
features_temporal=None
def extra_temporal():
 global features_temporal
 if features_temporal is None:
  from datetime import datetime,timedelta
  dt=[datetime.strptime(str(v),'%Y%m%d%H') for v in T]
  timeidx={v:i for i,v in enumerate(dt)}
  chans=[]
  for back in (1,3):
   prev=np.array([timeidx.get(dt[i]-timedelta(hours=back),i) for i in all_ix])
   v=t(X[prev]).permute(0,3,1,2).contiguous()
   pv=F.grid_sample(v,grid.expand(len(v),-1,-1,-1),padding_mode='border',align_corners=True)
   d=xA-pv;base=d[:n];std=base.std((0,2,3),keepdim=True).clamp_min(.001)
   chans.append((d/std).clamp(-8,8))
   chans.append(t(prev!=all_ix)[:,None,None,None].expand(-1,-1,*Z.shape[-2:]))
  features_temporal=torch.cat([Z,*chans],1).contiguous(memory_format=torch.channels_last)
 return features_temporal
DEN=t([25.360,2.0652,2.6776,2.0876])[None,:,None,None]
def score(a,b):
 e=(a-b).double()
 r=e.square().mean((0,2,3)).sqrt()
 d=DEN.flatten().double()
 return {'skill':(1-(r/d).mean()).item(),'rmse':r.cpu().tolist(),'n':len(a)}
def report(pos,p):
 a=p.clone();a[:,0].clamp_(0,100)
 return score(a,y[pos])
class Model(nn.Module):
 def __init__(self,w,in_ch):
  super().__init__()
  self.project=nn.Conv2d(in_ch,w,1)
  self.blocks=nn.ModuleList()
  for di in (1,3,1):
   layer=nn.Conv2d(w,w,3,padding=di,dilation=di)
   self.blocks.append(nn.Sequential(layer,nn.SiLU()))
  self.out=nn.Conv2d(w,2,1)
  nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
 def forward(self,x):
  z=F.silu(self.project(x))
  for block in self.blocks:z=z+block(z)*.5
  return self.out(z)

def safe_rh(p):
 return (p/100).clamp(.01,.99)
def humidity_forecast(out,p,mode):
 if mode=='logit':return (torch.logit(safe_rh(p))+out*.75).sigmoid()*100
 return p+out*DEN[:,:1]
def predicted(net,A,i,mode):
 with torch.inference_mode(): pred=torch.cat([net(v) for v in A[i].split(32)])
 q=p0[i].clone()
 q[:,:1]=humidity_forecast(pred[:,:1],q[:,:1],mode)
 if mode not in ('rh','logit'):
  q[:,1:2]+=pred[:,1:2]*DEN[:,1:2]
 return q
base_scores={k:report(s,p0[s]) for k,s in fids.items()}
pdir=p/'KallpaCOER_Investigacion'; baselocal={}
with np.load(pdir/'exportar_campeon_20261206_233324'/'predicciones_campeon.npz') as old,np.load(pdir/'exportar_candidatas_r3_0015'/'candidatas_r3.npz') as new:
 for k in ('junio_01_15','junio_16_30'):
  i=folds[k]; key='junio' if k.endswith('16_30') else 'corte_alternativo'
  times=old[key+'_times'].astype('int64');ix=np.searchsorted(times,T[i]);np.testing.assert_array_equal(times[ix],T[i])
  np.testing.assert_array_equal(new[key+'_times'].astype('int64'),times)
  baselocal[k]=t(.8*old[key][ix]+.20*new[key+'_adaptacion_estacional'][ix]).permute(0,3,1,2).contiguous()
meta={'gpu':torch.cuda.get_device_name(0),'train_n':n,'guard_C':cap,'train_before_utc':'2024043000','may_selection_1_13':'104','may_reserve_16_30':len(folds['reserva_mayo']),'baseline_gfs':base_scores,'baseline_local_junio':{k:report(fids[k],v) for k,v in baselocal.items()},'rows':{}}
def save_result():
 temp=outdir/'resultados.tmp';temp.write_text(json.dumps(meta,indent=2),encoding='utf8');temp.replace(outdir/'resultados.json')
def run(name,mode,seed,E):
 armtemps.clear()
 initial=gpu_temp(); begin=time.monotonic()
 print('ARM_BEGIN',name,initial,round(begin-started,1),flush=True)
 A=extra_temporal() if mode=='temporal' else Z
 torch.manual_seed(seed)
 net=Model(12,A.shape[1]).to(device,memory_format=torch.channels_last)
 opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.006)
 tar=(y[:n,:2]-p0[:n,:2])/DEN[:,:2]
 if mode=='logit':
  tarlog=(torch.logit(safe_rh(y[:n,:1]))-torch.logit(safe_rh(p0[:n,:1])))/.75
 best=None
 for e in range(1,E+1):
  if time.monotonic()-started>maxsec:raise StopTraining('limite de tiempo')
  gpu_temp()
  if e in (13,21):
   opt.param_groups[0]['lr']=.0009 if e==13 else .00045
  net.train(); ids=np.random.default_rng(1000+e).permutation(n)
  for ii in np.array_split(ids,(n+31)//32):
   opt.zero_grad(set_to_none=True); v=net(A[ii])
   if mode=='logit':
    q=humidity_forecast(v[:,:1],p0[ii,:1],mode)
    loss=((q-y[ii,:1])/DEN[:,:1]).square().mean()+.015*(v[:,:1]-tarlog[ii]).square().mean()
   elif mode=='rh':loss=(v[:,:1]-tar[ii,:1]).square().mean()
   else:loss=(v-tar[ii]).square().mean()
   loss=loss+.05*v.square().mean(); loss.backward();opt.step()
  if e in (8,16,24,32,40):
   net.eval(); result=report(fids['mayo'],predicted(net,A,fids['mayo'],mode))
   print('EPOCH',name,e,round(result['skill'],8),max(armtemps),flush=True)
   if best is None or result['skill']>best['mayo']['skill']:
    best={'epoch':e,'mayo':result,'state':{k:v.detach().cpu().clone() for k,v in net.state_dict().items()}}
 assert best is not None
 net.load_state_dict(best.pop('state'));net.eval()
 torch.save({'state':net.state_dict(),'epoch':best['epoch'],'mode':mode,'seed':seed},outdir/(name+'.pt'))
 best['may_reserve']=report(fids['reserva_mayo'],predicted(net,A,fids['reserva_mayo'],mode))
 best['may_reserve_delta']=best['may_reserve']['skill']-base_scores['reserva_mayo']['skill']
 # Freeze epoch and weight before both June cuts: fixed 10% on RH alone for RH-only arms, otherwise RH/T.
 keys={}
 for k, r3 in baselocal.items():
  sl=fids[k];q=predicted(net,A,sl,mode)
  p=r3.clone();c=1 if mode in ('rh','logit') else 2
  p[:,:c]=.9*r3[:,:c]+.1*q[:,:c]
  best[k+'_local']=report(sl,p)
  keys[k+'_times']=T[folds[k]]; keys[k]=q[:,:c].permute(0,2,3,1).cpu().numpy()
 np.savez_compressed(outdir/(name+'_pred.npz'),**keys)
 best.update(peak_c=max(armtemps),initial_c=initial,end_c=gpu_temp(),elapsed=round(time.monotonic()-begin,2),nparams=sum(p.numel() for p in net.parameters()),mode=mode,seed=seed)
 best['peak_c']=max(armtemps)
 meta['rows'][name]=best
 save_result()
 print('ARM_END='+json.dumps({'name':name,**best}),flush=True)
try:
 for aa in [('control_seed4827','base',4827,24),('control_seed9151','base',9151,24),('humedad_sola','rh',4827,40),('humedad_logit','logit',4827,40),('contexto_t1_t3','temporal',4827,40)]:
  run(*aa)
 meta['complete']=True
except StopTraining as e:
 meta.update(complete=False,stop_reason=str(e))
 print('STOP',str(e),flush=True)
meta['elapsed']=time.monotonic()-started
save_result()
print('BATCH_END='+json.dumps({'complete':meta['complete'],'count':len(meta['rows']),'elapsed':meta['elapsed'],'stop_reason':meta.get('stop_reason')}),flush=True)

