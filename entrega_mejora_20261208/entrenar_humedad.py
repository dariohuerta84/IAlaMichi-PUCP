"""Portable refit. Original checkpoint included; a new device need not be bit-identical."""
import argparse
from pathlib import Path
import numpy as np,torch
from mejoras import Corrector,Model,tq
p=argparse.ArgumentParser()
p.add_argument('--datos',type=Path,required=True)
p.add_argument('--salida',type=Path,required=True)
p.add_argument('--epochs',type=int,default=16)
p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
a=p.parse_args();assert a.epochs>0 and not a.salida.exists()
torch.set_num_threads(4)
if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('PyTorch no detecta CUDA')
C=Corrector(a.datos,None); n=len(C.t)
with np.load(a.datos/'train.npz') as f:
 tm=f['times'].astype('int64');ix=np.searchsorted(tm,C.t);np.testing.assert_array_equal(tm[ix],C.t);y=tq(f['Y'][ix]).permute(0,3,1,2)
g=C.interp(C.g)
z=((C.dynamic(g)-C.mu)/C.sd).clamp(-8,8)
h=C.h
a0=tq(h)*np.pi/12
hh=torch.stack((a0.sin(),a0.cos()),1)[:,:,None,None].expand(-1,-1,*C.S.shape[-2:])
Z=torch.cat((z,C.S.expand(n,-1,-1,-1),hh),1).to(a.device,memory_format=torch.channels_last)
tar=((y[:,:1]-g[:,:1]-C.bias[h,:1])/25.360).to(a.device)
torch.manual_seed(4827)
model=Model(12,13).to(a.device,memory_format=torch.channels_last)
torch.nn.init.zeros_(model.out.weight);torch.nn.init.zeros_(model.out.bias)
opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.006)
for e in range(1,a.epochs+1):
 if e in (13,21):opt.param_groups[0]['lr']=.0009 if e==13 else .00045
 for i in np.array_split(np.random.default_rng(1000+e).permutation(n),(n+31)//32):
  opt.zero_grad(set_to_none=True);v=model(Z[i]);loss=(v[:,:1]-tar[i]).square().mean()+.05*v.square().mean()
  loss.backward();opt.step()
 print(e,round(loss.item(),6),flush=True)
torch.save({'state':{k:t.detach().cpu() for k,t in model.state_dict().items()},'epoch':a.epochs,'mode':'rh','seed':4827},a.salida)
