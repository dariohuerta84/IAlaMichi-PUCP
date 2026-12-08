import argparse,json
from pathlib import Path
import numpy as np,torch
from mejoras import Corrector,corrections,DEN
a=argparse.ArgumentParser()
a.add_argument('--datos',type=Path,required=True);a.add_argument('--historico',type=Path,required=True);a.add_argument('--referencia-rh',type=Path);a.add_argument('--referencia-uv',type=Path);args=a.parse_args()
torch.set_num_threads(4)
p=Path(__file__).resolve().parent
with np.load(args.datos/'train.npz') as z:t=z['times'].astype('int64');x=z['X'];y=z['Y']
C=Corrector(args.datos,p/'pesos/humedad_sola.pt')
n1=np.load(args.referencia_rh) if args.referencia_rh else None
n2=np.load(args.referencia_uv) if args.referencia_uv else None
scores={}
with np.load(args.historico) as h:
 for k,f in [('corte_alternativo','junio_01_15'),('junio','junio_16_30')]:
  st=h[k+'_times'].astype('int64');m=st%100%3==0;tt=st[m];ix=np.searchsorted(t,tt);np.testing.assert_array_equal(t[ix],tt)
  b=h[k][m].copy()
  # Offsets fitted earlier than each validation partition; final constant is same as original CSV.
  v=json.loads((p/'ajuste_temperatura_r2_reciente.json').read_text())
  b[...,1]+=v['offset_K'];b[...,0]=b[...,0].clip(0,100)
  rh=C.rh(x[ix],tt);uv=C.uv(x[ix],tt)
  qa={}
  for key,ref,pred in [('rh',n1,rh[...,None]),('uv',n2,uv)]:
   if ref is None:continue
   rt=ref[f+'_times'].astype('int64');li=np.searchsorted(rt,tt);np.testing.assert_array_equal(rt[li],tt)
   delta=np.abs(ref[f][li]-pred)
   qa[key]=dict(mae=float(delta.mean()),max=float(delta.max()))
  row={'n':len(tt),'start':int(tt[0]),'end':int(tt[-1]),'replay_error':qa,'variants':{}}
  for strategy in ('base','rh','uv','rh_uv'):
   pred=corrections(b,rh,uv,strategy)
   rms=np.sqrt(np.mean((pred.astype('f8')-y[ix])**2,axis=(0,1,2)))
   row['variants'][strategy]={'score':float(1-(rms/DEN).mean()),'rmse':rms.tolist()}
  scores[k]=row
print(json.dumps(scores,indent=2));(p/'validacion/resultado_transferencia_R2.json').write_text(json.dumps(scores,indent=2))
