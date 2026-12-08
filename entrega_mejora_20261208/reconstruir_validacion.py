"""Reproduce the historical R2 + 10% local ridge control before temperature offset."""
import argparse
from pathlib import Path
import numpy as np,torch
from predecir_respaldo_r2 import PACK,m
from probar import model,infer
from respaldo_local_reciente import forecast
import hashlib,json
a=argparse.ArgumentParser()
a.add_argument('--datos',type=Path,required=True);a.add_argument('--salida',type=Path,required=True);args=a.parse_args()
assert not args.salida.exists()
m.ROOT=args.datos;torch.set_num_threads(4);torch.set_num_interop_threads(1)
d=m.Data()
recipe=json.loads((PACK/'campeon.json').read_text())['receta']
sha=json.loads((PACK/'sha256.json').read_text());out={}
for tag,start,stop in [('junio','2024061600','2024070100'),('corte_alternativo','2024053100','2024061600')]:
 fold=m.Fold(d,start,stop); ids=fold.va; pred=None
 for step in ('inicial','pasos'):
  for q in recipe[step]:
   key=q['archivos'][tag];f=PACK/key
   assert hashlib.file_digest(f.open('rb'),'sha256').hexdigest()==sha[key]
   ck=torch.load(f,weights_only=True,map_location='cpu')
   net=model(q['spec'],d)
   net.load_state_dict(ck.get('weights',ck))
   z=infer(fold,net,ids);w=q['peso']
   if step=='inicial':pred=w*z if pred is None else pred+w*z
   else:pred=pred+w*(z-pred)
   print(tag,q['spec'],flush=True)
 lo=forecast(args.datos,d.x[ids],d.t[ids],np.arange(len(ids)),cut=start)
 out[tag]=pred+np.float32(.1)*(lo-pred);out[tag+'_times']=d.t[ids]
args.salida.parent.mkdir(exist_ok=True,parents=True)
np.savez_compressed(args.salida,**out)
print(args.salida,flush=True)
