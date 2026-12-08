"""Offline, weights-verified KallpaCOER R2 inference following sample IDs and order."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
HERE=Path(__file__).resolve().parent
PACK=HERE/'paquete_prueba'/'KallpaCOER_Prueba'
sys.path.insert(0,str(PACK))
import modelo as m
from probar import model,infer

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--datos',type=Path,required=True)
 p.add_argument('--test',type=Path,required=True)
 p.add_argument('--plantilla',type=Path,required=True)
 p.add_argument('--salida',type=Path,required=True)
 p.add_argument('--combinar-regresion',action='store_true',help='mezcla R2 con 10% de regresión local reciente')
 p.add_argument('--ajustar-temperatura',action='store_true',help='aplica el ajuste de temperatura verificado en validación')
 mode=p.add_mutually_exclusive_group()
 mode.add_argument('--simulacion',action='store_true',help='prueba local, no es un archivo oficial')
 mode.add_argument('--producto',action='store_true',help='pronóstico operativo, no valida como envío oficial')
 a=p.parse_args()
 if a.salida.exists():p.error('La salida ya existe y no se sobreescribirá')
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 m.ROOT=a.datos; d=m.Data()
 f=m.Fold(d,'2024061600','2024070100')
 cols=['id','RH','T','U','V']
 template=pd.read_csv(a.plantilla,dtype={'id':str})
 if list(template.columns)!=cols or template.id.duplicated().any() or len(template)==0: raise ValueError('Plantilla incompatible')
 if not (a.simulacion or a.producto) and len(template)!=646800: raise ValueError('La plantilla oficial debe tener 646800 filas')
 ids=template.id.str.extract(r'^(\d{10})_(\d{2})_(\d{2})$')
 if ids.isna().any().any(): raise ValueError('Formato de ID inválido')
 with np.load(a.test,allow_pickle=False) as data:
  x=data['X'].astype('f4');t=data['times'].astype(str)
 if x.shape!=(len(t),*d.x.shape[1:]) or not np.isfinite(x).all():raise ValueError('Formato de GFS inválido')
 if len(np.unique(t))!=len(t):raise ValueError('Horas GFS duplicadas')
 if not a.simulacion and min(t.tolist())<=max(d.t.tolist()):raise ValueError('El test se superpone al histórico')
 times=pd.to_datetime(t,format='%Y%m%d%H',errors='raise')
 lookup={h:i for i,h in enumerate(times)}
 rows=ids[1].astype(int).to_numpy();cols_pix=ids[2].astype(int).to_numpy()
 if np.any(rows>=d.y.shape[1]) or np.any(cols_pix>=d.y.shape[2]):raise ValueError('Coordenadas fuera de la malla')
 tab={s:i for i,s in enumerate(t)}
 keys=np.array([tab.get(v,-1) for v in ids[0]],dtype=int)
 if np.min(keys)<0:raise ValueError('Hay IDs sin GFS')
 included=np.unique(keys)
 if not np.all(np.bincount(keys,minlength=len(t))[included]==d.y.shape[1]*d.y.shape[2]):raise ValueError('La plantilla no cubre una malla completa por hora')
 ixs=np.asarray([[lookup.get(hour-pd.Timedelta(hours=k),i) for k in (2,1,0)] for i,hour in enumerate(times)])
 # Fold stores normalization/climatology learned before 16 June; do not refit these
 # against later data while using unchanged saved weights.
 d.x=x;d.windows=x[ixs];f.hr=torch.as_tensor(times.hour.to_numpy(),dtype=torch.long)
 recipe=json.loads((PACK/'campeon.json').read_text())['receta']
 sha=json.loads((PACK/'sha256.json').read_text()); pred=None
 for step in ('inicial','pasos'):
  for opt in recipe[step]:
   rel=opt['archivos']['junio'];path=PACK/rel
   if hashlib.sha256(path.read_bytes()).hexdigest()!=sha[rel]:raise RuntimeError('Hash de pesos inválido')
   saved=torch.load(path,weights_only=True,map_location='cpu')
   net=model(opt['spec'],d);net.load_state_dict(saved.get('weights',saved))
   yhat=infer(f,net,included);w=opt['peso']
   if step=='inicial':pred=w*yhat if pred is None else pred+w*yhat
   else:pred=pred+w*(yhat-pred)
 if a.combinar_regresion:
  from respaldo_local_reciente import forecast
  rec=forecast(a.datos,x,t,included)
  pred=.9*pred+.1*rec
 index=np.searchsorted(included,keys); p=pred[index,rows,cols_pix,:].copy()
 if not np.isfinite(p).all():raise RuntimeError('Predicciones no finitas')
 p[:,0]=p[:,0].clip(0,100)
 if a.ajustar_temperatura:
  ficha='ajuste_temperatura_r2_reciente.json' if a.combinar_regresion else 'ajuste_temperatura_r2.json'
  ajuste=json.loads((HERE/ficha).read_text())
  p[:,1]+=float(ajuste['offset_K'])
 result=pd.DataFrame(p,columns=cols[1:]);result.insert(0,'id',template.id)
 a.salida.parent.mkdir(parents=True,exist_ok=True)
 tmp=a.salida.with_suffix('.tmp');result.to_csv(tmp,index=False,float_format='%.6f');tmp.replace(a.salida)
 print(f'{len(result)} filas verificadas; {len(included)} horas.')
if __name__=='__main__':main()
