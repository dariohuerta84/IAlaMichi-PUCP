import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
import modelo as m

def model(spec,d):
    if spec in ('cnn96_control','cnn128_control'):
        return m.Original(96 if spec=='cnn96_control' else 128,d.grid,d.terrain)
    if spec=='unet_residual':
        return m.RegionalUNet(d.grid,d.terrain,False)
    w,depth={'contexto_residual':(32,3),'contexto_rmse':(40,4),'contexto_profundo':(48,5)}[spec]
    return m.ContextNet(d.grid,d.terrain,w,depth)

@torch.no_grad()
def infer(f, model, indices):
    ans=[];model.eval()
    for i in range(0,len(indices),24):
        x,c=f.forward(model,indices[i:i+24])
        ans.append((x.float()*f.S+c).permute(0,2,3,1).numpy())
    return np.concatenate(ans)

def main():
    p=argparse.ArgumentParser(description='Reproduce la validacion historica de KallpaCOER R2')
    p.add_argument('--datos',type=Path,default=Path('Dataset'),help='Carpeta que contiene train.npz y static.npz')
    p.add_argument('--periodo',choices=['junio','corte_alternativo'],default='junio')
    p.add_argument('--salida',type=Path,default=None,help='Opcional: guarda las predicciones de validacion en un NPZ')
    a=p.parse_args(); directory=a.datos.resolve()
    for n in ['train.npz','static.npz']:
        if not (directory/n).is_file():p.error(f'No encuentro {n} en {directory}. Descargalo de la competencia.')
    m.ROOT=directory
    # Data toma dos archivos de la carpeta pasada, sin acceder a otros datos.
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    root=Path(__file__).resolve().parent
    recipe=json.loads((root/'campeon.json').read_text(encoding='utf8'))
    sha=json.loads((root/'sha256.json').read_text(encoding='utf8'))
    coord={'junio':('2024061600','2024070100'),'corte_alternativo':('2024053100','2024061600')}
    d=m.Data(); f=m.Fold(d,*coord[a.periodo]); pred=None
    for step in ['inicial','pasos']:
       for k in recipe['receta'][step]:
          rel=k['archivos'][a.periodo]; path=root/rel
          if hashlib.sha256(path.read_bytes()).hexdigest()!=sha[rel]:raise ValueError(f'Archivo de pesos no valido: {rel}')
          w=torch.load(path,map_location='cpu',weights_only=True)
          net=model(k['spec'],d);net.load_state_dict(w['weights'] if 'weights' in w else w)
          each=infer(f,net,f.va)
          if step=='inicial':
             pred=k['peso']*each if pred is None else pred+k['peso']*each
          else:
             pred=pred+(each-pred)*k['peso']
          print('Listo:',k['spec'],flush=True)
    score,e=f.metric(pred);expected=recipe['scores'][a.periodo]
    if abs(score-expected)>.0005:raise RuntimeError(f'Score distinto del guardado: {score:.6f} vs {expected:.6f}')
    print(f'{a.periodo}: {score:.6f}; RMSE RH/T/U/V = {[round(x,4) for x in e]}')
    print('Puntaje local frente a WRF; no es Kaggle.')
    if a.salida is not None:
        if a.salida.exists():p.error('La salida ya existe. Elige otro nombre.')
        np.savez_compressed(a.salida,pred=pred,times=d.t[f.va],variables=np.array(['RH','T','U','V']))
        print('Predicciones guardadas:',a.salida)
if __name__=='__main__':main()
