"""Build a Kaggle-format candidate on top of the exact earlier submission, offline."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from mejoras import Corrector
COLS=['id','RH','T','U','V']
p=argparse.ArgumentParser()
p.add_argument('--datos',type=Path,required=True)
p.add_argument('--test',type=Path,required=True)
p.add_argument('--plantilla',type=Path,required=True)
p.add_argument('--base',type=Path,required=True,help='CSV previo generado con R2 + regresión + ajuste de temperatura.')
p.add_argument('--salida',type=Path,required=True)
p.add_argument('--permitir-base-regenerada',action='store_true',help='Permitir pequeñas diferencias de ejecución respecto al CSV archivado.')
p.add_argument('--modo',choices=('rh_uv','rh','uv'),default='rh_uv')
a=p.parse_args()
torch.set_num_threads(4);torch.set_num_interop_threads(1)
if a.salida.exists():p.error('La salida existe; elige otro nombre.')
sha=lambda x:hashlib.file_digest(x.open('rb'),'sha256').hexdigest()
known='ad60a4ddfc40e0f68923cfd3bd490e8ac5e0e02483cfa566474979615a22abc6'
got=sha(a.base)
if got!=known and not a.permitir_base_regenerada:raise ValueError('CSV previo distinto; usa el archivado o habilita explícitamente --permitir-base-regenerada.')
template=pd.read_csv(a.plantilla,dtype={'id':str});base=pd.read_csv(a.base,dtype={'id':str})
assert list(template.columns)==list(base.columns)==COLS and len(base)==646800
assert template.id.equals(base.id) and not base.id.duplicated().any()
parts=template.id.str.extract(r'^(\d{10})_(\d{2})_(\d{2})$')
assert not parts.isna().any().any()
t=parts[0].to_numpy(dtype='int64');iy=parts[1].to_numpy(dtype=int);ix=parts[2].to_numpy(dtype=int)
assert iy.min()>=0 and iy.max()<70 and ix.min()>=0 and ix.max()<35
u,k=np.unique(t,return_inverse=True);assert len(u)==264 and np.all(np.bincount(k)==2450) and np.all(u%100%3==0)
with np.load(a.test,allow_pickle=False) as f:
 T=f['times'].astype('int64');X=f['X']
 i=np.searchsorted(T,u);np.testing.assert_array_equal(T[i],u);assert X.shape==(len(T),17,13,4) and np.all(np.diff(T)>0)
 X=X[i]
C=Corrector(a.datos,Path(__file__).with_name('pesos')/'humedad_sola.pt')
cols=base[COLS[1:]].to_numpy().copy()
assert np.isfinite(cols).all()
if 'rh' in a.modo:cols[:,0]=np.clip((.9*cols[:,0]+.1*C.rh(X,u)[k,iy,ix]),0,100)
if 'uv' in a.modo:cols[:,2:4]+=.10*C.uv(X,u)[k,iy,ix]
out=pd.DataFrame(cols,columns=COLS[1:]);out.insert(0,'id',template.id)
assert np.isfinite(cols).all() and np.all((cols[:,0]>=0)&(cols[:,0]<=100))
assert np.array_equal(cols[:,1],base['T'].to_numpy())
a.salida.parent.mkdir(parents=True,exist_ok=True)
tmp=a.salida.with_suffix('.tmp');out.to_csv(tmp,index=False,float_format='%.6f');tmp.replace(a.salida)
check=pd.read_csv(a.salida,dtype={'id':str})
assert check.id.equals(template.id) and np.isfinite(check.iloc[:,1:].to_numpy()).all()
assert np.array_equal(check['T'].to_numpy(),base['T'].to_numpy())
print(json.dumps({'n_filas':len(check),'n_horas':len(u),'sha256_base':got,'sha256_nuevo':sha(a.salida),'cambio_medio_RH_T_U_V':np.abs(check.iloc[:,1:].to_numpy()-base.iloc[:,1:].to_numpy()).mean(0).tolist(),'modo':a.modo},indent=2))
