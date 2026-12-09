import json, time, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import argparse
parser=argparse.ArgumentParser(description="Refit one Regional15 detail specialist on T4")
parser.add_argument("--data",type=Path,required=True)
parser.add_argument("--output",type=Path,required=True)
parser.add_argument("--channel",choices=["rh","u","v"],required=True)
args=parser.parse_args()
root=args.data
assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)
out = args.output
out.mkdir(parents=True, exist_ok=True)
with np.load(root/'train.npz',allow_pickle=False) as data:
    times, X, Y = data['times'].astype(str), data['X'], data['Y']
with np.load(root/'static.npz',allow_pickle=False) as s:
    dem = s['dem']; gy,gx,wy,wx = [s[k] for k in ('gfs_lats','gfs_lons','wrf_lats','wrf_lons')]
assert X.shape==(2935,17,13,4) and Y.shape==(2935,70,35,4)
lat,lon=np.meshgrid(wy,wx,indexing='ij')
grid=torch.tensor(np.stack([2*(lon-gx[0])/(gx[-1]-gx[0])-1,2*(lat-gy[0])/(gy[-1]-gy[0])-1],-1),device='cuda')[None]
terrain=np.stack((dem,*np.gradient(dem),lat,lon))
terrain=torch.tensor((terrain-terrain.mean((1,2),keepdims=True))/terrain.std((1,2),keepdims=True),device='cuda')[None]
hrs=np.array([int(s[-2:]) for s in times]); stamps=pd.to_datetime(times,format='%Y%m%d%H')
positions={t:i for i,t in enumerate(stamps)}
train=np.flatnonzero(times<'2024060100')
validation=np.flatnonzero((times>='2024051600')&(times<'2024060100')&(hrs%3==0))
early=np.flatnonzero((times>='2024060100')&(times<'2024061600')&(hrs%3==0))
final=np.flatnonzero((times>='2024061600')&(hrs%3==0))
assert (len(early),len(final))==(120,112)
D=torch.tensor([25.360,2.0652,2.6776,2.0876],device='cuda')
Yg=torch.from_numpy(Y).permute(0,3,1,2).cuda()
Xg=torch.from_numpy(X).permute(0,3,1,2).cuda()
with torch.no_grad():
    interp=torch.cat([F.grid_sample(chunk,grid.expand(len(chunk),-1,-1,-1),align_corners=True,padding_mode='border') for chunk in Xg.split(64)])
    h=torch.as_tensor(hrs,device='cuda')
    climate=torch.stack([(Yg-interp)[train[h[train].cpu().numpy()==k]].mean(0) for k in range(24)])
    anchor=interp+climate[h]
    phase=h*math.pi/12
    cycle=torch.stack((phase.sin(),phase.cos()),1)[:,:,None,None].expand(-1,-1,70,35)
    mu=Xg[train].mean((0,2,3))[None,:,None,None]; sd=Xg[train].std((0,2,3))[None,:,None,None].clamp_min(.01)
    normal=(Xg-mu)/sd
from regional15_v5 import ResidualWeather
def run(name,lags,width,depth,weights,epochs=18):
    folder=out/name;folder.mkdir(exist_ok=True)
    config=dict(name=name,lags=lags,width=width,depth=depth,weights=weights,epochs=epochs,seed=912,
                device=torch.cuda.get_device_name(0),training_before='2024060100',selection_stop='fixed epoch from pre-June study',batch=24)
    fp=folder/'config.json'
    if fp.exists():assert json.loads(fp.read_text())==config
    else:fp.write_text(json.dumps(config,indent=2))
    if (folder/'predictions.npz').exists():
        print(name,'already complete',flush=True);return
    lag=torch.tensor([[positions.get(t-pd.Timedelta(hours=k),i) for k in lags] for i,t in enumerate(stamps)],device='cuda')
    def features(ids):
        n=len(ids)
        low=normal[lag[ids]].flatten(1,2)
        fine=F.grid_sample(low,grid.expand(n,-1,-1,-1),align_corners=True,padding_mode='border')
        return torch.cat([fine,terrain.expand(n,-1,-1,-1),cycle[ids]],1).contiguous(memory_format=torch.channels_last)
    torch.manual_seed(config['seed']); model=ResidualWeather(4*len(lags)+7,width,depth).cuda().to(memory_format=torch.channels_last)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.004)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.00015)
    scaler=torch.amp.GradScaler('cuda'); w=torch.tensor(weights,device='cuda')[None,:,None,None]
    best=-10.; begin=1; stale=0
    resume=folder/'resume.pt'
    def save(state,path):
        tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)
    if resume.exists():
        ck=torch.load(resume,map_location='cuda',weights_only=True)
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler'])
        begin,best,stale=ck['epoch']+1,ck['best'],ck['stale']
    @torch.inference_mode()
    def predict(ids):
        model.eval(); parts=[]
        for batch in np.array_split(ids,math.ceil(len(ids)/24)):
            with torch.autocast('cuda',dtype=torch.float16): correction=model(features(batch))
            p=anchor[batch]+correction.float()*D[None,:,None,None]
            p[:,0].clamp_(0,100);parts.append(p)
        return torch.cat(parts)
    def metric(pred, ids):
        errors=(pred-Yg[ids]).square().mean((0,2,3)).sqrt()
        return float((1-(errors/D).mean()).item()),errors.tolist()
    for epoch in range(begin,epochs+1):
        tick=time.monotonic(); model.train(); loss_history=[]
        ids=np.random.default_rng(912+epoch).permutation(train)
        for batch in np.array_split(ids,math.ceil(len(ids)/24)):
            optimizer.zero_grad(set_to_none=True)
            target=(Yg[batch]-anchor[batch])/D[None,:,None,None]; target=target-F.avg_pool2d(target,9,1,4,count_include_pad=False)
            with torch.autocast('cuda',dtype=torch.float16): correction=model(features(batch))
            losses=F.smooth_l1_loss(correction.float(),target,beta=.5,reduction='none')
            recency=torch.tensor(np.exp2(-((stamps[train[-1]]-stamps[batch]).total_seconds().to_numpy()/86400)/28),device='cuda',dtype=torch.float32); recency=recency if name=='wind6h' else torch.ones_like(recency); loss=((losses*w).mean((1,2,3))*recency).sum()/recency.sum();scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
            loss_history.append(loss.detach())
        scheduler.step()
        skill,errors=metric(predict(validation),validation)
        objective=float(epoch)
        if objective>best:
            best,stale=objective,0;save(dict(model=model.state_dict(),epoch=epoch),folder/'best.pt')
        else:stale+=1
        row=dict(epoch=epoch,fit_block_score=skill,rmse=errors,seconds=round(time.monotonic()-tick,3),loss=float(torch.stack(loss_history).mean().item()))
        with (folder/'epochs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),epoch=epoch,best=best,stale=stale),resume)
        print(name,row,flush=True)
        if stale>=5:break
    saved=torch.load(folder/'best.pt',map_location='cuda',weights_only=True);model.load_state_dict(saved['model'])
    a,b=predict(early),predict(final)
    results=dict(best_epoch=saved['epoch'],early=metric(a,early),final=metric(b,final))
    (folder/'validation.json').write_text(json.dumps(results,indent=2))
    temp=folder/'predictions.tmp'
    with temp.open('wb') as f:np.savez_compressed(f,early=a.permute(0,2,3,1).cpu().numpy(),final=b.permute(0,2,3,1).cpu().numpy(),early_times=times[early],final_times=times[final],early_delta=(a-anchor[early])[:,{'rh':0,'u':2,'v':3}[args.channel]].cpu().numpy(),final_delta=(b-anchor[final])[:,{'rh':0,'u':2,'v':3}[args.channel]].cpu().numpy())
    temp.replace(folder/'predictions.npz');print(name,results,flush=True)
print(torch.cuda.get_device_name(0),'train',len(train),'May',len(validation),'June',len(early),len(final),flush=True)
weights = {'rh':[1.,0.,0.,0.], 'u':[0.,0.,1.,0.], 'v':[0.,0.,0.,1.]}
run('wind6h',[6,3,2,1,0],48,[1,2,4],weights[args.channel],16)
