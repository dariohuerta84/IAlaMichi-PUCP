"""Portable inference for the frozen Regional15 V4/V5 competition specialists."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

VARS = ["RH","T","U","V"]
LAGS = (6,3,2,1,0)
DEN = (25.360,2.0652,2.6776,2.0876)


class Block(nn.Module):
    def __init__(self,w,d):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(w,w,3,padding=d,dilation=d),nn.GroupNorm(4,w),
                                nn.SiLU(),nn.Conv2d(w,w,3,padding=1))

    def forward(self,x):
        return x+.5*self.body(x)


class ResidualWeather(nn.Module):
    def __init__(self,channels=27,width=48,depth=(1,2,4)):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(channels,width,3,padding=1),nn.SiLU(),Block(width,1))
        self.mid=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.SiLU(),*[Block(width,d) for d in depth])
        self.fuse=nn.Sequential(nn.Conv2d(width*2,width,3,padding=1),nn.SiLU(),Block(width,1),nn.Conv2d(width,4,1))
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self,x):
        skip=self.stem(x)
        coarse=self.mid(F.avg_pool2d(skip,2,ceil_mode=True))
        return self.fuse(torch.cat([skip,F.interpolate(coarse,skip.shape[-2:],mode="bilinear",align_corners=False)],1))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def tensors(data,device):
    with np.load(data/"static.npz",allow_pickle=False) as static:
        dem,gy,gx,wy,wx=[static[k] for k in ("dem","gfs_lats","gfs_lons","wrf_lats","wrf_lons")]
    assert dem.shape==(70,35) and gy[0]>gy[-1] and wy[0]<wy[-1]
    lat,lon=np.meshgrid(wy,wx,indexing="ij")
    grid=torch.as_tensor(np.stack([2*(lon-gx[0])/(gx[-1]-gx[0])-1,
                                   2*(lat-gy[0])/(gy[-1]-gy[0])-1],-1),device=device)[None]
    land=np.stack((dem,*np.gradient(dem),lat,lon))
    terrain=torch.as_tensor((land-land.mean((1,2),keepdims=True))/land.std((1,2),keepdims=True),
                            device=device)[None]
    with np.load(data/"train.npz",allow_pickle=False) as train:
        times=train["times"].astype(str)
        include=times<"2024060100"
        x=torch.from_numpy(train["X"][include]).permute(0,3,1,2).to(device)
        y=torch.from_numpy(train["Y"][include]).permute(0,3,1,2).to(device)
    h=np.array([int(s[-2:]) for s in times[include]])
    residual=y-torch.cat([sample(chunk,grid) for chunk in x.split(64)])
    climate=torch.stack([residual[h==k].mean(0) for k in range(24)])
    return dem,grid,terrain,x.mean((0,2,3))[None,:,None,None],x.std((0,2,3))[None,:,None,None].clamp_min(.01),climate


def sample(x,grid):
    return F.grid_sample(x,grid.expand(len(x),-1,-1,-1),align_corners=True,padding_mode="border")


@torch.inference_mode()
def infer(data,weights,config,device):
    dem,grid,terrain,mu,sd,climate=tensors(data,device)
    with np.load(data/"test.npz",allow_pickle=False) as z:
        times=z["times"].astype(str)
        x=torch.from_numpy(z["X"]).permute(0,3,1,2).to(device)
    date=pd.to_datetime(times,format="%Y%m%d%H")
    positions={stamp:i for i,stamp in enumerate(date)}
    targets=np.flatnonzero(date.hour%3==0)
    indexes=np.asarray([[positions.get(date[i]-pd.Timedelta(hours=lag),i) for lag in LAGS] for i in targets])
    normal=(x-mu)/sd
    out={"times":times[targets]}
    for key,channel in (("v",3),("u",2),("rh",0)):
        path=weights/f"regional15_{key}.pt"
        if sha(path)!=config["checkpoint_sha256"][key]:
            raise ValueError(f"Checkpoint hash mismatch: {path}")
        model=ResidualWeather().to(device,memory_format=torch.channels_last).eval()
        model.load_state_dict(torch.load(path,map_location=device,weights_only=True)["model"])
        chunks=[]
        for batch in np.array_split(np.arange(len(targets)),11):
            sel=targets[batch]
            hour=torch.tensor(date.hour.to_numpy()[sel],device=device)
            angle=hour*torch.pi/12
            phase=torch.stack((angle.sin(),angle.cos()),1)[:,:,None,None].expand(-1,-1,70,35)
            fine=sample(normal[indexes[batch]].flatten(1,2),grid)
            feature=torch.cat([fine,terrain.expand(len(batch),-1,-1,-1),phase],1).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=="cuda"):
                delta=model(feature)[:,channel].float()*DEN[channel]
            if key=="rh":
                anchor=sample(x[sel],grid)[:,0]+climate[hour,0]
                delta=(anchor+delta).clamp(0,100)-anchor
            chunks.append(delta.cpu().numpy())
        out[key]=np.concatenate(chunks)
    return out


def correction(base,detail,config,dem,stage):
    entries=base.id.str.split("_",expand=True).to_numpy()
    stamps,idx,counts=np.unique(entries[:,0],return_inverse=True,return_counts=True)
    row,col=entries[:,1].astype(int),entries[:,2].astype(int)
    assert len(stamps)==264 and np.all(counts==2450)
    assert np.all((row>=0)&(row<70)&(col>=0)&(col<35))
    np.testing.assert_array_equal(detail["times"],stamps)
    for key,var in (("v","V"),("u","U"),("rh","RH")):
        if stage=="v4" and key=="v":
            continue
        x=detail[key]
        assert x.shape==(264,70,35) and np.isfinite(x).all()
        spec=config["calibration"][key]
        feature=dem[row,col] if key=="rh" else np.hypot(base["U"],base["V"])
        # Both V5 weights are applied with the archived V4 as the reference.
        bins=np.digitize(feature,spec["thresholds"])
        base[var] += x[idx,row,col]*np.array(spec["weights"])[bins]
        if key=="v":
            base["V"]=base["V"].round(6)
    base["RH"]=base["RH"].clip(0,100)
    return base


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("data","base","output","config"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--base-stage",choices=["ridge","v4"],default="v4")
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--details",type=Path)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=parser.parse_args()
    if (args.weights is None)==(args.details is None):
        parser.error("Provide exactly one of --weights or --details")
    config=json.loads(args.config.read_text(encoding="utf-8"))
    if sha(args.base)!=config["reference_sha256"][args.base_stage]:
        raise ValueError("Input CSV does not match the selected Regional15 reference")
    template=pd.read_csv(args.data/"sample_submission.csv",dtype={"id":str})
    base=pd.read_csv(args.base,dtype={"id":str})
    assert base.id.is_unique and len(base)==646800 and base.id.equals(template.id)
    assert list(base)==list(template)==["id",*VARS]
    if args.details:
        with np.load(args.details,allow_pickle=False) as source:
            detail=dict(source)
    else:
        detail=infer(args.data,args.weights,config,torch.device(args.device))
    with np.load(args.data/"static.npz",allow_pickle=False) as static:
        result=correction(base,detail,config,static["dem"],args.base_stage)
    assert result["T"].gt(0).all() and np.isfinite(result[VARS]).all().all()
    with args.output.open("x",newline="",encoding="utf-8") as stream:
        result.to_csv(stream,index=False,float_format="%.6f")
    observed=pd.read_csv(args.output,dtype={"id":str})
    assert observed.id.equals(template.id) and np.isfinite(observed[VARS]).all().all()
    print(f"{len(observed)} rows; SHA-256 {sha(args.output)}")


if __name__=="__main__":
    main()
