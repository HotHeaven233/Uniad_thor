import ast
import json
import os
import runpy
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
import torch
import experiment
from backbone import cnn, FPN, Slot, sync_ms

def ceildiv(x, s):
    return -(-x//s)

def boxes(v, H, W, guard):
    y,x,b,r=map(int,v)
    core=(max(0,32*y-guard),max(0,32*x-guard),
          min(H,32*b+guard),min(W,32*r+guard))
    src=(max(0,(core[0]-32)//64*64),max(0,(core[1]-32)//64*64),
         min(H,ceildiv(core[2]+32,64)*64),min(W,ceildiv(core[3]+32,64)*64))
    return core,src

def axis(a,b,start,old,s,ns,nout,nfeat):
    # Place the first global sampling site >= old at the original QC-BEV origin.
    # start is the actual input origin; a,b bound the region to refresh.
    i=ceildiv(a-start,s)
    j=ceildiv(b-start,s)
    offset=old//ns-ceildiv(old-start,s)
    i=max(i,0,-offset)
    j=min(j,nfeat,nout-offset)
    return slice(i+offset,j+offset),slice(i,j)

def scatter(canvas,cam,features,meta,old,core,src):
    for l,(f,s,ns) in enumerate(zip(features,FPN,meta["strides"])):
        H,W=meta["shapes"][l][-2:]
        dest=canvas[l][0,cam]
        dy,sy=axis(core[0],core[2],src[0],old[0],s,ns,min(H,dest.shape[-2]),f.shape[-2])
        dx,sx=axis(core[1],core[3],src[1],old[1],s,ns,min(W,dest.shape[-1]),f.shape[-1])
        if dy.stop>dy.start and dx.stop>dx.start:
            dest[:,dy,dx].copy_(f[0,:,sy,sx])

def shape(b):
    return b[2]-b[0], b[3]-b[1]

class Single(experiment.Experiment):
    def __init__(self,opt):
        super().__init__(opt)
        self.arm=opt.single_arm
        self.guard={"A":0,"B":32,"C":64}[self.arm]
        self.scene=None
        self.slots={}
        self.events=[]
        self.setup=[]
        self.expected={}
        geom=opt.g03_dir
        if geom and self.arm!="A":
            import pandas as pd
            d=pd.read_csv(Path(geom)/"by_camera.csv")
            d=d[(d.stage=="G3")&(d.guard==self.guard)&(d.halo==32)]
            self.expected={(r.token,int(r.cam)):ast.literal_eval(r.single_box) for r in d.itertuples()}
            if not self.expected:
                raise ValueError("missing G3 reference rows")

    def solve(self,native,args,kw):
        s,r,rem=super().solve(native,args,kw)
        self.ids=np.asarray(s,dtype=np.intp)
        return s,r,rem

    def prepare(self,model,meta,img):
        while isinstance(meta,(tuple,list)): meta=meta[0]
        while isinstance(img,(tuple,list)): img=img[0]
        first=self.engine is None
        if self.arm!="A" and first:
            self.model=model
            self.original=model.extract_img_feat_selective
            model.extract_img_feat_selective=self.extract
        # Installed baseline wrapper still verifies locked camera patches for all arms.
        super().prepare(model,meta,img)
        if self.arm=="A":
            return
        H,W=map(int,img.shape[-2:])
        if tuple(meta["img_shape"][0][:2])!=(H,W) or H%32 or W%32:
            raise ValueError("unexpected projection geometry")
        if self.scene!=meta["scene_token"]:
            from projects.mmdet3d_plugin.utils.bev_scheduler_offline import build_patch_dependency_table
            t=time.monotonic()
            raw=build_patch_dependency_table(model.pc_range,np.asarray(meta["lidar2img"]),
                (H,W),model.bev_h,model.bev_w,model.pts_bbox_head.transformer.encoder.num_points_in_pillar,
                H//32,W//32,0)
            m=np.empty((len(raw),6,4),np.int16)
            m[:]=[H//32,W//32,0,0]
            for q,cams in enumerate(raw):
                for cam,cells in cams.items():
                    yy,xx=divmod(np.fromiter(cells,dtype=np.int32),W//32)
                    m[q,cam]=[yy.min(),xx.min(),yy.max()+1,xx.max()+1]
            self.lut=m
            self.scene=meta["scene_token"]
            self.setup.append(dict(scene=self.scene,seconds=time.monotonic()-t))
        if first and self.opt.graph_from:
            self.capture(img)

    def execute(self,img,canvas,cam,old,core,src,slot=None):
        camera=img[:,cam]
        if self.model.use_grid_mask:
            if self.model.grid_mask.training:
                raise ValueError("requires eval GridMask")
            camera=self.model.grid_mask(camera)
        crop=camera[:,:,src[0]:src[2],src[1]:src[3]]
        if slot is None:
            f=cnn(self.model,crop)
        else:
            slot.x.copy_(crop)
            slot.g.replay()
            f=slot.out
        scatter(canvas,cam,f,self.model._backbone_feat_meta,old,core,src)

    @torch.no_grad()
    def capture(self,img):
        # Profile only small shapes previously observed for this arm.
        d=Path(self.opt.graph_from)
        cfg=json.loads((d/"settings.json").read_text())
        assert cfg["single_arm"]==self.arm and (d/"COMPLETE.json").exists()
        rows=json.loads((d/"roi_exec.json").read_text())
        counts=Counter(shape(r["src"]) for r in rows if np.prod(shape(r["src"]))<self.opt.knee)
        canvas=[img.new_zeros((1,6,*f.shape[1:])) for f in cnn(self.model,img[:,0])]
        profile=[]
        for k,n in counts.most_common(16):
            if torch.cuda.mem_get_info()[0]<4096*2**20: break
            r=next(v for v in rows if shape(v["src"])==k)
            cam,old,core,src=(r[key] for key in ("cam","old","core","src"))
            crop=img[:,cam,:,src[0]:src[2],src[1]:src[3]]
            assert tuple(crop.shape[-2:])==k
            slot=Slot(self.model,crop)
            slot.x.copy_(crop)
            slot.g.replay()
            for got,want in zip(slot.out,cnn(self.model,crop)):
                torch.testing.assert_close(got,want,rtol=1e-3,atol=1e-4)
            values=[[],[]]
            for i in range(6):
                for use in ((0,1) if i%2==0 else (1,0)):
                    ms=sync_ms(lambda:self.execute(img,canvas,cam,old,core,src,slot if use else None))
                    if i: values[use].append(ms)
            a,b=map(median,values)
            if b<a: self.slots[k]=slot
            profile.append(dict(hw=k,n=n,eager=a,graph=b,enabled=b<a))
        (self.opt.out/"graph_profile.json").write_text(json.dumps(profile,indent=2))

    @torch.no_grad()
    def extract(self,img,activated_patches,n_patch_h,n_patch_w,backbone_stride=32):
        assert backbone_stride==32 and (n_patch_h,n_patch_w)==(8,14)
        H,W=img.shape[-2:]
        meta=self.model._backbone_feat_meta
        prev=self.model.prev_img_feats
        canvas=([v.clone() for v in prev] if prev is not None else
                [img.new_zeros((1,6,*s)) for s in meta["shapes"]])
        info={i:(0,0) for i in range(6)}
        timing={i:0. for i in range(6)}
        if len(self.ids):
            sel=self.lut[self.ids]
            v=np.concatenate([sel[:,:,:2].min(0),sel[:,:,2:].max(0)],axis=1)
        else:
            v=np.zeros((6,4),dtype=int)
        audit=self.opt.single_check
        if audit:
            control=[v.clone() for v in canvas]
            reference=self.original(img,activated_patches,n_patch_h,n_patch_w,backbone_stride)[0]
        for cam in range(6):
            cells=activated_patches.get(cam,())
            if bool(cells)!=bool(v[cam,2]>v[cam,0]):
                raise ValueError(f"visibility mismatch {self.token} camera {cam}")
            if not cells: continue
            rr,cc=divmod(np.fromiter(cells,dtype=int),n_patch_w)
            ph,pw=H//n_patch_h,W//n_patch_w
            old=tuple(map(int,(rr.min()*ph//32*32,cc.min()*pw//32*32,
                 min(H,ceildiv((rr.max()+1)*ph,32)*32),min(W,ceildiv((cc.max()+1)*pw,32)*32))))
            core,src=boxes(v[cam],H,W,self.guard)
            k=shape(src)
            slot=self.slots.get(k)
            timing[cam]=sync_ms(lambda:self.execute(img,canvas,cam,old,core,src,slot))
            if audit:
                self.execute(img,control,cam,old,old,old)
                # Independent coordinate check of every refreshed cell, and all
                # cells which must remain identical to the previous frame.
                crop=img[:,cam,:,src[0]:src[2],src[1]:src[3]]
                feats=cnn(self.model,crop)
                for l,(f,s,ns) in enumerate(zip(feats,FPN,meta["strides"])):
                    out=canvas[l][0,cam]
                    y,x=torch.meshgrid(torch.arange(out.shape[-2],device=out.device),
                        torch.arange(out.shape[-1],device=out.device),indexing="ij")
                    yy=y-old[0]//ns+ceildiv(old[0]-src[0],s)
                    xx=x-old[1]//ns+ceildiv(old[1]-src[1],s)
                    py,px=src[0]+yy*s,src[1]+xx*s
                    valid=((py>=core[0])&(py<core[2])&(px>=core[1])&(px<core[3])&
                        (y<meta["shapes"][l][1])&(x<meta["shapes"][l][2]))
                    torch.testing.assert_close(out[:,valid],f[0,:,yy[valid],xx[valid]],rtol=1e-3,atol=1e-4)
                    unchanged=prev[l][0,cam] if prev is not None else torch.zeros_like(out)
                    torch.testing.assert_close(out[:,~valid],unchanged[:,~valid],rtol=0,atol=0)
            info[cam]=(k[1],k[0])
            self.events.append(dict(token=self.token,cam=cam,old=old,core=core,src=src,
                                    replay=int(slot is not None)))
        if audit:
            for got,want in zip(control,reference):
                torch.testing.assert_close(got,want,rtol=1e-3,atol=1e-4)
        return canvas,info,timing

    def finish(self):
        if self.expected:
            frames={t for t,c in self.expected}
            actual={(r["token"],r["cam"]):tuple(r["src"]) for r in self.events if r["token"] in frames}
            if actual!=self.expected:
                raise ValueError("executed boxes differ from G3; exclude this run")
        (self.opt.out/"roi_exec.json").write_text(json.dumps(self.events))
        (self.opt.out/"scene_setup.json").write_text(json.dumps(self.setup))
        super().finish()

if __name__=="__main__":
    experiment.Experiment=Single
    runpy.run_path(str(Path(__file__).with_name("worker.py")),run_name="__main__")
