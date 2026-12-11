import json
import os
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from backbone import Engine


def jsonfile(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


class Experiment:
    def __init__(self,opt):
        self.opt=opt
        self.engine=None
        self.token=None
        self.rows=[]
        self.inputs={}
        self.saved={}
        self.paths=[]
        self.audit=[]
        self.encoder_counts={}
        self.final=json.loads(opt.final.read_text()) if opt.final else None
        self.lock=None
        if opt.lock:
            with np.load(opt.lock/"schedule.npz",allow_pickle=False) as f:
                self.lock={k:f[k] for k in f.files}
        self.locked=set()
        self.lock_geometry={}
        if opt.lock:
            self.lock_geometry={r["token"]:r["patches"] for r in
                                json.loads((opt.lock/"geometry.json").read_text())}
        self.train=[]
        for folder in opt.catalog:
            self.train.extend(json.loads((folder/"geometry.json").read_text()))
        self.camera_plan_cache=None

    @torch.no_grad()
    def prepare(self,model,meta,img):
        while isinstance(meta,(list,tuple)):
            meta=meta[0]
        self.token=str(meta["sample_idx"])
        if self.engine is not None:
            return
        while isinstance(img,(list,tuple)):
            img=img[0]
        if self.opt.ieee:
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
        self.model=model
        self.engine=Engine(model,img,self.opt,self.train)
        self.camera_plan_cache=lru_cache(maxsize=8192)(self.engine.choose)
        if self.opt.encoder:
            from encoder import install
            self.encoder_counts=install(model,self.opt.check)
        native=model.extract_img_feat_selective
        def extract(img,activated_patches,n_patch_h,n_patch_w,backbone_stride=32):
            if self.opt.mode=="trace" or self.lock is not None:
                patches=[sorted(map(int,activated_patches.get(c,()))) for c in range(img.shape[1])]
                if self.lock is not None and patches!=self.lock_geometry.get(self.token):
                    raise RuntimeError(f"Active camera patches differ from trace: {self.token}")
            if self.opt.mode=="trace":
                self.rows.append(dict(token=self.token,H=int(img.shape[-2]),W=int(img.shape[-1]),
                                      rows=n_patch_h,cols=n_patch_w,patches=patches))
            if self.opt.mode in ("baseline","trace"):
                return native(img,activated_patches,n_patch_h,n_patch_w,backbone_stride)
            result=self.engine.forward(img,activated_patches,n_patch_h,n_patch_w,backbone_stride)
            if self.opt.audit:
                ref=native(img,activated_patches,n_patch_h,n_patch_w,backbone_stride)[0]
                only_union=all(r["route"]=="union" for r in self.engine.last)
                for level,(x,y) in enumerate(zip(result[0],ref)):
                    diff=(x-y).abs()
                    self.audit.append(dict(token=self.token,level=level,max_abs=float(diff.max()),
                        mean_abs=float(diff.mean()),pass_tol=bool(torch.allclose(x,y,atol=1e-4,rtol=1e-3))))
                    if only_union:
                        torch.testing.assert_close(x,y,rtol=1e-3,atol=1e-4)
            from projects.mmdet3d_plugin.utils.latency_profiler import get_timer
            items=self.engine.last
            get_timer().add_meta(roi_lut_ms=sum(r["predicted_ms"] for r in items),
                 roi_pixels=sum(r["work_pixels"] for r in items),
                 roi_graph_calls=sum(sum(r["graph"]) for r in items),
                 roi_active_cams=len(items))
            self.paths.extend(dict(token=self.token,**r) for r in items)
            return result
        model.extract_img_feat_selective=extract
        jsonfile(self.opt.out/"READY.json",dict(pid=os.getpid(),graphs=len(self.engine.slots),
                  encoder=self.opt.encoder,mode=self.opt.mode))
        end=time.monotonic()+self.opt.wait_seconds
        while not (self.opt.out/"START").exists():
            if time.monotonic()>end:
                raise TimeoutError("waiting for online_test.py")
            time.sleep(.15)

    def cost_of(self,selected,kw):
        from projects.mmdet3d_plugin.uniad.detectors.uniad_track import _activated_patches_from_S
        active=_activated_patches_from_S(selected,kw["patch_dep_table"])
        cfg=self.model
        camera=sum(self.camera_plan_cache(tuple(sorted(ids)),cfg.n_patch_h,cfg.n_patch_w)[1][0]
                   for ids in active.values() if ids)
        q=len(selected)
        m=self.final
        # Out-of-bounds union is causal only after warp. The fitted selected-Q
        # predictor includes its calibration distribution.
        enc=max(0.,m["selected_intercept"]+m["selected_slope"]*q)
        if q==40000 and m["full_q_ms"] is not None:
            enc=m["full_q_ms"]
        return max(0.,m["bb_intercept"]+m["bb_scale"]*camera)+enc

    def solve(self,native,args,kw):
        # Called only at the experimental runner's ordinary solver return.
        # Scene-initialization calls are excluded at the caller.
        if self.opt.lock:
            if self.token+"_S" not in self.lock:
                raise RuntimeError(f"Replay path changed at {self.token}")
            s,r=self.lock[self.token+"_S"],self.lock[self.token+"_R"]
            self.locked.add(self.token)
            # Preserve native solver cost during fixed-work execution tests.
            _,_,rem=native(*args,**kw)
            return s,r,rem
        result=native(*args,**kw)
        if self.opt.mode=="trace":
            self.saved[self.token+"_S"]=np.asarray(result[0],dtype=np.int32)
            self.saved[self.token+"_R"]=np.asarray(result[1],dtype=np.int32)
        if self.final is None:
            return result
        # Use QC-BEV's original tile ranking/constraints to propose candidates.
        # Reprice the final union of active patches with the actual ROI router.
        budget=float(kw["budget"])
        best=None
        low,high=0.,max(1.,budget*2)
        trial=budget
        seen={}
        for i in range(4):
            s,r,_=result if i==0 else native(*args,**dict(kw,budget=trial))
            ids=np.asarray(s,dtype=np.int32).tobytes()
            if ids not in seen:
                seen[ids]=self.cost_of(s,kw)
            spent=seen[ids]
            if spent<=budget:
                if best is None or len(s)>len(best[0]):
                    best=(s,r,budget-spent)
                low=trial
            else:
                high=trial
            trial=(low+high)*.5
        if best is None:
            all_ids=np.unique(np.concatenate([np.asarray(t,dtype=np.int64)
                                             for t in kw["tier_indices"].values()]))
            return [],all_ids,budget-self.cost_of([],kw)
        return best

    def finish(self):
        if self.lock is not None:
            expected={k[:-2] for k in self.lock if k.endswith("_S")}
            if self.locked!=expected:
                raise RuntimeError("Scheduled tokens differ from trace; cannot label this a paired run")
        jsonfile(self.opt.out/"geometry.json",self.rows)
        if self.opt.mode=="trace":
            np.savez_compressed(self.opt.out/"schedule.npz",**self.saved)
        jsonfile(self.opt.out/"routes.json",self.paths)
        jsonfile(self.opt.out/"feature_checks.json",self.audit)
        if self.opt.encoder and not self.encoder_counts.get("calls"):
            raise RuntimeError("BCD2 selected but no eligible SCA call observed")
        jsonfile(self.opt.out/"COMPLETE.json",dict(encoder=self.encoder_counts,mode=self.opt.mode))
