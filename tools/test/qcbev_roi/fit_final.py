"""Fit only the frozen execution design. Use disjoint scenes for calibration/validation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls


def yes(s):
    return s.astype(str).str.lower().isin(("1","true","1.0"))


def affine(x,y):
    x=np.asarray(x,float)
    if not len(x) or np.ptp(x)==0:
        raise ValueError("insufficient workload variation for slope; include another budget/scene")
    a,b=nnls(np.column_stack([np.ones(len(x)),x]),np.asarray(y,float))[0]
    return float(a),float(b)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=3260233994)
    args=p.parse_args()
    frames=[]
    design=signature=None
    for run in args.runs:
        if not (run/"COMPLETE.json").is_file():
            raise ValueError(f"incomplete {run}")
        cfg=json.loads((run/"settings.json").read_text())
        if cfg["check"] or cfg["audit"] or cfg["lock"] or not cfg["table"]:
            raise ValueError("use live timing without correctness hooks and with a frozen --table")
        keys=("mode","encoder","halo","batch","no_graph","graphs","ieee")
        d={k:cfg[k] for k in keys}
        digest=hashlib.sha256((run/"shape_times.csv").read_bytes()).hexdigest()
        if design is not None and (design!=d or signature!=digest):
            raise ValueError("design or table differs across runs")
        design,signature=d,digest
        df=pd.read_csv(run/"data/frames.csv").sort_values("frame_idx")
        records=json.loads((run/"routes.json").read_text())
        from collections import Counter
        lut=Counter()
        for r in records:
            lut[r["token"]]+=r["predicted_ms"]
        df["roi_lut_ms"]=df.token.map(lambda token: lut[token])
        df["prev_occ"]=df.groupby("scene_token",sort=False).plan_occ_num.shift().fillna(0)
        frames.append(df[~yes(df.is_warmup)].assign(run=str(run)))
    df=pd.concat(frames,ignore_index=True)
    scenes=sorted(df.scene_token.unique())
    if len(scenes)<2:
        raise ValueError("need at least two scenes; increase --frames")
    held=set(np.random.default_rng(args.seed).choice(scenes,max(1,len(scenes)//3),replace=False))
    df["heldout"]=df.scene_token.isin(held)
    train=df.loc[~df.heldout]
    scheduled=train.loc[yes(train.scheduled)].copy()
    full=train.loc[~yes(train.scheduled) & train.n_bev_queries.eq(40000)].copy()
    for col in ("scene_bootstrap_full","scheduler_runtime_initialized","greedy_init_executed"):
        if col in full:
            full=full.loc[full[col].fillna(0).eq(0)]
    if full.empty:
        raise ValueError("no steady full-update frames to profile")
    bb=affine(scheduled.roi_lut_ms,scheduled.T_resnet)
    mid=scheduled.loc[scheduled.n_bev_queries.between(1,39999)]
    sa,sb=affine(mid.n_queries_updated,mid.T_bev_encoder)
    ea,eb=affine(mid.n_bev_queries,mid.T_bev_encoder)
    endpoint=scheduled.loc[scheduled.n_queries_updated.eq(40000),"T_bev_encoder"]
    # An unobserved endpoint uses the measured full-frame encoder timing as a labelled proxy.
    full_q=float(endpoint.median()) if len(endpoint) else float(full.T_bev_encoder.median())
    zero=scheduled.loc[scheduled.n_bev_queries.eq(0),"T_bev_encoder"]
    planpos=train.loc[train.plan_occ_num.gt(0)]
    pa,pb=affine(planpos.plan_occ_num,planpos.T_plan)
    idle=train.loc[train.plan_occ_num.eq(0),"T_plan"]
    if idle.empty:
        raise ValueError("missing idle planning samples")
    fixed=full.forward_wall_ms-full.bev_ms-full.T_plan
    profile=dict(configured_margin_ms=40,full_path={"T_down_fixed":{"mean_ms":float(fixed.mean())}},
        scheduled_T_sched={"max_ms":float(scheduled.T_sched.max()),"n":len(scheduled)},
        plan=dict(idle_ms=float(idle.mean()),positive_intercept_ms=pa,theta_ms_per_occ=pb))
    model=dict(design=design,table_sha256=signature,bb_intercept=bb[0],bb_scale=bb[1],
        selected_intercept=sa,selected_slope=sb,actual_q_intercept=ea,actual_q_slope=eb,
        full_q_ms=full_q,full_q_source="selected_full" if len(endpoint) else "full_refresh_proxy",
        actual_zero_q_ms=float(zero.median()) if len(zero) else None,
        T_full_ms=float(full.forward_wall_ms.mean()),T_bev_full_ms=float(full.bev_ms.mean()),
        heldout_scenes=sorted(held),calibration_scenes=sorted(set(scenes)-held),
        runs=list(map(str,args.runs)))
    val=df.loc[df.heldout & yes(df.scheduled)].copy()
    if val.empty:
        raise ValueError("no selective frames in validation scene(s)")
    val["pred_bb"]=bb[0]+bb[1]*val.roi_lut_ms
    val["pred_encoder"]=np.where(val.n_queries_updated.eq(40000),full_q,sa+sb*val.n_queries_updated)
    val["pred_plan"]=np.where(val.prev_occ>0,pa+pb*val.prev_occ,float(idle.mean()))
    val["pred_wall"]=val.pred_bb+val.pred_encoder+val.pred_plan+float(fixed.mean())+float(scheduled.T_sched.max())
    args.out.mkdir(parents=True,exist_ok=False)
    stage_cols=[c for c in ("T_resnet","T_bev_encoder","T_sched","T_track","T_map","T_motion","T_occ","T_plan","T_misc","forward_wall_ms") if c in df]
    pd.concat({k:g[stage_cols].agg(["mean","median","max"])
               for k,g in (("scheduled",scheduled),("steady_full",full))}).to_csv(args.out/"stage_times.csv")
    for name,obj in [("router.json",model),("thor_paper_cost100.json",profile)]:
        (args.out/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
    val.to_csv(args.out/"heldout.csv",index=False)
    for obs,pred in [("T_resnet","pred_bb"),("T_bev_encoder","pred_encoder"),
                     ("T_plan","pred_plan"),("forward_wall_ms","pred_wall")]:
        error=val[obs]-val[pred]
        print(f"{obs}: n={len(error)} MAE={error.abs().mean():.2f} ms P95(actual-est)={error.quantile(.95):.2f} ms")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,x,y,a,b,label in [(axes[0],"roi_lut_ms","T_resnet",*bb,"Measured route-table cost (ms)"),
                             (axes[1],"n_bev_queries","T_bev_encoder",ea,eb,"Actual updated queries")]:
        s=val if x=="roi_lut_ms" else val[val.n_bev_queries.between(1,39999)]
        ax.scatter(s[x],s[y],s=14,alpha=.55,label="Held-out frames")
        if len(s):
            xx=np.array([s[x].min(),s[x].max()])
            ax.plot(xx,a+b*xx,label="Calibration fit")
        ax.set(xlabel=label,ylabel=y+" (ms)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.out/"latency_fits.png",dpi=170)
if __name__=="__main__":
    main()
