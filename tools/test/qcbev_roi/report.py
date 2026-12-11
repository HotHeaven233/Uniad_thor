import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--after-scenes-of",type=Path,nargs="+",default=[],
                   help="exclude every scene in these discovery/calibration runs")
    a=p.parse_args()
    exclude=set()
    for item in a.after_scenes_of:
        exclude.update(pd.read_csv(item/"data/frames.csv",usecols=["scene_token"]).scene_token)

    a.out.mkdir(parents=True,exist_ok=True)
    baseline=None
    result=[]
    all_pairs=[]
    for run in a.runs:
        cfg=json.loads((run/"settings.json").read_text())
        if not (run/"COMPLETE.json").is_file() or cfg["check"] or cfg["audit"]:
            raise ValueError(f"incomplete or diagnostic timings: {run}")
        d=pd.read_csv(run/"data/frames.csv").sort_values("frame_idx")
        d=d[~d.is_warmup.astype(str).str.lower().isin(["true","1","1.0"])].set_index("token")
        d=d[~d.scene_token.isin(exclude)]
        if d.empty:
            raise ValueError("no eligible frames after scene exclusion")
        if not d.index.is_unique:
            raise ValueError("duplicate tokens")
        if baseline is None:
            baseline=d
            basecase=cfg["case"]
        if not d.index.equals(baseline.index) or cfg["case"]!=basecase:
            raise ValueError("run one case and matched frames per report")
        r=pd.DataFrame(json.loads((run/"routes.json").read_text()))
        coverage=("native" if r.empty else str(r.route.value_counts().to_dict()))
        if not r.empty:
            r=r[r.token.isin(d.index)]
            print("known shapes: {:.1%}; graph replays: {}; processed pixels / enclosing pixels: {:.3f}".format(
                r.known.mean(),sum(sum(g) for g in r.graph),r.work_pixels.sum()/r.union_pixels.sum()))
        qdiff=(d.n_bev_queries-baseline.n_bev_queries).abs()
        print(run.name,"routes",coverage,"frames with different actual Q",int((qdiff>0).sum()))
        def scheduled(tab):
            return tab.scheduled.astype(str).str.lower().isin(["true","1","1.0"])
        graph_by_token={} if r.empty else r.assign(replays=r.graph.map(sum)).groupby("token").replays.sum().to_dict()
        for label,g in [("all",d),("both_scheduled",d[scheduled(d)&scheduled(baseline)]),
                        ("unscheduled",d[~scheduled(d)])]:
            if g.empty:
                continue
            row=dict(run=str(run),scope=label,n=len(g),hits=int((g.forward_wall_ms<=int(basecase[1:])).sum()),
                     q_mean=g.n_bev_queries.mean(),graph_calls=sum(graph_by_token.get(t,0) for t in g.index))
            for metric in ("T_resnet","T_bev_encoder","forward_wall_ms"):
                gain=baseline.loc[g.index,metric]-g[metric]
                row[metric+"_p50"]=g[metric].median()
                row[metric+"_p95"]=g[metric].quantile(.95)
                row[metric+"_gain_ms"]=gain.median()
                row[metric+"_faster"]=int((gain>0).sum())
            result.append(row)
        pair=pd.DataFrame({"run":run.name,"token":d.index,
                           "wall_gain_ms":(baseline.forward_wall_ms-d.forward_wall_ms).values,
                           "backbone_gain_ms":(baseline.T_resnet-d.T_resnet).values,
                           "actual_q_diff":qdiff.values})
        all_pairs.append(pair)
    table=pd.DataFrame(result)
    print(table.round(2).to_string(index=False))
    table.to_csv(a.out/"comparison.csv",index=False)
    pd.concat(all_pairs).to_csv(a.out/"paired.csv",index=False)
if __name__=="__main__":
    main()
