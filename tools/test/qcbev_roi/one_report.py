import json,sys
from pathlib import Path
import pandas as pd

d=Path(sys.argv[1])
arms=sys.argv[2:]
assert arms[0]=="A" and len(arms)>=2
rows=[]
detail=[]
def yes(s): return s.astype(str).str.lower().isin(["true","1","1.0"])
for a in arms:
    f=d/a
    assert (f/"COMPLETE.json").is_file()
    cfg=json.loads((f/"settings.json").read_text())
    assert not cfg["single_check"] and cfg["encoder"] and cfg["single_arm"]==a
    t=pd.read_csv(f/"data/frames.csv").sort_values("frame_idx").set_index("token")
    assert t.index.is_unique and len(t)==cfg["frames"]
    if a=="A": base=t.copy()
    assert t.index.equals(base.index) and yes(t.is_warmup).equals(yes(base.is_warmup))
    assert yes(t.scheduled).equals(yes(base.scheduled))
    sched=yes(t.scheduled)
    assert t.loc[sched,"n_bev_queries"].equals(base.loc[sched,"n_bev_queries"])
    knee=json.loads(Path(cfg["cost"]).read_text())["scheduler_kwargs"]["resnet_flat_area"]
    events=json.loads((f/"roi_exec.json").read_text())
    for scope,mask in [("scheduled",~yes(t.is_warmup)&sched),("all",~yes(t.is_warmup))]:
        g=t[mask]
        e=[r for r in events if r["token"] in g.index]
        row=dict(arm=a,scope=scope,n=len(g),hits=int((g.forward_wall_ms<=900).sum()),
                 graph_replays=sum(r["replay"] for r in e),bcd2_calls=json.loads((f/"COMPLETE.json").read_text())["encoder"]["calls"])
        if scope=="scheduled":
            areas=g[[f"cam{c}_crop_area" for c in range(6)]]
            row["small_calls"]=int(((areas>0)&(areas<knee)).sum().sum())
            old=base.loc[g.index,"total_crop_area"].sum()
            area=g.total_crop_area.sum()
            row["crop_px"]=area
            row["save_pct"]=100*(1-area/old) if old else 0
            if a!="A":
                assert area==sum((r["src"][2]-r["src"][0])*(r["src"][3]-r["src"][1]) for r in e)
        for m in ("T_resnet","T_bev_encoder","forward_wall_ms"):
            gain=base.loc[g.index,m]-g[m]
            row[m+"_p50"]=g[m].median()
            row[m+"_p95"]=g[m].quantile(.95)
            row[m+"_gain"]=gain.median()
            row[m+"_faster"]=int((gain>0).sum())
        rows.append(row)
    detail.append(t.assign(arm=a).reset_index())
out=pd.DataFrame(rows)
out.to_csv(d/"comparison.csv",index=False)
pd.concat(detail).to_csv(d/"frames_all.csv",index=False)
print(out.round(3).to_string(index=False))
