"""Plot the chosen catalog after design freeze. Each dot is one measured N,H,W."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import nnls


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--fit",type=Path,required=True)
    p.add_argument("--table",type=Path,required=True)
    a=p.parse_args()
    path=a.table/"shape_times.csv"
    model=json.loads((a.fit/"router.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest()!=model["table_sha256"]:
        raise ValueError("Use the same catalog as the frozen fit")
    s=pd.read_csv(path).groupby(["batch","graph","h","w"],as_index=False).ms.median()
    if model["design"]["no_graph"]:
        s=s[s.graph.eq(0)]
    s["pixels"]=s.batch*s.h*s.w
    ns=sorted(s.batch.unique())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(len(ns),1,figsize=(7,3.2*len(ns)),squeeze=False)
    fits=[]
    for ax,n in zip(axs[:,0],ns):
        for graph,g in s[s.batch.eq(n)].groupby("graph"):
            x=g.pixels.to_numpy(dtype=float)
            y=g.ms.to_numpy()
            label="Graph replay" if graph else "Eager"
            color="C1" if graph else "C0"
            ax.scatter(x,y,s=18,color=color,alpha=.65,label=label)
            areas=np.unique(x)
            if len(areas)<5:
                continue
            best=None
            for knee in areas[:-2]:
                X=np.column_stack([np.ones_like(x),np.maximum(0,(x-knee)/1e6)])
                (base,slope),err=nnls(X,y)
                if best is None or err<best[0]:
                    best=(err,knee,base,slope)
            _,knee,base,slope=best
            line=np.unique([x.min(),knee,x.max()])
            ax.plot(line,base+slope*np.maximum(0,(line-knee)/1e6),color=color)
            pred=base+slope*np.maximum(0,(x-knee)/1e6)
            fits.append(dict(batch=n,graph=graph,shapes=len(g),min_pixels=x.min(),max_pixels=x.max(),
                             fitted_knee=knee,base_ms=base,slope_ms_per_pixel=slope/1e6,
                             descriptive_mae_ms=np.mean(np.abs(y-pred))))
        ax.set(title=f"ROI batch = {n}",xlabel="Padded input pixels (N x H x W)",
               ylabel="Pack + backbone/FPN + writeback (ms)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(a.fit/"backbone_area_by_batch.png",dpi=160)
    pd.DataFrame(fits,columns=["batch","graph","shapes","min_pixels","max_pixels","fitted_knee",
        "base_ms","slope_ms_per_pixel","descriptive_mae_ms"]).to_csv(a.fit/"shape_area_fits.csv",index=False)
if __name__=="__main__":
    main()
