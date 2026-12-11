"""CPU-only descriptive plots for complete Encoder forward measurements."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from design import GRID, load_run

def pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def fit_and_plot(run, seed):
    rows = load_run(run, seed)
    groups = defaultdict(list)
    for row in rows:
        groups[int(row['actual_queries'])].append(row)
    points = []
    for q, group in sorted(groups.items()):
        point = dict(queries=q, n=len(group))
        for key in ('encoder_core_ms','encoder_wrapper_ms','warp_ms','e2e_wall_ms'):
            point[key] = float(np.median([float(r[key]) for r in group]))
        points.append(point)
    x = np.array([p['queries'] for p in points],dtype=float)
    y = np.array([p['encoder_core_ms'] for p in points])
    partial = (x > 0) & (x < GRID)
    xp, yp = x[partial], y[partial]
    beta, fixed = np.polyfit(xp,yp,1)
    err = yp-(fixed+beta*xp)
    sst = float(np.sum((yp-yp.mean())**2))
    model = dict(seed=seed, target='encoder_core_ms',points=int(partial.sum()),
                 intercept_ms=float(fixed),slope_ms_per_query=float(beta),
                 r2_all_partial=float(1-np.sum(err**2)/sst) if sst else None,
                 rmse_all_partial_ms=float(np.sqrt(np.mean(err**2))),
                 q_full_ms=float(y[x == GRID][0]))
    with (run/'points.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(points[0]));w.writeheader();w.writerows(points)
    (run/'fit.json').write_text(json.dumps(model,indent=2,allow_nan=False)+'\n')
    plt=pyplot()
    fig,ax=plt.subplots(figsize=(8.5,5),constrained_layout=True)
    ax.scatter(xp,yp,s=20,color='#187879',label='Measured median per query count')
    ends=np.array([xp.min(),xp.max()])
    ax.plot(ends,fixed+beta*ends,color='#202f3a',lw=1.8,label='Linear fit to all partial counts')
    ax.scatter(x[x == GRID],y[x == GRID],marker='D',s=52,color='#bc5d23',
               label='Full path (40,000 queries, measured separately)',zorder=3)
    ax.set(xlabel='Active BEV queries',ylabel='Encoder forward latency (ms)',
           title=f'Encoder latency vs. active query count   |   seed {seed}')
    ax.legend(fontsize=9)
    ax.grid(axis='y',alpha=.2)
    fig.savefig(run/'encoder_latency.png',dpi=180);plt.close(fig)
    print(f"Figure: {run/'encoder_latency.png'}",flush=True)
    return model, xp, yp


def plot_batch(batch_dir, results):
    plt=pyplot()
    fig,ax=plt.subplots(figsize=(9,5.5),constrained_layout=True)
    for i,(m,x,y) in enumerate(results):
        color=plt.get_cmap('tab10')(i)
        ax.scatter(x,y,color=color,alpha=.25,s=8)
        ends=np.array([x.min(), x.max()])
        ax.plot(ends,m['intercept_ms']+m['slope_ms_per_query']*ends,color=color,
                lw=1.2,label=str(m['seed']))
    ax.set(title='Encoder forward latency across ten random seeds',
           xlabel='Active BEV queries (partial path)',ylabel='Median encoder latency (ms)')
    ax.legend(title='Seed',fontsize=8,loc='upper left',bbox_to_anchor=(1.01,1))
    ax.grid(axis='y',alpha=.2)
    fig.savefig(batch_dir/'ten_seeds.png',dpi=180);plt.close(fig)
    with (batch_dir/'seed_fits.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0][0]));w.writeheader()
        w.writerows(m for m,_,_ in results)
    print(f"Batch figure: {batch_dir/'ten_seeds.png'}",flush=True)
