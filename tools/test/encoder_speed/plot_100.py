#!/usr/bin/env python3
"""Draw three figures from 100 matched selective query counts. CPU only."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from report import read_results
from scatter_design import positive_counts


def render(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    plan, data = read_results(run)
    settings = plan['settings']
    counts = sorted(settings['queries'])
    arms = settings['variants']
    if len(arms)!=2 or arms[0]!='A' or counts!=positive_counts(settings['seed']):
        raise ValueError('A completed seeded 100-point A/optimized run is required.')
    rows = []
    for q in counts:
        pairs = [(data[i,q,arms[0],r]['core_ms'], data[i,q,arms[1],r]['core_ms'])
                 for i in range(settings['scenes']) for r in range(settings['repeats'])]
        ratios = [a/b for a,b in pairs]
        rows.append(dict(q=q,pairs=len(pairs),before_ms=median(a for a,b in pairs),
                         after_ms=median(b for a,b in pairs),paired_speedup=median(ratios),
                         paired_gain_ms=median(a-b for a,b in pairs)))
    with (run/'encoder_100_points.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    x = np.array(counts)
    labels = [f'Baseline ({arms[0]})', f'Optimized ({arms[1]})']
    ys = [np.array([r[k] for r in rows]) for k in ('before_ms','after_ms')]
    colors = ['#245e88','#ad4c24']
    fits = [np.polyfit(x,y,1) for y in ys]
    ends = np.array([x.min(),x.max()])
    ymax = max(np.max(y) for y in ys)
    ymax = max(ymax, *(np.polyval(fit,ends).max() for fit in fits))
    ylim = (0,1.08*ymax)
    domain = (0, 40000)
    fit_record = {}
    for arm, label, y, color, fit, suffix in zip(arms,labels,ys,colors,fits,['before','after']):
        fig, ax = plt.subplots(figsize=(7.8,4.8),constrained_layout=True)
        ax.scatter(x,y,s=26,color=color,label='Measured median',zorder=3)
        ax.plot(ends,np.polyval(fit,ends),color='#303840',label='Linear fit (100 points)')
        ax.set(xlabel='Active BEV query count',ylabel='Encoder core latency (ms)',xlim=domain,
               ylim=ylim,title=f"{label}  |  seed {settings['seed']}")
        ax.grid(axis='y',alpha=.2)
        ax.legend(frameon=False)
        fig.savefig(run/f'encoder_{suffix}_100.png',dpi=200)
        plt.close(fig)
        fit_record[arm] = dict(slope_ms_per_query=float(fit[0]),intercept_ms=float(fit[1]),
                               rmse_ms=float(np.sqrt(np.mean((np.polyval(fit,x)-y)**2))),points=len(x))
    (run/'encoder_100_fit.json').write_text(json.dumps(fit_record,indent=2,allow_nan=False)+'\n')
    fig,(ax,sp) = plt.subplots(2,1,sharex=True,figsize=(8.8,7),constrained_layout=True,
                               gridspec_kw={'height_ratios':[2,1]})
    ax.vlines(x,np.minimum(*ys),np.maximum(*ys),color='#bbc1c6',lw=.8)
    for y, color, label, marker in zip(ys,colors,labels,['o','x']):
        ax.scatter(x,y,s=24,color=color,label=label,marker=marker,zorder=3)
    ax.set(ylim=ylim,ylabel='Encoder core latency (ms)',title=f"Matched query sets  |  seed {settings['seed']}")
    ax.legend(frameon=False)
    sp.scatter(x,[r['paired_speedup'] for r in rows],s=19,color='#246954')
    sp.axhline(1,lw=1,ls='--',color='#555')
    sp.set(xlim=domain,xlabel='Active BEV query count',ylabel='Paired speedup (×)')
    for panel in (ax,sp):
        panel.grid(axis='y',alpha=.2)
    fig.savefig(run/'encoder_compare_100.png',dpi=200)
    plt.close(fig)
    for name in ['encoder_before_100.png','encoder_after_100.png','encoder_compare_100.png']:
        print(run/name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    render(p.parse_args().run_dir.resolve())
