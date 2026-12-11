#!/usr/bin/env python3
"""CPU-only paired summary for the 3 x 2 within-frame experiment."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import numpy as np
from orders import ARMS
from report import read_results


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render(out, after):
    plan,data=read_results(out)
    cfg=plan['settings']
    counts=sorted(cfg['queries'])
    if cfg['variants']!=list(ARMS):
        raise ValueError('Expected the six locality variants')
    with (out/'validation.csv').open() as f:
        diag={(int(r['pair']),int(r['q']),r['variant']):json.loads(r['sections_ms'])
              for r in csv.DictReader(f)}
    summary=[]
    comparisons=[]
    plot_rows=[]
    for q in counts:
        def times(arm, metric):
            return np.array([data[i,q,arm,r][metric] for i in range(cfg['scenes'])
                             for r in range(cfg['repeats'])])
        def ratio(a,b):
            return times(a,'core_ms') / times(b,'core_ms')
        for arm in ARMS:
            d=[diag[i,q,arm] for i in range(cfg['scenes'])]
            row=dict(q=q,variant=arm,gather_calls=int(arm[-1]),pairs=len(times(arm,'core_ms')))
            for k in ('core_ms','wrapper_ms','e2e_ms'):
                row[k]=median(times(arm,k))
                row[k+'_speedup_vs_row6']=median(times('row6',k)/times(arm,k))
            for k in ('history_gather','tsa_sampling','sca_deformable','ffn_module','order'):
                row['diag_'+k+'_ms']=median(v.get(k,0.) if k=='order' else v[k] for v in d)
            summary.append(row)
        # Ratio of matched observations; a value above 1 favours the second arm.
        for a,b in [('row6','row1'),('shuffle6','shuffle1'),('tile6','tile1'),
                    ('row6','tile6'),('row1','tile1'),('shuffle6','row6'),('shuffle1','row1'),
                    ('row6','tile1')]:
            v=ratio(a,b)
            comparisons.append(dict(q=q,baseline=a,candidate=b,paired_core_speedup=median(v),
                paired_core_gain_ms=median(times(a,'core_ms')-times(b,'core_ms')),
                faster_pairs=int(sum(v>1)),pairs=len(v)))
        plot_rows.append((q,median(times('row6','core_ms')),median(times(after,'core_ms')),
                          median(ratio('row6',after))))
    write_csv(out/'summary.csv',summary)
    write_csv(out/'contrasts.csv',comparisons)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    xs,before,optimized,gain=map(np.array,zip(*plot_rows))
    ylim=(0,1.08*max(max(before),max(optimized)))
    for name,ys,color,arm in [('before',before,'#32658c','row6'),('after',optimized,'#a34832',after)]:
        fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
        ax.scatter(xs,ys,s=30,color=color)
        if len(xs)>2:
            edges=np.array([xs.min(),xs.max()])
            ax.plot(edges,np.polyval(np.polyfit(xs,ys,1),edges),lw=1,color=color,label='All-point linear fit')
            ax.legend(frameon=False)
        ax.set(xlabel='Active BEV queries',ylabel='Median encoder core latency (ms)',ylim=ylim,
               title=f"{arm} | seed {cfg['seed']}")
        fig.savefig(out/f'encoder_{name}.png',dpi=180)
        plt.close(fig)
    fig,(ax,sp)=plt.subplots(2,1,sharex=True,figsize=(8,6),constrained_layout=True)
    ax.vlines(xs,np.minimum(before,optimized),np.maximum(before,optimized),color='.75')
    ax.scatter(xs,before,label='row6')
    ax.scatter(xs,optimized,marker='x',label=after)
    ax.set(ylabel='Core latency (ms)',ylim=ylim)
    ax.legend()
    sp.scatter(xs,gain,color='#265d52')
    sp.axhline(1,ls='--',lw=1,color='.4')
    sp.set(xlabel='Active BEV queries',ylabel='Paired speedup (×)')
    fig.savefig(out/'encoder_compare.png',dpi=180)
    plt.close(fig)
    for row in comparisons:
        print(f"Q={row['q']:5}  {row['baseline']:8} -> {row['candidate']:8}  "
              f"{row['paired_core_speedup']:.3f}x   {row['paired_core_gain_ms']:+.3f} ms")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--after',choices=ARMS[1:],default='tile1')
    a=p.parse_args()
    render(a.run_dir.resolve(),a.after)
