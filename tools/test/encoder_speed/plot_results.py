#!/usr/bin/env python3
"""Draw latency and paired speedup from saved measurements, without CUDA imports."""
import argparse
import csv
from pathlib import Path
from statistics import median

from report import read_results, METRICS


def render(out):
    plan,data=read_results(out)
    settings=plan['settings']
    counts=sorted(settings['queries'])
    rows=[]
    for a in settings['variants']:
        for q in counts:
            pairs=[(data[i,q,'A',r],data[i,q,a,r]) for i in range(settings['scenes'])
                   for r in range(settings['repeats'])]
            row=dict(variant=a,q=q,pairs=len(pairs))
            for m in METRICS:
                row[m]=median(y[m] for x,y in pairs)
                row[m+'_paired_speedup']=median(x[m]/y[m] for x,y in pairs)
                row[m+'_paired_gain']=median(x[m]-y[m] for x,y in pairs)
            rows.append(row)
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,constrained_layout=True)
    for m,top,bottom,title in [('core_ms',axes[0,0],axes[1,0],'Encoder core'),
                               ('wrapper_ms',axes[0,1],axes[1,1],'Encoder wrapper (includes warp)')]:
        for a in settings['variants']:
            subset=[r for r in rows if r['variant']==a]
            # The dense reference has its own forward and is shown as a separate point.
            line,=top.plot([],[],marker='o',label=a)
            sel=[r for r in subset if r['q']<40000]
            line.set_data([r['q'] for r in sel],[r[m] for r in sel])
            bottom.plot([r['q'] for r in sel],[r[m+'_paired_speedup'] for r in sel],
                        color=line.get_color(),marker='o')
            for r in subset:
                if r['q']==40000:
                    top.scatter(40000,r[m],color=line.get_color(),marker='x')
                    bottom.scatter(40000,r[m+'_paired_speedup'],color=line.get_color(),marker='x')
        top.relim()
        top.autoscale_view()
        if 40000 in counts:
            top.update_datalim([(40000,r[m]) for r in rows if r['q']==40000])
            top.autoscale_view()
        top.set(title=title,ylabel='Median latency (ms)')
        bottom.axhline(1,lw=1,color='.5',ls='--')
        bottom.set(ylabel='Paired speedup (A / variant)',xlabel='Active BEV queries')
        top.legend(ncol=3,fontsize=8)
    for ax in axes.flat:
        ax.set_xscale('log')
        ax.grid(alpha=.2)
    fig.savefig(out/'encoder_speedup.png',dpi=200)
    plt.close(fig)
    for row in rows:
        if row['variant']!='A':
            print(f"{row['variant']} Q={row['q']:5d}   core {row['core_ms_paired_speedup']:.3f}x"
                  f"   wrapper {row['wrapper_ms_paired_speedup']:.3f}x   E2E {row['e2e_ms_paired_speedup']:.3f}x")
    print(out/'summary.csv')
    print(out/'encoder_speedup.png')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    render(p.parse_args().run_dir.resolve())
