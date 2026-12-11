#!/usr/bin/env python3
"""Draw standalone area–latency figures and the paired comparison from a completed run."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from common import ROOT, write_json
from measurements import load_measurements


def render(run):
    plan,rows=load_measurements(run)
    sys.path.insert(0,str(ROOT/'tools/test/backbone_area'))
    from report import fit_floor_linear
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    x=np.asarray([r['pixels']/1e6 for r in rows])
    aspects=np.asarray([r['width_over_height'] for r in rows])
    arms=[('eager_ms','Eager','#166897','o'),
          ('graph_copy_replay_ms','CUDA Graph','#bb5527','D')]
    fits = {key: fit_floor_linear(x, np.array([r[key] for r in rows]))
            for key, *_ in arms}
    filenames = ['backbone_eager_area.png', 'backbone_cudagraph_area.png']
    scale = Normalize(plan['min_aspect'], plan['max_aspect'])
    xlim = (0, x.max() * 1.03)
    highest = max(max(r[key] for r in rows) for key, *_ in arms)
    ylim = (0, highest * 1.08)
    for (key, label, _, _), filename in zip(arms, filenames):
        model = fits[key]
        knee = model['knee_px'] / 1e6
        xx = np.array([x.min(), knee, x.max()])
        yy = model['floor_ms'] + model['slope_ms_per_mpix'] * np.maximum(0, xx - knee)
        fig, ax = plt.subplots(figsize=(8.2, 5.1), constrained_layout=True)
        dots = ax.scatter(x, [r[key] for r in rows], c=aspects, cmap='viridis',
                          norm=scale, s=32, edgecolors='white', linewidths=.35, zorder=3)
        ax.plot(xx, yy, lw=2, color='#9d382b', label='Floor_linear')
        ax.set(xlim=xlim, ylim=ylim, xlabel='Single-camera input area (MPix)',
               ylabel='ResNet + FPN latency (ms)',
               title=f"{label}  |  {len(rows)} shapes  |  shape seed {plan['shape_seed']}")
        ax.grid(axis='y', alpha=.2)
        ax.legend(frameon=False, loc='upper left')
        fig.colorbar(dots, ax=ax, label='Input width / height (W/H)')
        fig.savefig(run / filename, dpi=200)
        plt.close(fig)

    cutoff=fits['eager_ms']['knee_px']
    for row in rows:
        row['small']=int(row['pixels']<=cutoff)
    with (run/'shapes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig,(ax,ratio)=plt.subplots(2,1,figsize=(9,7),sharex=True,
        gridspec_kw={'height_ratios':[2,1]},constrained_layout=True)
    for panel in (ax,ratio):
        panel.axvspan(x.min(),cutoff/1e6,color='#eaf1f6',zorder=0)
        panel.grid(axis='y',alpha=.2)
    eager=[r['eager_ms'] for r in rows]
    graph=[r['graph_copy_replay_ms'] for r in rows]
    ax.vlines(x,np.minimum(eager,graph),np.maximum(eager,graph),color='#aaa',lw=.9)
    for key,label,color,marker in arms:
        ax.scatter(x,[r[key] for r in rows],s=21,color=color,marker=marker,label=label,zorder=3)
    ax.legend(frameon=False)
    ax.set(title=f"Paired ResNet + FPN   |   scene seed {plan['seed']}   |   shape seed {plan['shape_seed']}",
           ylabel='Single-camera latency (ms)')
    ratio.vlines(x,[r['speedup_p10'] for r in rows],[r['speedup_p90'] for r in rows],color='#90adb5',lw=1)
    ratio.scatter(x,[r['paired_speedup'] for r in rows],color='#205568',s=20,label='Paired median (P10–P90)')
    ratio.axhline(1,color='#555',ls='--',lw=1)
    ratio.legend(frameon=False)
    ratio.set(xlabel='Input area (MPix)',ylabel='Eager / Graph (×)')
    fig.savefig(run/'backbone_graph_compare.png',dpi=200)
    plt.close(fig)
    low=[r for r in rows if r['small']]
    med=lambda key:float(np.median([r[key] for r in low]))
    summary=dict(seed=plan['seed'],shape_seed=plan['shape_seed'],shapes=len(rows),
                 min_aspect=plan['min_aspect'],max_aspect=plan['max_aspect'],small_max_px=cutoff,small_shapes=len(low),
                 small_shapes_with_gain=sum(r['paired_gain_ms']>0 for r in low),
                 small_median_of_shape_speedups=med('paired_speedup'),small_median_gain_ms=med('paired_gain_ms'),
                 small_eager_enqueue_ms=med('eager_host_ms'),small_graph_enqueue_ms=med('graph_host_ms'),
                 small_paired_frame_gain_ms=med('paired_frame_gain_ms'),
                 fitted_floor_decrease_ms=fits['eager_ms']['floor_ms']-fits['graph_copy_replay_ms']['floor_ms'],
                 floor_linear_fits=fits)
    write_json(run/'summary.json',summary)
    print(f"Small shapes faster: {summary['small_shapes_with_gain']}/{len(low)}; "
          f"median paired speedup: {summary['small_median_of_shape_speedups']:.3f}x; "
          f"paired frame gain: {summary['small_paired_frame_gain_ms']:.3f} ms")
    for filename in filenames + ['backbone_graph_compare.png']:
        print(run / filename)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    render(p.parse_args().run_dir.resolve())
