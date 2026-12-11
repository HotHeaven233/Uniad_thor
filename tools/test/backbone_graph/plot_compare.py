#!/usr/bin/env python3
"""Plot only complete, real, paired Eager and pre-captured measurements."""
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from common import ROOT, read_json, read_status, write_json


def pairs(path,expected,metrics,with_camera):
    found=defaultdict(dict)
    with path.open() as f:
        for r in csv.DictReader(f):
            key=(r['scene'],int(r['frame']),int(r['repeat']),int(r['h']),int(r['w']))
            if with_camera:
                key+= (int(r['camera']),)
            mode=r['mode']
            if key not in expected or mode not in ('eager','graph') or mode in found[key]:
                raise ValueError(f'Unexpected or duplicate measurement: {key}, {mode}')
            values=[float(r[k]) for k in metrics]
            if not all(math.isfinite(v) and v>0 for v in values):
                raise ValueError(f'Invalid measurement: {key}, {values}')
            found[key][mode]=values
    if set(found)!=expected or any(set(v)!={'eager','graph'} for v in found.values()):
        raise ValueError(f'Missing paired measurements in {path}')
    grouped=defaultdict(list)
    for k,v in sorted(found.items()):
        grouped[k[3:5]].append([v['eager'],v['graph']])
    return {k:np.asarray(v) for k,v in grouped.items()}


def render(run):
    if read_status(run).get('phase')!='done':
        raise ValueError('A completed online run is required for plotting')
    plan=read_json(run/'plan.json')
    shapes=[tuple(hw) for hw in plan['shapes']]
    frames={(c['scene'],idx,r,h,w) for c in plan['cases'] for idx in c['measure']
            for r in range(plan['repeats']) for h,w in shapes}
    cameras={frame+(camera,) for frame in frames for camera in range(6)}
    gpu=pairs(run/'camera.csv',cameras,['cnn_span_ms','cpu_enqueue_ms'],True)
    wall=pairs(run/'frames.csv',frames,['e2e_wall_ms'],False)
    with (run/'capture.csv').open() as f:
        costs={(int(r['h']),int(r['w'])):r for r in csv.DictReader(f)}
    if set(costs)!=set(shapes):
        raise ValueError('Capture report does not match shape plan')
    rows=[]
    for h,w in sorted(shapes,key=lambda hw:math.prod(hw)):
        c=gpu[h,w]
        e,g=c[:,0,0],c[:,1,0]
        ew,gw=wall[h,w][:,0,0],wall[h,w][:,1,0]
        delta=float(np.median(ew-gw))
        setup=float(costs[h,w]['setup_verified_ms'])
        rows.append(dict(h=h,w=w,pixels=h*w,small=int(h*w<=plan['small_max_px']),calls=len(e),
                         eager_ms=float(np.median(e)),graph_copy_replay_ms=float(np.median(g)),
                         paired_gain_ms=float(np.median(e-g)),paired_speedup=float(np.median(e/g)),
                         speedup_p10=float(np.percentile(e/g,10)),speedup_p90=float(np.percentile(e/g,90)),
                         eager_host_ms=float(np.median(c[:,0,1])),graph_host_ms=float(np.median(c[:,1,1])),
                         eager_frame_ms=float(np.median(ew)),graph_frame_ms=float(np.median(gw)),
                         paired_frame_gain_ms=delta,setup_verified_ms=setup,
                         estimated_break_even_frames=math.ceil(setup/delta) if delta>0 else None))
    with (run/'shapes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    sys.path.insert(0,str(ROOT/'tools/test/backbone_area'))
    from report import fit_floor_linear
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=np.asarray([r['pixels']/1e6 for r in rows])
    cutoff=plan['small_max_px']/1e6
    fig,(ax,ratio)=plt.subplots(2,1,figsize=(9,7.4),sharex=True,gridspec_kw={'height_ratios':[2,1]},
                               constrained_layout=True)
    for a in (ax,ratio):
        a.axvspan(0,cutoff,color='#e6f3ee',zorder=0)
        a.grid(axis='y',alpha=.2)
    if plan['historical']:
        ax.scatter([r['pixels']/1e6 for r in plan['historical']],[r['ms'] for r in plan['historical']],
                   s=10,color='#999999',alpha=.48,label='Earlier eager run (context only)')
    fits={}
    for key,label,color,marker in [('eager_ms','Paired eager','#146196','o'),
                                  ('graph_copy_replay_ms','Graph: input copy + replay','#b65020','D')]:
        y=np.array([r[key] for r in rows])
        model=fit_floor_linear(x,y)
        fits[key]=model
        xx=np.array([x.min(),model['knee_px']/1e6,x.max()])
        ax.plot(xx,model['floor_ms']+model['slope_ms_per_mpix']*np.maximum(0,xx-xx[1]),color=color,lw=1.6)
        ax.scatter(x,y,label=label,s=30,color=color,marker=marker,zorder=3)
    rs=np.array([r['paired_speedup'] for r in rows])
    ratio.vlines(x,[r['speedup_p10'] for r in rows],[r['speedup_p90'] for r in rows],color='#9eb2b7',lw=1)
    ratio.scatter(x,rs,color='#274c57',s=23,label='Paired median (P10–P90)')
    ratio.axhline(1,color='#555555',ls='--',lw=1)
    ratio.legend(fontsize=8)
    ratio.set(xlabel='Actual single-camera input area (MPix)',ylabel='Eager / Graph (×)')
    ax.set(title=f"ResNet + FPN on Thor   |   seed {plan['seed']}",ylabel='Single-camera stream span (ms)')
    ax.legend(fontsize=8)
    ax.set_xlim(min(0,x.min()),max(x.max(), max([p['pixels']/1e6 for p in plan['historical']],default=0))*1.04)
    fig.savefig(run/'backbone_graph_compare.png',dpi=200)
    plt.close(fig)
    low=[r for r in rows if r['small']]
    med=lambda key:float(np.median([r[key] for r in low]))
    summary=dict(small_max_px=plan['small_max_px'],small_shapes=len(low),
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
    print(f"Figure: {run/'backbone_graph_compare.png'}")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    render(p.parse_args().run_dir.resolve())
