"""Validate and aggregate the two arms, matching every observation by shape and input."""
import csv
import math
from collections import defaultdict

import numpy as np
from common import read_json, read_status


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


def load_measurements(run):
    if read_status(run).get('phase')!='done':
        raise ValueError('A completed online run is required for plotting')
    plan=read_json(run/'plan.json')
    shapes=[tuple(hw) for hw in plan['shapes']]
    from design import sample
    expected_shapes=sample(*plan['image_hw'],plan['shape_seed'],plan['min_aspect'],plan['max_aspect'])
    if shapes != expected_shapes or plan.get('design') != 'thor-graph-aspect-v1':
        raise ValueError('Expected the complete 100-shape random sampling plan')
    frames={(c['scene'],idx,r,h,w) for c in plan['cases'] for idx in c['measure']
            for r in range(plan['repeats']) for h,w in shapes}
    cameras={frame+(camera,) for frame in frames for camera in range(6)}
    gpu=pairs(run/'camera.csv',cameras,['cnn_span_ms','cpu_enqueue_ms'],True)
    wall=pairs(run/'frames.csv',frames,['e2e_wall_ms'],False)
    with (run/'capture.csv').open() as f:
        capture_rows=list(csv.DictReader(f))
        costs={(int(r['h']),int(r['w'])):r for r in capture_rows}
    if len(capture_rows)!=len(shapes) or set(costs)!=set(shapes):
        raise ValueError('Capture report does not match shape plan')
    rows=[]
    for h,w in sorted(shapes,key=lambda hw:math.prod(hw)):
        c=gpu[h,w]
        e,g=c[:,0,0],c[:,1,0]
        ew,gw=wall[h,w][:,0,0],wall[h,w][:,1,0]
        delta=float(np.median(ew-gw))
        setup=float(costs[h,w]['setup_verified_ms'])
        rows.append(dict(h=h,w=w,pixels=h*w,width_over_height=w/h,calls=len(e),
                         eager_ms=float(np.median(e)),graph_copy_replay_ms=float(np.median(g)),
                         paired_gain_ms=float(np.median(e-g)),paired_speedup=float(np.median(e/g)),
                         speedup_p10=float(np.percentile(e/g,10)),speedup_p90=float(np.percentile(e/g,90)),
                         eager_host_ms=float(np.median(c[:,0,1])),graph_host_ms=float(np.median(c[:,1,1])),
                         eager_frame_ms=float(np.median(ew)),graph_frame_ms=float(np.median(gw)),
                         paired_frame_gain_ms=delta,setup_verified_ms=setup,
                         estimated_break_even_frames=math.ceil(setup/delta) if delta>0 else None))
    return plan,rows
