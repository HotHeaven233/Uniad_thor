#!/usr/bin/env python3
"""Benchmark positive query counts, comparing variants on identical real frames."""
import argparse
import csv
import numpy as np
from orders import ARMS, input_ids, expected_order, digest
from scatter_design import positive_counts
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def configure():
    sys.path.insert(0, str(ROOT/'tools/test/encoder_cost'))
    import workload
    from workload import PAIR_SEED, frame_pairs
    from hooks import install
    base = workload.base
    t = base.torch
    if not t.cuda.is_available():
        raise RuntimeError('CUDA-enabled Thor required')
    cfg_path = Path(os.environ.get('CONFIG','projects/configs/stage2_e2e/base_e2e_tf32.py')).resolve()
    weight = Path(os.environ.get('CHECKPOINT','ckpts/uniad_base_e2e.pth')).resolve()
    base.seed_everything(PAIR_SEED)
    t.backends.cuda.matmul.allow_tf32 = t.backends.cudnn.allow_tf32 = True
    t.backends.cudnn.benchmark = False
    cfg = base.Config.fromfile(str(cfg_path))
    if cfg.get('fp16') is not None:
        raise ValueError('Expected FP32/TF32 configuration')
    base.import_project_modules(cfg)
    cfg.model.pretrained = cfg.model.train_cfg = None
    cfg.data.test.test_mode = True
    if int(cfg.data.test.pop('samples_per_gpu',1)) != 1:
        raise ValueError('Requires batch one')
    ds = base.build_dataset(cfg.data.test)
    pairs = frame_pairs(ds.data_infos)
    for p in pairs:
        scene = sorted((i for i,m in enumerate(ds.data_infos) if str(m['scene_token'])==p['scene']),
                       key=lambda i:ds.data_infos[i]['timestamp'])
        j = scene.index(p['measured'])
        if j == len(scene)-1:
            if len(scene)<3:
                raise ValueError('Need three consecutive frames for cache validation')
            p.update(previous=scene[-3], measured=scene[-2], following=scene[-1])
        else:
            p['following'] = scene[j+1]
    model = base.build_model(cfg.model,test_cfg=cfg.get('test_cfg'))
    weights = base.load_checkpoint(model,str(weight),map_location='cpu')
    model.CLASSES = weights.get('meta',{}).get('CLASSES',ds.CLASSES)
    del weights
    model.eval().cuda()
    ae, warp = base.load_ae(HERE/'ae')
    state = install(model, ae, warp)
    net = base.MMDataParallel(model,device_ids=[t.cuda.current_device()])
    env = dict(config=str(cfg_path),checkpoint=str(weight),git=workload.git_head(),gpu=t.cuda.get_device_name(),
               torch=str(t.__version__),cuda=t.version.cuda,ae_blobs=base.EXPECTED,tf32=True)
    return workload,ds,pairs,model,state,net,env


def snapshot(state, ids):
    # Transfer only during numerical validation, outside headline timings.
    coords, mask = state['projection']
    if mask.size(2) != len(ids):
        coords, mask = coords.index_select(2,ids), mask.index_select(2,ids)
    tensors = dict(bev=state['output'], coords=coords, mask=mask)
    tensors.update({f'cache_{i}':value for i,value in enumerate(state['cache'])})
    return {k:v.detach().cpu() for k,v in tensors.items()}


def compare(t, reference, actual):
    worst = 0.
    for k, expected in reference.items():
        got = actual[k]
        if k == 'mask':
            if not t.equal(got,expected):
                raise AssertionError('Camera visibility differs')
        else:
            try:
                t.testing.assert_close(got,expected,rtol=1e-3,atol=1e-4)
            except AssertionError as exc:
                raise AssertionError(f'Numerical mismatch in {k}: {exc}') from exc
            worst = max(worst,(got-expected).abs().max().item())
    return worst


def collect(args, out, settings):
    workload,ds,pairs,model,state,net,env = configure()
    from workload import PAIR_SEED, query_ids
    from diagnostics import Sections
    base = workload.base
    t = base.torch
    state['tile'] = args.tile
    pairs = pairs[:args.scenes]
    plan = dict(settings=settings,pairs=pairs,environment=env)
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    def start(arm, pi, pair, check=False):
        base._reset_temporal_state(model)
        state.update(mode='warm',variant=arm,check=check,indices=None,cache=None,pose=None,
                     projection=None,output=None,device_ids=None)
        workload.forward(net,ds,pair['previous'],pair['scene'],PAIR_SEED+pi*3,state)

    def run(pi, pair, frame, ids):
        raw = input_ids(ids,state['variant'],args.seed,pi,pair[frame])
        state.update(mode='measure', indices=raw)
        result = workload.forward(net,ds,pair[frame],pair['scene'],PAIR_SEED+pi*3+
                                  (1 if frame=='measured' else 2),state)
        if state['check']:
            executed = state['executed_ids'].detach().cpu().numpy()
            if not np.array_equal(executed,expected_order(raw,state['variant'],args.tile)):
                raise AssertionError('Unexpected execution order')
            if not np.array_equal(np.sort(executed),ids):
                raise AssertionError('Active query set changed')
            state['order_hash']=digest(executed)
        return result

    # Run each variant on two successive selective frames; compare dense warm state as well.
    # Headline samples below are fresh runs without diagnostic events or snapshots.
    fields = ['pair','q','variant','max_abs_error','sections_ms','mask_hash','execution_hash','gather_calls']
    with (out/'validation.csv').open('x',newline='') as f:
        checks = csv.DictWriter(f,fields)
        checks.writeheader()
        for pi,pair in enumerate(pairs):
            for q in args.queries:
                ids = query_ids(args.seed,pi,q)
                next_ids = query_ids(args.seed,pi+len(pairs),q)
                device_ids = [t.as_tensor(x,device='cuda') for x in (ids,ids,next_ids)]
                for arm in args.variants:
                    stages = Sections()
                    start(arm,pi,pair,True)
                    snapshots = [snapshot(state,device_ids[0])]
                    with stages.attach(model.pts_bbox_head.transformer.encoder,state):
                        run(pi,pair,'measured',ids)
                    order_hash=state['order_hash']
                    gathers=len(stages.spans['history_gather'])
                    if gathers != int(arm[-1]) or len(stages.spans['tsa_sampling'])!=6:
                        raise AssertionError(f'Unexpected gather or TSA call count for {arm}')
                    snapshots.append(snapshot(state,device_ids[1]))
                    run(pi,pair,'following',next_ids)
                    snapshots.append(snapshot(state,device_ids[2]))
                    if arm=='row6':
                        reference = snapshots
                        error = 0.
                    else:
                        error = 0.
                        for label, expected, actual in zip(('warm','measured','following'),reference,snapshots):
                            try:
                                error = max(error,compare(t,expected,actual))
                            except AssertionError as exc:
                                raise AssertionError(f'{arm}, Q={q}, scene={pi}, {label}: {exc}') from exc
                        del expected, actual
                    del snapshots
                    checks.writerow(dict(pair=pi,q=q,variant=arm,max_abs_error=error,
                                         sections_ms=json.dumps(stages.values()),mask_hash=digest(ids),
                                         execution_hash=order_hash,gather_calls=gathers))
                    f.flush()
                del reference
                print(f'Numerics passed: scene {pi+1}, Q={q}',flush=True)
    state.update(check=False,output=None,projection=None)
    fields=['pair','scene','frame','sample','q','mask_hash','repeat','order','variant',
            'core_ms','wrapper_ms','warp_ms','e2e_ms']
    with (out/'timings.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fields)
        writer.writeheader()
        for rep in range(args.repeats):
            for pi,pair in enumerate(pairs):
                order=list(args.queries)
                random.Random(f'{args.seed}/{pi}/{rep}').shuffle(order)
                for q in order:
                    ids=query_ids(args.seed,pi,q)
                    mask_hash=digest(ids)
                    arms=list(args.variants)
                    random.Random(f'{args.seed}/{pi}/{q}').shuffle(arms)
                    if rep%2:
                        arms.reverse()
                    for pos,arm in enumerate(arms):
                        start(arm,pi,pair)
                        e2e,sample=run(pi,pair,'measured',ids)
                        rec=state['record']
                        writer.writerow(dict(pair=pi,scene=pair['scene'],frame=pair['measured'],sample=sample,
                            q=q,mask_hash=mask_hash,repeat=rep,order=pos,variant=arm,core_ms=base.ms(rec['core']),
                            wrapper_ms=base.ms(rec['total']),warp_ms=base.ms(rec['warp']),e2e_ms=e2e))
                    f.flush()
                    print(f'Paired timing: repeat {rep+1}/{args.repeats}, scene {pi+1}, Q={q}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--run-dir',type=Path,required=True)
    qgroup=p.add_mutually_exclusive_group()
    qgroup.add_argument('--queries',type=int,nargs='+')
    qgroup.add_argument('--points100',action='store_true',help='Use the previous 100 positive selective counts')
    p.add_argument('--tile',type=int,default=8)
    p.add_argument('--repeats',type=int,default=4)
    p.add_argument('--scenes',type=int,choices=[1,2,3],default=1)
    a=p.parse_args()
    if not 0<=a.seed<2**32 or a.repeats<1 or not 1<=a.tile<=200:
        p.error('Invalid seed, repeats or tile size')
    a.queries=positive_counts(a.seed) if a.points100 else (a.queries or [256,4096,16384])
    if not all(0<q<40000 for q in a.queries) or len(a.queries)!=len(set(a.queries)):
        p.error('Require distinct selective query counts from 1 to 39999')
    a.variants=list(ARMS)
    out=a.run_dir.resolve()
    settings={k:v for k,v in vars(a).items() if k!='run_dir'}
    from report import read_results
    if (out/'COMPLETE').exists():
        plan,_=read_results(out)
        if plan['settings']!=settings:
            p.error('Existing run has different settings. Use a new --run-dir.')
        print('Reusing complete data:',out)
        return
    out.mkdir(parents=True,exist_ok=False)
    collect(a,out,settings)
    read_results(out,require_done=False)
    (out/'COMPLETE').write_text('ok\n')
    print(out)


if __name__=='__main__':
    main()
