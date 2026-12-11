"""Run from UniAD root. A=native, P=compact/project-first, B=compact/project-last."""
import argparse
import csv
import itertools
import json
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from generate_data import configure, snapshot, compare
from stream_ab import hooks, install, make_fused, build_merge
from sca_compact_apb import build, compact_sca, aggregate


def smoke(ext):
    # Run the actual CUDA kernels. Use a biased projection and include a zero-view query.
    dev = "cuda"
    torch.manual_seed(9876)
    shape = torch.tensor([[2, 3], [1, 2]], device=dev)
    start = torch.tensor([0, 6], device=dev)
    v = torch.randn(2, 8, 8, device=dev)
    proj = torch.nn.Linear(8, 8).cuda()
    cam = torch.tensor([0, 1, 1], device=dev)
    prefix = torch.tensor([0, 2, 2, 3], device=dev)
    loc = torch.rand(3, 2, 2, 3, 2, device=dev) * 2 - .5
    loc[0, :, :, 0] = 0.
    weights = torch.randn(3, 2, 6, device=dev).softmax(-1).view(3,2,2,3)
    pv = proj(v).reshape(2, 8, 2, 4)
    ref = torch.zeros(3, 2, 4, device=dev)
    for e, (q, c) in enumerate(((0,0),(0,1),(2,1))):
        for l, (h, w, first) in enumerate(((2,3,0),(1,2,6))):
            img = pv[c, first:first+h*w].permute(1,2,0).reshape(2,4,h,w)
            grid = (2 * loc[e,:,l] - 1).unsqueeze(1)
            vals = torch.nn.functional.grid_sample(img, grid, align_corners=False)
            ref[q] += (vals[:,:,0] * weights[e,:,l,None,:]).sum(-1)
    ref[0] /= 2
    for pre in (True, False):
        out = aggregate(ext,v,loc,weights,shape,start,cam,prefix,proj,pre)
        torch.testing.assert_close(out,ref.reshape(3,8),rtol=2e-5,atol=2e-5)
    print("PASS CUDA border / bias / multi-view / zero-view", flush=True)


def save(writer, handle, **row):
    if writer is None:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
    writer.writerow(row)
    handle.flush()
    return writer


def ev():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def main(a):
    out = a.run_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    ext, merge = build(), build_merge()
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        smoke(ext)
    with patch.object(hooks,"install",install):
        w,ds,pairs,model,state,net,env = configure()
    torch.backends.cuda.matmul.allow_tf32 = a.math == "tf32"
    torch.backends.cudnn.allow_tf32 = a.math == "tf32"
    pair = pairs[a.scene]
    names = ("measured","following")
    workload = None if a.ids_json is None else json.loads(a.ids_json.read_text())
    def read_ids(i):
        if workload is None:
            return w.query_ids(a.seed, a.scene+i*len(pairs), a.q)
        import numpy as np
        ids = np.asarray(workload[str(pair[names[i]])])
        if (ids.ndim!=1 or ids.dtype.kind not in "iu" or not 0<len(ids)<40000 or
            len(np.unique(ids))!=len(ids) or ids.min()<0 or ids.max()>=40000):
            raise ValueError("Expected distinct positive-workload BEV IDs in [0,39999]")
        return ids.astype(np.int64)
    ids = [read_ids(i) for i in range(2)]
    info = dict(scene=pair, seed=a.seed, q=[len(x) for x in ids], math=a.math,
                ids_source=str(a.ids_json or "seeded random"), environment=env)
    (out/"plan.json").write_text(json.dumps(info,indent=2,default=str))
    layers = [l.attentions[1] for l in model.pts_bbox_head.transformer.encoder.layers]
    native = [m.forward for m in layers]
    fused = make_fused(hooks.compact,lambda h,v:merge(h,v,state["map"]))
    prefix_seed = w.PAIR_SEED + 3*a.scene
    arms = ("A","P","B")
    def warm():
        w.base._reset_temporal_state(model)
        state.update(mode="warm",variant="row6",check=False,cache=None,indices=None,
                     pose=None,projection=None,output=None,map=None)
        w.forward(net,ds,pair["previous"],pair["scene"],prefix_seed,state)
    def call(arm, lid, args, kw):
        if arm == "A":
            return native[lid](*args,**kw)
        return compact_sca(ext,arm=="P",layers[lid],*args,**kw)

    def step(arm,i,check=False,capture=None):
        state.update(mode="measure",variant="row6",indices=ids[i],check=check,map=None)
        hits = []
        with ExitStack() as stack:
            stack.enter_context(patch.object(hooks,"compact",fused))
            for lid, module in enumerate(layers):
                def forward(*args,lid=lid,**kw):
                    hits.append(lid)
                    if capture is not None:
                        capture.append((lid,args,kw))
                    return call(arm,lid,args,kw)
                stack.enter_context(patch.object(module,"forward",forward))
            wall,_ = w.forward(net,ds,pair[names[i]],pair["scene"],prefix_seed+i+1,state)
        if hits != list(range(len(layers))) or len(layers)!=6:
            raise RuntimeError(f"Unexpected selective SCA calls: {hits}")
        r = state["record"]
        val = dict(wrapper_ms=w.base.ms(r["total"]), core_ms=w.base.ms(r["core"]), e2e_ms=wall)
        snap = snapshot(state,torch.as_tensor(ids[i],device="cuda")) if check else None
        return val,snap

    mismatch = []
    def numerical_failure(label, err):
        msg = f"{label}: {err}"
        mismatch.append(msg)
        (out/"numerical_mismatches.txt").write_text("\n".join(mismatch))
        if not a.profile_on_mismatch:
            raise AssertionError(msg) from err
        print("DIAGNOSTIC ONLY:", label, flush=True)

    # Capture inputs from a full A forward, then check each method on identical inputs.
    warm()
    captured = []
    step("A",0,capture=captured)
    orders = list(itertools.permutations(arms))
    replay = {}
    with torch.no_grad(), (out/"replay.csv").open("x",newline="") as f:
        writer = None
        for lid,args,kw in captured:
            ref = call("A",lid,args,kw)
            for arm in arms[1:]:
                got = call(arm,lid,args,kw)
                try:
                    torch.testing.assert_close(got,ref,rtol=1e-3,atol=1e-4)
                except AssertionError as err:
                    numerical_failure(f"{arm} SCA layer {lid}, max_abs="
                                      f"{(got-ref).abs().max().item():.6g}", err)
            torch.cuda.synchronize()
            for rep in range(a.repeats):
                for arm in orders[rep%6]:
                    begin = ev()
                    for _ in range(a.inner):
                        y = call(arm,lid,args,kw)
                        del y
                    end = ev()
                    end.synchronize()
                    ms = begin.elapsed_time(end)/a.inner
                    replay[rep,arm] = replay.get((rep,arm),0.)+ms
                    writer = save(writer,f,layer=lid,repeat=rep,arm=arm,sca_ms=ms)
        print("Checked six SCA layers on matched inputs",flush=True)
    captured.clear()
    del args,kw,got,ref
    for arm in arms:
        warm()
        obs = [step(arm,i,check=True)[1] for i in range(2)]
        if arm=="A":
            refs=obs
        else:
            for i,(x,y) in enumerate(zip(refs,obs)):
                try:
                    err=compare(torch,x,y)
                    print(f"PASS {arm} frame {i}, max_abs={err:.6g}",flush=True)
                except AssertionError as exc:
                    numerical_failure(f"{arm} frame {i} encoder/cache",exc)
            del x,y
    del refs,obs
    rows={}
    with (out/"timings.csv").open("x",newline="") as f:
        writer=None
        for r in range(a.repeats):
            for arm in orders[r%6]:
                warm()
                for i in range(2):
                    vals,_=step(arm,i)
                    rows[r,arm,i]=vals
                    writer=save(writer,f,repeat=r,arm=arm,frame=pair[names[i]],
                                q=len(ids[i]),**vals)
            print(f"Measured {r+1}/{a.repeats}",flush=True)
    for left,right in (("A","P"),("P","B"),("A","B")):
        for metric in ("replay_sca_ms","core_ms","wrapper_ms","e2e_ms"):
            def cost(r,arm):
                if metric=="replay_sca_ms":
                    return replay[r,arm]
                return sum(rows[r,arm,i][metric] for i in range(2))/2
            d=[cost(r,left)-cost(r,right) for r in range(a.repeats)]
            print(f"{left}->{right} {metric:15} {median(d):+8.3f} ms, faster "
                  f"{sum(v>0 for v in d)}/{a.repeats}",flush=True)
    status = "DIAGNOSTIC_ONLY" if mismatch else "DONE"
    (out/status).write_text(status+"\n")
    print(status,flush=True)
    print(out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--q",type=int,default=256)
    p.add_argument("--scene",type=int,choices=range(3),default=0)
    p.add_argument("--seed",type=int,default=3260233994)
    p.add_argument("--math",choices=("tf32","ieee"),default="tf32")
    p.add_argument("--profile-on-mismatch",action="store_true",help="Keep diagnostic timings and mark output when numerical checks fail")
    p.add_argument("--ids-json",type=Path,help="Map both dataset frame indices to BEV ID lists")
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--repeats",type=int,default=6)
    p.add_argument("--inner",type=int,default=2)
    a=p.parse_args()
    if not 0<a.q<40000 or not 0<=a.seed<2**32 or min(a.repeats,a.inner)<1:
        p.error("Invalid Q, seed or repetition count")
    main(a)
