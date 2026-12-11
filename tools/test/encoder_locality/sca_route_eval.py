import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import time_ns

import numpy as np

ARMS = ("pre_skip", "post", "mixed")

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def write(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(path)

def pick(models, policy, q, e=0, m=0):
    features = [q] if policy == "q_only" else [q, e, m]
    bias, weights = models[policy]
    def cost(j):
        return bias[j] + sum(v*w[j] for v,w in zip(features, weights))
    return ARMS[min(range(len(ARMS)), key=cost)]

def scan(a):
    import torch
    import sca_hybrid_ab as h
    from unittest.mock import patch

    files = sorted(a.masks.glob("*.npy"))
    if not files:
        raise SystemExit("No <sample_token>.npy in " + str(a.masks))
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out/"inventory.csv").exists():
        raise SystemExit("inventory.csv already exists; proceed to bench")

    result = []
    with torch.no_grad(), patch.object(h.hooks, "install", h.install):
        w, ds, _, model, st, net, _ = h.configure()
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        infos = ds.data_infos
        index = {str(m["token"]): i for i,m in enumerate(infos)}
        first = {}
        for m in infos:
            scene, t = str(m["scene_token"]), m["timestamp"]
            first[scene] = min(first.get(scene,t), t)

        sca = model.pts_bbox_head.transformer.encoder.layers[0].attentions[1]
        for path in files:
            ids = np.load(path, allow_pickle=False)
            if ids.ndim != 1 or ids.dtype.kind not in "iu":
                raise ValueError(f"Expected a 1-D integer mask: {path}")
            q = len(ids)
            if not q or q == 40000 or path.stem not in index:
                continue
            if len(np.unique(ids)) != q or ids.min()<0 or ids.max()>=40000:
                raise ValueError(f"Invalid BEV indices: {path}")
            i = index[path.stem]
            scene = str(infos[i]["scene_token"])
            if infos[i]["timestamp"] == first[scene]:
                continue

            w.base._reset_temporal_state(model)
            st.update(mode="warm",variant="row6",check=False,indices=None,cache=None,
                      pose=None,map=None,projection=None,output=None)
            counts = []
            def grab(mod,args,kw):
                vis = kw["bev_mask"][:,0].any(-1)
                if tuple(vis.shape) != (6,40000):
                    raise ValueError(vis.shape)
                ix = torch.as_tensor(ids.astype(np.int64),device=vis.device)
                counts.append(vis.index_select(1,ix).sum(1).tolist())

            handle = sca.register_forward_pre_hook(grab,with_kwargs=True)
            try:
                _, token = w.forward(net,ds,i,scene,w.PAIR_SEED+i,st)
            finally:
                handle.remove()
            if token != path.stem or len(counts) != 1:
                raise ValueError(f"Unexpected frame or SCA call count: {path}")
            n = counts[0]
            result.append(dict(token=token,scene=scene,mask=str(path.resolve()),
                               q=q,e=sum(n),m=max(n),ratio=sum(n)/q))
            if len(result)%10 == 0:
                print("scanned",len(result),flush=True)

    if not result:
        raise SystemExit("No eligible token matched Thor")
    write(a.out/"inventory.csv",result)
    print("input files",len(files),"eligible",len(result),
          "scenes",len({r["scene"] for r in result}))
    for key in ("q","ratio","m"):
        print(key,"min/p25/p50/p75/max",
              np.percentile([r[key] for r in result],[0,25,50,75,100]))

def select(a):
    rows = [r for r in read(a.out/"inventory.csv")
            if a.lo<=int(r["q"])<=a.hi and int(r["e"])>0]
    scenes = sorted({r["scene"] for r in rows})
    print("eligible in Q window:",len(rows),"frames,",len(scenes),"scenes",flush=True)
    if len(scenes)<3:
        raise SystemExit("Pilot needs at least 3 eligible scenes in this Q window")
    rng = np.random.default_rng(a.seed)
    rng.shuffle(scenes)
    held = set(scenes[:max(1,len(scenes)//3)])
    result = []
    for s in scenes:
        group = [r for r in rows if r["scene"]==s]
        rng.shuffle(group)
        n = min(a.per_scene,len(group))
        if s not in held:
            group.sort(key=lambda r:float(r["ratio"]))
            idx = np.rint(np.linspace(0,len(group)-1,n)).astype(int)
            group = [group[i] for i in idx]
        result.extend(dict(r,split="test" if s in held else "train") for r in group[:n])
    return result

def fit(out,train):
    y = []
    for r in train:
        rows = read(out/"train"/r["token"]/"timings.csv")
        v = [median(float(x["wrapper_ms"]) for x in rows if x["arm"]==arm)
             for arm in ARMS]
        y.append(np.array(v)-v[0])
    y = np.asarray(y)
    models = {}
    for policy, keys in (("q_only",["q"]),("load",["q","e","m"])):
        x = np.array([[float(r[k]) for k in keys] for r in train])
        mu, sd = x.mean(0), np.maximum(x.std(0),1.)
        z = (x-mu)/sd
        w = np.linalg.solve(z.T@z + np.eye(len(keys)), z.T@(y-y.mean(0)))/sd[:,None]
        models[policy] = [(y.mean(0)-mu@w).tolist(),w.tolist()]
    return models

def report(out):
    data = []
    for r in read(out/"selection.csv"):
        if r["split"]!="test":
            continue
        pairs = {}
        for x in read(out/"test"/r["token"]/"timings.csv"):
            pairs.setdefault(x["repeat"],{})[x["arm"]] = x
        if any(p["load"]["chosen"]!=p["cached"]["chosen"] for p in pairs.values()):
            raise ValueError("Offline and live route disagree at "+r["token"])
        def diff(left,right):
            return [float(p[left]["wrapper_ms"])-float(p[right]["wrapper_ms"])
                    for p in pairs.values()]
        gain = diff("q_only","load")
        p = next(iter(pairs.values()))
        data.append(dict(scene=r["scene"],token=r["token"],q=r["q"],e=r["e"],m=r["m"],
                         q_route=p["q_only"]["chosen"],load_route=p["load"]["chosen"],
                         gain_ms=median(gain),online_cost_ms=median(diff("load","cached")),
                         faster=sum(v>0 for v in gain),repeats=len(gain)))

    write(out/"heldout.csv",data)
    for s in sorted({r["scene"] for r in data}):
        gains = [r["gain_ms"] for r in data if r["scene"]==s]
        print("scene",s,"frames",len(gains),"median gain",round(median(gains),3),"ms")
    for k in ("gain_ms","online_cost_ms"):
        print(k,"frame median",round(median(r[k] for r in data),3),"ms")
    print("changed routes",sum(r["q_route"]!=r["load_route"] for r in data),"/",len(data))

def bench(a):
    out = a.out
    plan = select(a)
    settings = dict(seed=a.seed,repeats=a.repeats,lo=a.lo,hi=a.hi,per_scene=a.per_scene)
    cfg = out/"settings.json"
    if cfg.exists() and (json.loads(cfg.read_text()) != settings
                         or read(out/"selection.csv") != plan):
        raise SystemExit("Settings changed; use the original settings or a new run directory")
    write(out/"selection.csv",plan)
    cfg.write_text(json.dumps(settings,indent=2))
    worker = Path(__file__).with_name("sca_route_worker.py")
    for stage in ("train","test"):
        model_path = out/"models.json"
        if stage=="test":
            model_path.write_text(json.dumps(
                fit(out,[r for r in plan if r["split"]=="train"]),indent=2))
        for r in plan:
            if r["split"]!=stage:
                continue
            dest = out/stage/r["token"]
            if not (dest/"timings.csv").exists():
                if dest.exists():
                    dest.rename(dest.with_name(dest.name+".incomplete."+str(time_ns())))
                cmd = [sys.executable,str(worker),"data","--mask",r["mask"],"--q",r["q"],
                       "--out",str(dest),"--seed",str(a.seed),"--repeats",str(a.repeats)]
                if stage=="test":
                    cmd += ["--policy",str(model_path)]
                print(stage,r["token"],"Q",r["q"],flush=True)
                subprocess.run(cmd,check=True)
            stats = json.loads((dest/"plan.json").read_text())["cases"]["scheduler"]
            if (stats["pairs"],stats["max_cam"])!=(int(r["e"]),int(r["m"])):
                raise ValueError("Geometry changed for "+r["token"])
    report(out)

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["scan","bench","report"])
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--masks",type=Path)
    p.add_argument("--lo",type=int,default=1536)
    p.add_argument("--hi",type=int,default=2560)
    p.add_argument("--per-scene",type=int,default=4)
    p.add_argument("--repeats",type=int,choices=range(6,61,6),default=6)
    p.add_argument("--seed",type=int,default=3260233994)
    a = p.parse_args()
    if a.mode=="scan" and not a.masks:
        p.error("scan needs --masks")
    if a.lo>a.hi or a.per_scene<1 or not 0<=a.seed<2**32:
        p.error("invalid selection parameters")
    if a.mode=="report":
        report(a.out)
    else:
        {"scan":scan,"bench":bench}[a.mode](a)
