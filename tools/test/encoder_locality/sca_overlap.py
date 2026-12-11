import argparse
import csv
import itertools
import json
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

ARMS = ("pre_skip", "post", "mixed")


def workloads(vis, q, seed, frame, real):
    degree = vis.sum(axis=0)
    rng = np.random.default_rng(np.random.SeedSequence([seed, frame]))
    pool = rng.permutation(np.flatnonzero(degree))
    if len(pool) < q:
        raise ValueError("Too few visible grid cells for this Q")

    cases = {"random_visible": np.sort(pool[:q])}
    for name, sign in (("low", 1), ("high", -1)):
        # Stable ordering preserves seeded random tie-breaking.
        order = np.argsort(sign * degree[pool], kind="stable")
        cases[name] = np.sort(pool[order[:q]])
    if real is not None:
        cases["scheduler"] = real
    return cases


def describe(vis, ids):
    n = vis[:, ids].sum(axis=1)
    return dict(q=len(ids), pairs=int(n.sum()), max_cam=int(n.max()),
                pad=int(len(n)*n.max()-n.sum()), counts=n.tolist(),
                multi=int((vis[:, ids].sum(0) >= 2).sum()))


def report(folder):
    by = {}
    with (folder/"timings.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            runs = by.setdefault(r["case"], {})
            runs.setdefault(int(r["repeat"]), {})[r["arm"]] = float(r["wrapper_ms"])
    plan = json.loads((folder/"plan.json").read_text())

    for name, runs in by.items():
        med = {a: median(v[a] for v in runs.values()) for a in ARMS}
        win = min(med, key=med.get)
        info = plan["cases"][name]
        print(f"\n{name}: E={info['pairs']}  M={info['max_cam']}  "
              f"wrapper medians(ms) " +
              " ".join(f"{a}={med[a]:.3f}" for a in ARMS))
        for other in ARMS:
            if other == win:
                continue
            delta = [v[other]-v[win] for v in runs.values()]
            print(f"  {win} vs {other}: {median(delta):+.3f} ms, "
                  f"faster={sum(d > 0 for d in delta)}/{len(delta)}")


def collect(a):
    import torch
    import torch.nn.functional as F
    import sca_hybrid_ab as h
    import tail_kernel
    from run_tail_skip import Probe, bits

    if a.out.exists():
        raise FileExistsError(f"Use a new --out: {a.out}")
    a.out.mkdir(parents=True)

    with torch.no_grad(), patch.object(h.hooks, "install", h.install):
        w, ds, pairs, model, st, net, _ = h.configure()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        infos = ds.data_infos
        pair = pairs[a.scene]
        prev, cur, scene = pair["previous"], pair["measured"], pair["scene"]

        real = None
        if a.mask:
            hit = [i for i,m in enumerate(infos) if str(m["token"]) == a.mask.stem]
            if len(hit) != 1:
                raise ValueError("Mask filename must be a Thor sample token")
            cur = hit[0]
            scene = str(infos[cur]["scene_token"])
            older = [i for i,m in enumerate(infos)
                     if str(m["scene_token"]) == scene
                     and m["timestamp"] < infos[cur]["timestamp"]]
            if not older:
                raise ValueError("Selected sample has no previous frame")
            prev = max(older, key=lambda i: infos[i]["timestamp"])
            real = np.load(a.mask, allow_pickle=False)
            if (real.shape != (a.q,) or real.dtype.kind not in "iu" or
                    len(np.unique(real)) != a.q or real.min() < 0 or real.max() >= 40000):
                raise ValueError("Mask must contain exactly Q distinct integer BEV IDs")
            real = np.sort(real.astype(np.int64))

        data_seed = w.PAIR_SEED
        token = str(infos[cur]["token"])
        tr = model.pts_bbox_head.transformer
        layers = list(tr.encoder.layers)

        def full(idx):
            w.base._reset_temporal_state(model)
            st.update(mode="warm", variant="row6", check=False, indices=None,
                      cache=None, pose=None, map=None, projection=None, output=None)
            return w.forward(net, ds, idx, scene, data_seed+idx, st)

        # One untimed full-grid pass obtains this frame's actual camera visibility.
        masks = []
        def get_mask(mod, args, kw):
            masks.append(kw["bev_mask"][:, 0].any(-1).cpu().numpy())

        hook = layers[0].attentions[1].register_forward_pre_hook(get_mask, with_kwargs=True)
        try:
            _, got = full(cur)
        finally:
            hook.remove()
        if got != token or len(masks) != 1 or masks[0].shape != (6, 40000):
            raise ValueError("Unexpected full-grid visibility capture")

        vis = masks[0]
        cases = workloads(vis, a.q, a.seed, cur, real)
        stats = {name: describe(vis, ids) for name, ids in cases.items()}
        print("SELECTION", json.dumps(stats), flush=True)
        if stats["high"]["pairs"] <= stats["low"]["pairs"]:
            raise ValueError("This frame gives no overlap contrast")

        np.savez(a.out/"ids.npz", **cases)
        plan = dict(token=token, scene=scene, current=cur, previous=prev, q=a.q,
                    seed=a.seed, repeats=a.repeats, cases=stats)
        (a.out/"plan.json").write_text(json.dumps(plan, indent=2))

        ext = h.build()
        probe = Probe(tail_kernel.build(a.out/"mmcv_source"))
        merge = h.build_merge()
        fused = h.make_fused(h.hooks.compact, lambda x,y: merge(x,y,st["map"]))
        emb = model.pts_bbox_head.bev_embedding.weight.detach()
        projs = [layer.attentions[0].value_proj for layer in layers]
        tables = [p(emb).contiguous() for p in projs]
        geom = [[] for _ in layers]

        def run(name, arm, check):
            ids = cases[name]
            # Each arm and each selection starts from the identical full previous frame.
            full(prev)
            st.update(mode="measure", check=check, indices=ids, map=None)
            motion, hits = [], []
            with ExitStack() as stack:
                stack.enter_context(patch.object(h.hooks, "compact", fused))
                def take(mod, inputs, out):
                    motion.append(out.reshape(1,-1) * tr.use_can_bus)
                stack.callback(tr.can_bus_mlp.register_forward_hook(take).remove)

                for k, (layer, p) in enumerate(zip(layers, projs)):
                    def static(x, k=k, p=p):
                        if len(motion) != 1 or x.shape != (2, *emb.shape):
                            raise ValueError("Unexpected TSA input")
                        y = torch.empty_like(x, memory_format=torch.contiguous_format)
                        torch.addmm(p.bias, x[0], p.weight.T, out=y[0])
                        torch.add(tables[k], F.linear(motion[0], p.weight), out=y[1])
                        return y
                    stack.enter_context(patch.object(p, "forward", static))

                    sca = layer.attentions[1]
                    native = sca.forward
                    def spatial(*args, k=k, sca=sca, native=native, **kw):
                        hits.append(k)
                        if check:
                            actual = kw["bev_mask"][:, 0].any(-1).cpu().numpy()
                            np.testing.assert_array_equal(actual, vis[:, ids])
                        if arm == "reference":
                            return native(*args, **kw)
                        if arm == "pre_skip":
                            y = probe.call("C", k, sca, native, args, kw, check, False)
                        elif arm == "post":
                            y = h.compact_sca(ext, False, sca, *args, **kw)
                        else:
                            y = h.hybrid(ext, sca, native, args, kw, geom[k], check)
                        if check:
                            ref = native(*args, **kw)
                            if arm == "pre_skip":
                                bits(ref, y, "SCA skip")
                            else:
                                torch.testing.assert_close(y, ref, rtol=1e-3, atol=1e-4)
                        return y
                    stack.enter_context(patch.object(sca, "forward", spatial))

                wall, got = w.forward(net, ds, cur, scene, data_seed+cur, st)

            if got != token or hits != list(range(len(layers))):
                raise RuntimeError("Unexpected frame or SCA call count")
            if check:
                return h.snapshot(st, torch.as_tensor(ids, device="cuda"))
            rec = st["record"]
            return dict(wrapper_ms=w.base.ms(rec["total"]),
                        core_ms=w.base.ms(rec["core"]), e2e_ms=wall)

        for name in cases:
            ref = run(name, "reference", True)
            for arm in ARMS:
                got = run(name, arm, True)
                if arm == "pre_skip":
                    for k in ref:
                        bits(ref[k], got[k], k)
                else:
                    h.compare(torch, ref, got)
                del got
            del ref
            print("PASS", name, flush=True)
        st.update(output=None, projection=None)

        orders = list(itertools.permutations(ARMS))
        rng = np.random.default_rng(a.seed)
        partial = a.out/"timings.partial.csv"
        with partial.open("x", newline="") as f:
            writer = None
            for r in range(a.repeats):
                for j in rng.permutation(len(cases)):
                    name = list(cases)[j]
                    for arm in orders[(r+int(j)) % 6]:
                        row = dict(case=name, repeat=r, arm=arm, **run(name, arm, False))
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    f.flush()
                print(f"timing {r+1}/{a.repeats}", flush=True)
        partial.rename(a.out/"timings.csv")
    report(a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("data", "report"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--q", type=int, default=2048)
    p.add_argument("--scene", type=int, choices=range(3), default=0)
    p.add_argument("--seed", type=int, default=3260233994)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--mask", type=Path)
    a = p.parse_args()
    if not 0 < a.q < 40000 or not 0 <= a.seed < 2**32 or a.repeats < 1:
        p.error("Invalid Q, seed or repeats")
    if a.mode == "data":
        collect(a)
    else:
        report(a.out)
