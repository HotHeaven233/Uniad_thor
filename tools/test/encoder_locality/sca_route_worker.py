import argparse
import csv
import itertools
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np


def collect(a):
    import torch
    import torch.nn.functional as F
    import sca_hybrid_ab as h
    import tail_kernel
    from run_tail_skip import Probe, bits
    from sca_route_eval import pick

    token = a.mask.stem
    ids = np.load(a.mask, allow_pickle=False)
    if (not 0 < a.q < 40000 or ids.shape != (a.q,) or ids.dtype.kind not in "iu"
            or ids.min() < 0 or ids.max() >= 40000 or len(np.unique(ids)) != a.q):
        raise ValueError(f"Invalid query IDs: {a.mask}")
    ids = np.sort(ids.astype(np.int64))
    models = json.loads(a.policy.read_text()) if a.policy else None
    arms = ("q_only", "load", "cached") if a.policy else ("pre_skip", "post", "mixed")
    a.out.mkdir(parents=True, exist_ok=False)

    with torch.no_grad(), patch.object(h.hooks, "install", h.install):
        w, ds, _, model, st, net, _ = h.configure()
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        infos = ds.data_infos
        cur, = [i for i,item in enumerate(infos) if str(item["token"]) == token]
        scene = str(infos[cur]["scene_token"])
        older = [i for i,item in enumerate(infos) if str(item["scene_token"]) == scene
                 and item["timestamp"] < infos[cur]["timestamp"]]
        prev = max(older, key=lambda i: infos[i]["timestamp"])
        tr = model.pts_bbox_head.transformer
        layers = list(tr.encoder.layers)

        def forward(i):
            return w.forward(net, ds, i, scene, w.PAIR_SEED+i, st)

        def full(i):
            w.base._reset_temporal_state(model)
            st.update(mode="warm", variant="row6", check=False, indices=None,
                      cache=None, pose=None, map=None, projection=None, output=None)
            return forward(i)

        captures = []
        def capture(mod, args, kw):
            captures.append(kw["bev_mask"][:, 0].any(-1).cpu().numpy())

        handle = layers[0].attentions[1].register_forward_pre_hook(capture, with_kwargs=True)
        try:
            _, got = full(cur)
        finally:
            handle.remove()
        if got != token or len(captures) != 1 or captures[0].shape != (6, 40000):
            raise RuntimeError("Unexpected full-grid SCA capture")

        visible = captures[0][:, ids]
        counts = visible.sum(axis=1)
        e, m = int(counts.sum()), int(counts.max())
        stats = dict(q=a.q, pairs=e, max_cam=m, counts=counts.tolist(), pad=6*m-e)
        plan = dict(token=token, scene=scene, current=cur, previous=prev,
                    seed=a.seed, repeats=a.repeats, cases={"scheduler": stats})
        (a.out/"plan.json").write_text(json.dumps(plan, indent=2))
        np.savez(a.out/"ids.npz", scheduler=ids)
        cached = pick(models, "load", a.q, e, m) if a.policy else None

        ext = h.build()
        probe = Probe(tail_kernel.build(a.out.parents[1]/"mmcv_source"))
        merge = h.build_merge()
        fused = h.make_fused(h.hooks.compact, lambda x,y: merge(x,y,st["map"]))
        emb = model.pts_bbox_head.bev_embedding.weight.detach()
        projs = [layer.attentions[0].value_proj for layer in layers]
        tables = [p(emb).contiguous() for p in projs]
        geom = [[] for _ in layers]

        def run(arm, check):
            full(prev)
            st.update(mode="measure", indices=ids, map=None, check=check)
            route = arm
            motion, hits = [], []
            with ExitStack() as stack:
                stack.enter_context(patch.object(h.hooks, "compact", fused))

                def take(mod, args, out):
                    motion.append(out.reshape(1, -1)*tr.use_can_bus)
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
                        nonlocal route
                        if k == 0:
                            if arm == "load":
                                n = kw["bev_mask"][:, 0].any(-1).sum(1).tolist()
                                route = pick(models, arm, len(ids), sum(n), max(n))
                            elif arm == "q_only":
                                route = pick(models, arm, len(ids))
                            elif arm == "cached":
                                route = cached

                        hits.append(k)
                        if check:
                            np.testing.assert_array_equal(
                                kw["bev_mask"][:, 0].any(-1).cpu().numpy(), visible)
                        if route == "reference":
                            return native(*args, **kw)
                        if route == "pre_skip":
                            y = probe.call("C", k, sca, native, args, kw, check, False)
                        elif route == "post":
                            y = h.compact_sca(ext, False, sca, *args, **kw)
                        elif route == "mixed":
                            y = h.hybrid(ext, sca, native, args, kw, geom[k], check)
                        else:
                            raise ValueError(route)

                        if check:
                            ref = native(*args, **kw)
                            if route == "pre_skip":
                                bits(ref, y, "SCA pre_skip")
                            else:
                                torch.testing.assert_close(y, ref, rtol=1e-3, atol=1e-4)
                        return y

                    stack.enter_context(patch.object(sca, "forward", spatial))

                wall, got = forward(cur)

            if got != token or hits != list(range(len(layers))):
                raise RuntimeError("Frame or encoder layer mismatch")
            if check:
                return route, h.snapshot(st, torch.as_tensor(ids, device="cuda"))
            record = st["record"]
            return dict(chosen=route, wrapper_ms=w.base.ms(record["total"]),
                        core_ms=w.base.ms(record["core"]), e2e_ms=wall)

        _, ref = run("reference", True)
        for arm in arms:
            chosen, out = run(arm, True)
            if chosen == "pre_skip":
                for key in ref:
                    bits(ref[key], out[key], key)
            else:
                h.compare(torch, ref, out)
            if arm == "load" and chosen != cached:
                raise ValueError("Live and cached routes disagree")

        del ref, out
        st.update(output=None, projection=None)
        print("PASS", token, "Q", a.q, "E", e, "M", m, flush=True)

        orders = list(itertools.permutations(arms))
        partial = a.out/"timings.partial.csv"
        fields = ("case", "repeat", "arm", "chosen", "wrapper_ms", "core_ms", "e2e_ms")
        with partial.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for rep in range(a.repeats):
                for arm in orders[rep % len(orders)]:
                    writer.writerow(dict(case="scheduler", repeat=rep, arm=arm,
                                         **run(arm, False)))
                f.flush()
        partial.rename(a.out/"timings.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["data"])
    p.add_argument("--mask", type=Path, required=True)
    p.add_argument("--q", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=3260233994)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--policy", type=Path)
    collect(p.parse_args())
