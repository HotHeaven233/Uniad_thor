import argparse
import csv
import fcntl
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np


def put(path, text):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def table(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def run(src, out):
    raw = (src/"plan.json").read_bytes()
    plan = json.loads(raw)
    points = plan["points"]
    if (len(points) != 100 or {p["point"] for p in points} != set(range(100))
            or len({p["q"] for p in points}) != 100):
        raise ValueError("Expected the existing 100-point plan")

    arrays = {}
    for p in points:
        path = src/p["mask"]
        x = np.load(path, allow_pickle=False)
        if (path.stem != p["token"] or x.dtype != np.int64 or x.shape != (p["q"],)
                or not 0 < len(x) < 40000 or x[0] < 0 or x[-1] >= 40000
                or np.any(x[1:] <= x[:-1])
                or hashlib.sha256(x.tobytes()).hexdigest() != p["ids_sha256"]):
            raise ValueError(f"Mask does not match plan: {path}")
        arrays[p["point"]] = x

    ranked = sorted(points, key=lambda p: p["q"])
    probes = [ranked[i] for i in (0, 49, 99)]
    spec = dict(protocol="fast-pair-v1", source=str(src), seed=plan["seed"],
                plan_sha256=hashlib.sha256(raw).hexdigest(), repeats=1,
                checked_q=[p["q"] for p in probes])
    meta = out/"fast_run.json"
    if meta.exists() and json.loads(meta.read_text()) != spec:
        raise ValueError("Fast directory belongs to a different plan")
    if not meta.exists():
        if any(p.name != ".fast.lock" for p in out.iterdir()):
            raise ValueError("Choose a fresh fast output directory")
        put(meta, json.dumps(spec, indent=2))

    pairs = out/"pairs"
    pairs.mkdir(exist_ok=True)

    def pair_file(p):
        return pairs/f"{p['point']:03d}.json"

    pending = [p for p in points if not pair_file(p).exists()]
    if pending:
        import torch
        import bench_combo as c

        ds, model, st, net, cfg, ckpt = c.setup(plan["seed"])
        enc = model.pts_bbox_head.transformer.encoder
        scas = [layer.attentions[1] for layer in enc.layers]
        if len(scas) != 6:
            raise ValueError("Expected six SCA layers")

        env = dict(config=cfg, checkpoint=ckpt, git=c.w.git_head(),
                   gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                   cuda=torch.version.cuda)
        env_path = out/"environment.json"
        if env_path.exists() and json.loads(env_path.read_text()) != env:
            raise ValueError("Model environment changed since previous fast run")
        put(env_path, json.dumps(env, indent=2))

        fused = c.extension(scas[0].deformable_attention, enc)
        cache, mods = [], []
        for s in scas:
            m = s.deformable_attention
            mods.append((s, c.variant(s, c.outer_combo,
                                     cached_geometry=c.cached_geometry, cache=cache)))
            mods.append((m, c.variant(m, c.inner_combo, shared=c.shared, fused=fused)))

        infos = ds.data_infos
        index = {str(d["token"]): i for i, d in enumerate(infos)}
        frames = {}
        for p in points:
            token, scene = p["token"], p["scene"]
            if token in frames:
                continue
            cur = index[token]
            t = infos[cur]["timestamp"]
            if str(infos[cur]["scene_token"]) != scene:
                raise ValueError(f"Wrong scene: {token}")
            prev = max((i for i, d in enumerate(infos)
                        if str(d["scene_token"]) == scene and d["timestamp"] < t),
                       key=lambda i: infos[i]["timestamp"])
            frames[token] = cur, prev, str(infos[prev]["token"])

        @torch.no_grad()
        def step(p, arm, save=None):
            token, scene = p["token"], p["scene"]
            cur, prev, prev_token = frames[token]
            cache.clear()
            c.base._reset_temporal_state(model)
            st.update(mode="warm", indices=None, cache=None, pose=None,
                      warped=None, warped_layers=None)
            _, got = c.w.forward(net, ds, prev, scene, c.w.PAIR_SEED+prev, st)
            if got != prev_token:
                raise RuntimeError("Wrong history frame")

            st.update(mode="measure", indices=arrays[p["point"]])
            with ExitStack() as stack:
                if arm == "BCD2":
                    for m, fn in mods:
                        stack.enter_context(patch.object(m, "forward", fn))
                if save is not None:
                    modules = [(f"sca{i}", s) for i, s in enumerate(scas)] + [("encoder", enc)]
                    for name, mod in modules:
                        def hook(mod, inputs, y, name=name):
                            save(name, y)
                        stack.callback(mod.register_forward_hook(hook).remove)
                wall, got = c.w.forward(net, ds, cur, scene, c.w.PAIR_SEED+cur, st)

            r = st["record"]
            if (got != token or r["n"] != p["q"] or r["layer_count"] != 6
                    or len(cache) != int(arm == "BCD2")):
                raise RuntimeError("Frame, Q, layer count or geometry cache mismatch")
            if save is not None:
                for i, y in enumerate(st["cache"]):
                    save(f"cache{i}", y)
            return c.base.ms(r["total"]), c.base.ms(r["core"]), wall

        checks, bitcounts = [], {}
        expected = {"encoder"} | {f"{k}{i}" for k in ("sca", "cache") for i in range(6)}
        for p in probes:
            ref = {}

            def reference(name, y):
                ref[name] = y.detach().to("cpu", copy=True).contiguous()

            def compare(name, y):
                a = ref.pop(name)
                b = y.detach().to("cpu", copy=True).contiguous()
                if a.shape != b.shape or a.dtype != torch.float32 or b.dtype != a.dtype:
                    raise ValueError(f"Shape/dtype mismatch: {name}")
                same = torch.equal(a.view(torch.int32), b.view(torch.int32))
                bad = int((~torch.isclose(b, a, rtol=1e-3, atol=1e-4)).sum())
                checks.append(dict(point=p["point"], q=p["q"], tensor=name, bitwise=same,
                                   outside_tol=bad, max_abs=float((b-a).abs().max())))
                if bad:
                    table(out/"validation_failed.csv", checks)
                    raise ValueError(f"Validation failed: {checks[-1]}")

            step(p, "A", reference)
            if set(ref) != expected:
                raise RuntimeError("Incomplete validation reference")
            step(p, "BCD2", compare)
            if ref:
                raise RuntimeError("Incomplete validation")
            bitcounts[p["point"]] = sum(r["bitwise"] for r in checks if r["point"] == p["point"])
            print(f"PASS Q={p['q']} tolerance=13/13 "
                  f"bitwise={bitcounts[p['point']]}/13", flush=True)
        table(out/"validation.csv", checks)

        print("集中预热：小、中、大 Q，各跑 A 和 BCD2 一次", flush=True)
        for p in probes:
            for arm in ("A", "BCD2"):
                step(p, arm)

        print(f"开始正式单次配对，待测 {len(pending)}/100 点", flush=True)
        for i, p in enumerate(points):
            path = pair_file(p)
            if path.exists():
                continue
            order = ("A", "BCD2") if i % 2 == 0 else ("BCD2", "A")
            t = {arm: step(p, arm) for arm in order}
            a, b = t["A"][0], t["BCD2"][0]
            if not np.isfinite([*t["A"], *t["BCD2"]]).all() or min(a, b) <= 0:
                raise ValueError("Invalid latency sample")

            row = dict(p, mask=str(src/p["mask"]), first=order[0], repeats=1,
                       A_ms=a, BCD2_ms=b, gain_ms=a-b, gain_pct=100*(1-b/a),
                       faster=int(a>b), A_core_ms=t["A"][1], BCD2_core_ms=t["BCD2"][1],
                       A_e2e_ms=t["A"][2], BCD2_e2e_ms=t["BCD2"][2],
                       bitwise_outputs=bitcounts.get(p["point"], ""))
            put(path, json.dumps(row))
            print(f"[{i+1}/100] Q={p['q']:5d} A={a:.3f} "
                  f"BCD2={b:.3f} gain={a-b:+.3f} ms", flush=True)

    rows = []
    for p in ranked:
        r = json.loads(pair_file(p).read_text())
        if (any(r[k] != p[k] for k in ("point", "token", "scene", "q", "ids_sha256"))
                or r["repeats"] != 1):
            raise ValueError(f"Saved pair does not match plan: {p['point']}")
        rows.append(r)
    table(out/"points.csv", rows)
    print("Saved", out/"points.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    src, out = a.source.resolve(), a.out.resolve()
    if src == out or src in out.parents or out in src.parents:
        ap.error("Use separate source and fast output directories")
    out.mkdir(parents=True, exist_ok=True)
    with (out/".fast.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another fast run is active")
        run(src, out)
