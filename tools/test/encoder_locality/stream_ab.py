import argparse
import csv
import importlib
import itertools
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

from cache_sca_probe import build_merge, make_fused
from generate_data import compare, configure, snapshot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "encoder_cost"))
import hooks


def event():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


original_install = hooks.install


def install(model, ae, native):
    def warp(x, *args, **kw):
        if state["map"] is None:
            m = native(labels, *args, **kw)[0].reshape(-1).int()
            ids = state["device_ids"]
            m.index_copy_(
                0, ids, -1 - torch.arange(len(ids), device=x.device, dtype=torch.int32)
            )
            state["map"] = m
        return x, None

    state = original_install(model, ae, warp)
    labels = torch.arange(40000, device="cuda", dtype=torch.float32).reshape(1, -1, 1)
    return state


class Schedule:
    def __init__(self, arm, diag):
        self.arm = arm
        self.diag = diag
        self.aux = torch.cuda.Stream()
        self.pending = {}

    def submit(self, key, x, fn):
        if key in self.pending:
            raise RuntimeError("Unconsumed projection")
        main = torch.cuda.current_stream()
        stream = self.aux if self.arm == "C" else main
        if self.arm == "C":
            stream.wait_stream(main)
            x.record_stream(stream)
        with torch.cuda.stream(stream):
            begin = event() if self.diag else None
            value = fn(x)
            ready = torch.cuda.Event(enable_timing=self.diag)
            ready.record()
        self.pending[key] = value, ready, begin

    def take(self, key):
        value, ready, begin = self.pending.pop(key)
        before = event() if self.diag else None
        if self.arm == "C":
            main = torch.cuda.current_stream()
            main.wait_event(ready)
            value.record_stream(main)
        if self.diag:
            self.spans.append((begin, ready, before, event()))
        self.hits += 1
        return value


def sca_hooks(stack, head, sched, state):
    layers = head.transformer.encoder.layers
    scope = importlib.import_module(type(layers[0].attentions[1].deformable_attention).__module__)
    sampler = scope.MultiScaleDeformableAttnFunction_fp32

    def sample(value, *args, **kw):
        sched.take(state.pop("sample_key"))
        return sampler.apply(value, *args, **kw)

    proxy = type("Sample", (), {"apply": staticmethod(sample)})
    stack.enter_context(patch.object(scope, "MultiScaleDeformableAttnFunction_fp32", proxy))

    for layer in layers:
        tsa, sca = layer.attentions
        deform = sca.deformable_attention
        proj = deform.value_proj

        def start(*args, old=tsa.forward_selective, p=proj, project=proj.forward, **kw):
            sched.submit(p, state["image"], project)
            return old(*args, **kw)

        def take(x, p=proj):
            if x.shape != state["image"].shape:
                raise RuntimeError("Unexpected SCA value layout")
            if state["check"]:
                torch.testing.assert_close(x, state["image"], rtol=0, atol=0)
            if "sample_key" in state:
                raise RuntimeError("Previous sampler did not consume its projection")
            # Native unmasked SCA only views this tensor until sampler.apply().
            state["sample_key"] = p
            return sched.pending[p][0]

        def unmasked(*args, old=deform.forward, **kw):
            if args or kw.get("key_padding_mask") is not None:
                raise RuntimeError("Expected native keyword-only, unmasked SCA call")
            return old(*args, **kw)

        stack.enter_context(patch.object(deform, "forward", unmasked))
        stack.enter_context(patch.object(proj, "forward", take))
        stack.enter_context(patch.object(tsa, "forward_selective", start))


def history_hooks(stack, head, sched, state):
    tr = head.transformer
    proj = tr.encoder.layers[0].attentions[0].value_proj
    project, get = proj.forward, head.get_bev_features
    rotate = getattr(importlib.import_module(type(tr).__module__), "rotate", None)
    labels = torch.arange(1, 40001, device="cuda", dtype=torch.float32).reshape(1, 200, 200)

    def prepare(x):
        p = project(x.reshape(40000, -1))
        bias = proj.bias if proj.bias is not None else p.new_zeros(p.shape[-1])
        # Index zero corresponds to projecting the zero-filled rotation border.
        return torch.cat((bias.reshape(1, -1), p), dim=0)

    def head_forward(*args, **kw):
        state["angle"] = kw["img_metas"][0]["can_bus"][-1]
        result = get(*args, **kw)
        if state["produce"]:
            sched.submit("history", result[0], prepare)
        return result

    def consume(x):
        if "history" not in sched.pending:
            return project(x)
        if tuple(x.shape) != (2, 40000, 256):
            raise RuntimeError("Unexpected TSA value layout")
        current = project(x[1:])
        if tr.rotate_prev_bev:
            if rotate is None:
                raise RuntimeError("Cannot locate native rotation")
            ids = rotate(labels, state["angle"], center=tr.rotate_center).reshape(-1).long()
        table = sched.take("history")
        prev = table.index_select(0, ids) if tr.rotate_prev_bev else table[1:]
        out = torch.cat((prev.unsqueeze(0), current), dim=0)
        if state["check"]:
            torch.testing.assert_close(out, project(x), rtol=1e-3, atol=1e-4)
        return out

    stack.enter_context(patch.object(head, "get_bev_features", head_forward))
    stack.enter_context(patch.object(proj, "forward", consume))


def main(a):
    kernel = build_merge()
    with patch.object(hooks, "install", install):
        w, ds, pairs, model, state, net, _ = configure()

    pair = pairs[a.scene]
    scene = pair["scene"]
    seq = sorted(
        (i for i, m in enumerate(ds.data_infos) if str(m["scene_token"]) == scene),
        key=lambda i: ds.data_infos[i]["timestamp"],
    )
    if len(seq) < a.frames + 1:
        raise ValueError("Scene too short for --frames")
    j = min(seq.index(pair["previous"]), len(seq) - a.frames - 1)
    warm, *frames = seq[j:j + a.frames + 1]
    base = w.base
    head = model.pts_bbox_head
    ids = [w.query_ids(a.seed, i * len(pairs) + a.scene, a.q) for i in range(a.frames)]
    fused = make_fused(hooks.compact, lambda h, v: kernel(h, v, state["map"]))

    def run(arm, check=False):
        base._reset_temporal_state(model)
        state.update(mode="warm", variant="row6", check=False, indices=None, cache=None,
                     pose=None, projection=None, output=None, map=None)
        w.forward(net, ds, warm, scene, w.PAIR_SEED, state)

        packets = []
        for i, idx in enumerate(frames):
            base.seed_everything(w.PAIR_SEED + i + 1)
            data = base.collate([ds[idx]], samples_per_gpu=1)
            if str(base._get_first_meta(data)["scene_token"]) != scene:
                raise RuntimeError("Scene mismatch")
            packets.append(data)

        sched = Schedule(arm, a.diag)

        def core(enc, bev_query, key, value, **kw):
            if a.mode == "sca" and arm != "A":
                state["image"] = value.permute(2, 0, 1, 3).reshape(
                    value.size(0), value.size(1), value.size(3)
                )
            return fused(enc, bev_query, key, value, **kw)

        records, snaps = [], []
        with ExitStack() as stack, torch.no_grad():
            stack.enter_context(patch.object(hooks, "compact", core))
            if arm != "A":
                attach = sca_hooks if a.mode == "sca" else history_hooks
                attach(stack, head, sched, state)
            torch.cuda.synchronize()
            wall_start = time.perf_counter()
            for i, packet in enumerate(packets):
                state.update(mode="measure", check=check, record=None, indices=ids[i],
                             map=None, produce=i + 1 < len(frames))
                sched.hits, sched.spans = 0, []
                begin = event()
                result = net(return_loss=False, rescale=True, **packet)
                end = event()
                rec = state["record"]
                expected = 0 if arm == "A" else (6 if a.mode == "sca" else int(i > 0))
                if rec is None or sched.hits != expected:
                    raise RuntimeError(f"Projection path mismatch: {sched.hits} vs {expected}")
                records.append((begin, end, rec["total"], sched.spans))
                if check:
                    snaps.append(snapshot(state, torch.as_tensor(ids[i], device="cuda")))
                del result
            if sched.pending:
                raise RuntimeError("Unconsumed projection at scene end")
            torch.cuda.synchronize()
            wall = (time.perf_counter() - wall_start) * 1000

        state.pop("image", None)
        rows = []
        for i, (begin, end, wrapper, spans) in enumerate(records):
            rows.append(dict(
                frame=frames[i],
                frame_ms=begin.elapsed_time(end),
                wrapper_ms=base.ms(wrapper),
                tail_ms=wrapper[1].elapsed_time(end),
                interval_ms=records[i-1][1].elapsed_time(end) if i else "",
                project_ms=sum(b.elapsed_time(e) for b, e, _, _ in spans) if spans else "",
                wait_ms=sum(b.elapsed_time(e) for _, _, b, e in spans) if spans else "",
                segment_wall_ms=wall,
            ))
        return rows, snaps

    arms = ("A", "B", "C")
    for arm in arms:
        _, snaps = run(arm, True)
        if arm == "A":
            ref = snaps
        else:
            err = max(compare(torch, x, y) for x, y in zip(ref, snaps))
            print(f"PASS {arm}, max_abs={err:.6g}", flush=True)
    del ref, snaps

    results = {}
    orders = list(itertools.permutations(arms))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", newline="") as f:
        writer = None
        for rep in range(a.repeats):
            for arm in orders[rep % 6]:
                rows, _ = run(arm)
                results[rep, arm] = rows
                for row in rows:
                    full = dict(mode=a.mode, scene=scene, seed=a.seed, q=a.q,
                                repeat=rep, arm=arm, **row)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=full)
                        writer.writeheader()
                    writer.writerow(full)
                f.flush()
            print(f"Measured {rep+1}/{a.repeats}", flush=True)

    for left, right in (("A", "B"), ("B", "C"), ("A", "C")):
        for key in ("wrapper_ms", "tail_ms", "interval_ms", "segment_wall_ms"):
            def score(rows):
                if key == "segment_wall_ms":
                    return rows[0][key] / len(rows)
                return median(row[key] for row in rows[1:-1])
            gains = [score(results[r, left]) - score(results[r, right])
                     for r in range(a.repeats)]
            print(f"{left}->{right} {key:17} {median(gains):+.3f} ms/frame, "
                  f"faster {sum(v > 0 for v in gains)}/{len(gains)}")

    for arm in arms:
        steady = [row["frame_ms"] for r in range(a.repeats)
                  for row in results[r, arm][1:-1]]
        print(f"{arm} interior frame latency p50={np.percentile(steady, 50):.3f} ms, "
              f"p95={np.percentile(steady, 95):.3f} ms (n={len(steady)})")
    print(a.out.resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["sca", "history"])
    p.add_argument("--scene", type=int, choices=range(3), default=0)
    p.add_argument("--q", type=int, default=256)
    p.add_argument("--seed", type=int, default=3260233994)
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--diag", action="store_true", help="Extra producer and wait events")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or not (a.frames >= 3 and a.repeats > 0 and
                              0 < a.q < 40000 and 0 <= a.seed < 2**32):
        p.error("Use a fresh --out, >=3 frames, positive repeats, valid seed and Q")
    main(a)
