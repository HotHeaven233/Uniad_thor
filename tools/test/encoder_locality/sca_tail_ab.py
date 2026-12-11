"""Compare native six-camera sampling with six-camera prefix + one-camera tail."""
import argparse
import csv
import importlib
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from statistics import median
from unittest.mock import patch

from generate_data import configure, snapshot, compare


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=3260233994)
    p.add_argument("--queries", type=int, nargs="+", default=[4096, 16384])
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if (not 0 <= args.seed < 2**32 or args.repeats < 1
            or len(set(args.queries)) != len(args.queries)
            or any(not 0 < q < 40000 for q in args.queries)):
        p.error("Invalid seed, Q or repeat count")
    dest = args.out.resolve()
    if dest.exists():
        p.error(f"Choose a new output path: {dest}")

    w, ds, pairs, model, state, net, _ = configure()
    t = w.base.torch
    pair = pairs[0]
    layers = model.pts_bbox_head.transformer.encoder.layers
    first_sca = layers[0].attentions[1]
    scopes = {importlib.import_module(type(layer.attentions[1].deformable_attention).__module__)
              for layer in layers}
    if len(scopes) != 1:
        raise RuntimeError("Expected one SCA implementation")
    scope = scopes.pop()
    native_sample = scope.MultiScaleDeformableAttnFunction_fp32
    ids = {q: w.query_ids(args.seed, 0, q) for q in args.queries}
    events = [(t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True))
              for _ in layers]
    for a, b in events:
        a.record()
        b.record()
    t.cuda.synchronize()

    def run(q, arm, check=False):
        w.base._reset_temporal_state(model)
        state.update(mode="warm", variant="row6", check=False, tile=8,
                     indices=None, cache=None, pose=None, mark=lambda _: nullcontext())
        w.forward(net, ds, pair["previous"], pair["scene"], w.PAIR_SEED, state)
        state.update(mode="measure", indices=ids[q], check=check)

        plan = {}
        sca_calls = []
        sample_calls = []
        orig_forward = first_sca.forward

        def find_split(*a, **kw):
            counts = kw["bev_mask"].any(-1)[:, 0].sum(-1).cpu().tolist()
            order = sorted(range(len(counts)), key=counts.__getitem__)
            plan.update(cam=order[-1], cut=counts[order[-2]], width=counts[order[-1]])
            return orig_forward(*a, **kw)

        def split_sample(value, shapes, starts, loc, weights, step):
            sample_calls.append(1)
            cam, cut, width = plan["cam"], plan["cut"], plan["width"]
            if tuple(loc.shape[:2]) != (6, width):
                raise RuntimeError(f"Unexpected packed sample shape: {tuple(loc.shape)}")
            if cut == width or cut == 0:
                return native_sample.apply(value, shapes, starts, loc, weights, step)

            prefix = native_sample.apply(
                value, shapes, starts, loc[:, :cut].contiguous(),
                weights[:, :cut].contiguous(), step)
            tail = native_sample.apply(
                value[cam:cam+1], shapes, starts,
                loc[cam:cam+1, cut:].contiguous(),
                weights[cam:cam+1, cut:].contiguous(), step)

            out = prefix.new_zeros((6, width, prefix.size(-1)))
            out[:, :cut] = prefix
            out[cam:cam+1, cut:] = tail
            return out

        @contextmanager
        def sca_timer():
            i = len(sca_calls)
            sca_calls.append(1)
            a, b = events[i]
            a.record()
            try:
                yield
            finally:
                b.record()

        state["mark"] = lambda name: sca_timer() if name == "sca" else nullcontext()
        with ExitStack() as stack:
            if arm == "split":
                stack.enter_context(patch.object(first_sca, "forward", find_split))
                proxy = type("SplitSample", (), {"apply": staticmethod(split_sample)})
                stack.enter_context(patch.object(scope, "MultiScaleDeformableAttnFunction_fp32", proxy))
            e2e, _ = w.forward(net, ds, pair["measured"], pair["scene"],
                               w.PAIR_SEED + 1, state)

        if len(sca_calls) != len(layers) or (arm == "split" and len(sample_calls) != len(layers)):
            raise RuntimeError("Expected one SCA invocation per encoder layer")
        rec = state["record"]
        result = dict(
            core_ms=w.base.ms(rec["core"]),
            sca_ms=sum(a.elapsed_time(b) for a, b in events),
            wrapper_ms=w.base.ms(rec["total"]),
            e2e_ms=e2e,
            cut=plan.get("cut", ""), width=plan.get("width", ""),
            tail_camera=plan.get("cam", ""),
        )
        tensors = snapshot(state, t.as_tensor(ids[q], device="cuda")) if check else None
        state.update(check=False, projection=None, output=None, mark=lambda _: nullcontext())
        return result, tensors

    # These calls also prime both paths. Compare current output and all six caches.
    for q in args.queries:
        _, ref = run(q, "native", True)
        info, got = run(q, "split", True)
        error = compare(t, ref, got)
        print(f"PASS Q={q}  cut={info['cut']}  width={info['width']}  "
              f"tail_camera={info['tail_camera']}  max_abs_error={error:.6g}", flush=True)
        del ref, got

    rows = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", newline="") as f:
        writer = None
        for rep in range(args.repeats):
            qs = args.queries if rep % 2 == 0 else args.queries[::-1]
            for q in qs:
                arms = ("native", "split") if rep % 2 == 0 else ("split", "native")
                for arm in arms:
                    result, _ = run(q, arm)
                    row = dict(seed=args.seed, scene=pair["scene"], q=q,
                               repeat=rep, arm=arm, **result)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    rows.append(row)
                f.flush()
                print(f"Measured Q={q}, repeat {rep+1}/{args.repeats}", flush=True)

    data = {(r["q"], r["repeat"], r["arm"]): r for r in rows}
    print("\nQ      metric       native_ms  split_ms   paired_gain_ms  speedup  faster")
    for q in sorted(args.queries):
        for key in ("sca_ms", "core_ms", "wrapper_ms", "e2e_ms"):
            x = [data[q,i,"native"][key] for i in range(args.repeats)]
            y = [data[q,i,"split"][key] for i in range(args.repeats)]
            gains = [a-b for a,b in zip(x,y)]
            speed = median(a/b for a,b in zip(x,y))
            print(f"{q:<6} {key:<11} {median(x):9.3f} {median(y):9.3f} "
                  f"{median(gains):+15.3f} {speed:7.3f}x "
                  f"{sum(v > 0 for v in gains)}/{len(gains)}")
    print(f"\nCSV: {dest}")


if __name__ == "__main__":
    main()
