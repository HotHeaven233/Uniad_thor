"""Profile the six SCA layers during an actual UniAD row6 forward."""
import argparse
import csv
import importlib
import random
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

from generate_data import configure


NAMES = (
    "deform",
    "value_proj",
    "sampling_offsets",
    "attention_weights",
    "sample_call",
)


def measure_sca(encoder, torch, forward):
    scas = [layer.attentions[1] for layer in encoder.layers]
    events = {
        name: [
            (torch.cuda.Event(enable_timing=True),
             torch.cuda.Event(enable_timing=True))
            for _ in scas
        ]
        for name in NAMES
    }
    # Materialize timing events before the measured forward.
    for pairs in events.values():
        for begin, end in pairs:
            begin.record()
            end.record()
    torch.cuda.synchronize()

    calls = {name: 0 for name in NAMES}
    masks = []
    packed_shapes = []

    def timed(fn, name):
        def wrapped(*args, **kwargs):
            if name == "deform":
                packed_shapes.append(tuple(kwargs["query"].shape[:2]))
            i = calls[name]
            if i >= len(scas):
                raise RuntimeError(f"Too many {name} calls in one forward")
            calls[name] += 1
            begin, end = events[name][i]
            begin.record()
            result = fn(*args, **kwargs)
            end.record()
            return result
        return wrapped

    with ExitStack() as stack:
        # All six encoder layers use the same per-frame visibility mask.
        native_sca = scas[0].forward

        def keep_mask(*args, **kwargs):
            masks.append(kwargs["bev_mask"].detach())
            return native_sca(*args, **kwargs)

        stack.enter_context(patch.object(scas[0], "forward", keep_mask))

        scopes = set()
        for sca in scas:
            deform = sca.deformable_attention
            scopes.add(importlib.import_module(type(deform).__module__))
            stack.enter_context(
                patch.object(deform, "forward", timed(deform.forward, "deform"))
            )
            for name in ("value_proj", "sampling_offsets", "attention_weights"):
                op = getattr(deform, name)
                stack.enter_context(patch.object(op, "forward", timed(op.forward, name)))

        # Wrap SCA's reference to the sampling function. TSA keeps its own reference.
        for scope in scopes:
            native = scope.MultiScaleDeformableAttnFunction_fp32
            proxy = type("TimedSample", (), {
                "apply": staticmethod(timed(native.apply, "sample_call"))
            })
            stack.enter_context(
                patch.object(scope, "MultiScaleDeformableAttnFunction_fp32", proxy)
            )

        forward()

    torch.cuda.synchronize()
    if len(masks) != 1 or any(n != len(scas) for n in calls.values()):
        raise RuntimeError(f"Unexpected SCA call counts: {calls}, masks={len(masks)}")

    counts = masks[0].any(-1)[:, 0, :].sum(-1).cpu().tolist()
    visible = sum(counts)
    slots = len(counts) * max(counts)
    if slots == 0 or any(s != (len(counts), max(counts)) for s in packed_shapes):
        raise RuntimeError(f"Visibility/packing mismatch: {counts}, {packed_shapes}")

    result = {
        name + "_ms": sum(begin.elapsed_time(end) for begin, end in events[name])
        for name in NAMES
    }
    result.update(
        visible_pairs=visible,
        packed_slots=slots,
        padding_pct=100.0 * (slots - visible) / slots,
        per_camera=",".join(map(str, counts)),
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=3260233994)
    parser.add_argument("--queries", type=int, nargs="+", default=[256, 4096, 16384])
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32 or args.repeats < 1:
        parser.error("Invalid seed or repeat count")
    if len(set(args.queries)) != len(args.queries) or any(
        not 0 < q < 40000 for q in args.queries
    ):
        parser.error("Use distinct selective query counts between 1 and 39999")

    out = args.out.resolve()
    if out.exists():
        parser.error(f"Output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    w, ds, pairs, model, state, net, _ = configure()
    pair = pairs[0]
    encoder = model.pts_bbox_head.transformer.encoder
    ids = {q: w.query_ids(args.seed, 0, q) for q in args.queries}

    def history_frame():
        w.base._reset_temporal_state(model)
        state.update(mode="warm", variant="row6", check=False,
                     indices=None, cache=None, pose=None)
        w.forward(net, ds, pair["previous"], pair["scene"], w.PAIR_SEED, state)

    def current_frame(q):
        state.update(mode="measure", indices=ids[q])
        w.forward(net, ds, pair["measured"], pair["scene"], w.PAIR_SEED + 1, state)

    print(f"Profiling row6 on scene {pair['scene']}, frame {pair['measured']}", flush=True)
    for q in args.queries:
        history_frame()
        current_frame(q)

    rows = []
    with out.open("x", newline="") as f:
        writer = None
        for rep in range(args.repeats):
            order = args.queries.copy()
            random.Random(f"sca/{args.seed}/{rep}").shuffle(order)
            for q in order:
                history_frame()
                result = measure_sca(encoder, w.base.torch, lambda: current_frame(q))
                row = dict(seed=args.seed, scene=pair["scene"], frame=pair["measured"],
                           repeat=rep, q=q, **result)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                rows.append(row)
                print(f"[{len(rows)}/{args.repeats * len(order)}] "
                      f"Q={q} deform={row['deform_ms']:.3f} ms", flush=True)

    keys = [name + "_ms" for name in NAMES] + ["padding_pct"]
    print("\nQ\t" + "\t".join(keys))
    for q in sorted(args.queries):
        subset = [r for r in rows if r["q"] == q]
        print(q, *(f"{median(r[k] for r in subset):.3f}" for k in keys), sep="\t")
    print(f"\nCSV: {out}")


if __name__ == "__main__":
    main()
