import argparse
import csv
import importlib
import itertools
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load
import sca_footprint as fp


def experiment(model, forward):
    rows = []
    scas = [layer.attentions[1]
            for layer in model.pts_bbox_head.transformer.encoder.layers]

    def wrap(sca, lid):
        native = sca.forward
        scope = importlib.import_module(type(sca.deformable_attention).__module__)
        original = scope.MultiScaleDeformableAttnFunction_fp32.apply

        def sample(v, hw, start, xy, wt, step):
            v, hw, start, xy, wt = [t.contiguous() for t in (v, hw, start, xy, wt)]
            batch, size, heads, channels = v.shape
            shapes = hw.tolist()
            offsets = [0]
            for h, w in shapes:
                offsets.append(offsets[-1] + h*w)

            if not (len(shapes) == 4 and shapes[-1] == [15, 25]
                    and offsets[-1] == size and offsets[:-1] == start.tolist()
                    and channels == 32 and xy.ndim == 6 and xy.size(0) == batch
                    and xy.size(1) > 0 and xy.shape[2:4] == (heads, 4)
                    and xy.size(-1) == 2 and xy.shape[:-1] == wt.shape
                    and v.is_cuda and all(t.device == v.device for t in (xy, wt, hw, start))
                    and v.dtype == xy.dtype == wt.dtype == torch.float32
                    and hw.dtype == start.dtype == torch.int64):
                raise ValueError(f"Unsupported sampler layout: {v.shape}, {xy.shape}, {shapes}")

            ops = {
                "A": lambda: original(v, hw, start, xy, wt, step),
                "B": lambda: ext.run(v, xy, wt, hw, start, False),
                "C": lambda: ext.run(v, xy, wt, hw, start, True),
            }
            ref = ops["A"]()
            for tag in ("B", "C"):
                torch.testing.assert_close(ops[tag](), ref, atol=1e-4, rtol=1e-3)
            for op in ops.values():
                op()

            orders = list(itertools.permutations("ABC"))
            for r in range(args.repeats):
                for tag in orders[(r+lid) % len(orders)]:
                    tick = torch.cuda.Event(enable_timing=True)
                    tock = torch.cuda.Event(enable_timing=True)
                    tick.record()
                    for _ in range(args.inner):
                        result = ops[tag]()
                    tock.record()
                    tock.synchronize()
                    rows.append(dict(layer=lid, repeat=r, arm=tag,
                                     sampler_ms=tick.elapsed_time(tock)/args.inner))
                    del result
            return ref

        def run(*a, **kw):
            tap = type("Tap", (), {"apply": staticmethod(sample)})
            with patch.object(scope, "MultiScaleDeformableAttnFunction_fp32", tap):
                return native(*a, **kw)
        return run

    with ExitStack() as stack:
        for lid, sca in enumerate(scas):
            stack.enter_context(patch.object(sca, "forward", wrap(sca, lid)))
        _, token = forward()

    if len(rows) != len(scas)*args.repeats*3:
        raise RuntimeError("Unexpected number of measured sampler calls")
    return token, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--q", type=int, nargs="+", default=[4096, 16384])
    p.add_argument("--seed", type=int, default=3260233994)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--inner", type=int, default=3)
    args = p.parse_args()
    if args.inner < 1 or args.repeats < 1:
        p.error("repeats and inner must be positive")
    args.frames, args.masks = 1, None

    ext = load(name="thor_sca_l3_pilot_v1",
               sources=[str(Path(__file__).with_name("sca_l3.cu").resolve())],
               extra_cuda_cflags=["-O3"])

    with patch.object(fp, "capture", experiment):
        fp.collect(args)

    sums = defaultdict(float)
    with args.out.open(newline="") as f:
        for row in csv.DictReader(f):
            sums[int(row["q"]), int(row["repeat"]), row["arm"]] += float(row["sampler_ms"])

    for q in sorted(set(args.q)):
        for tag in "ABC":
            times = [sums[q, i, tag] for i in range(args.repeats)]
            print(f"Q={q:5d} {tag} six-layer sampler={median(times):.3f} ms")
        for left, right in (("A","B"), ("B","C"), ("A","C")):
            delta = [sums[q,i,left] - sums[q,i,right] for i in range(args.repeats)]
            print(f"Q={q:5d} {left}->{right} gain={median(delta):+.3f} ms "
                  f"faster={sum(x > 0 for x in delta)}/{len(delta)}")
