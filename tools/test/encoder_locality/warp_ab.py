import argparse
import csv
import itertools
import sys
from pathlib import Path
from statistics import median
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

from generate_data import configure, snapshot, compare


class Warp:
    def __init__(self, native):
        self.native = native
        # Capture the grid produced by the original implementation on its
        # first real sampling call, preserving its pose math and rounding.
        scope = dict(native.__globals__)
        self.F = scope["F"]
        scope["F"] = SimpleNamespace(grid_sample=self.first_sample)
        self.capture_grid = FunctionType(
            native.__code__, scope, native.__name__, native.__defaults__
        )
        self.start("native7")

    def start(self, arm):
        self.arm = arm
        self.calls = 0
        self.grid = self.first = self.result = None

    def first_sample(self, image, grid, **kwargs):
        self.grid = grid
        return self.F.grid_sample(image, grid, **kwargs)

    def __call__(self, x, rp, tp, rc, tc, h, w, pc, padding_mode="border"):
        self.calls += 1
        args = (x, rp, tp, rc, tc, h, w, pc)

        if self.arm == "native7":
            return self.native(*args, padding_mode=padding_mode)

        if self.calls == 1:
            self.first = x
            fn = self.capture_grid if self.arm == "shared6" else self.native
            self.result = fn(*args, padding_mode=padding_mode)
            return self.result

        if self.calls == 7:
            if x is not self.first:
                raise RuntimeError("Expected the same final-layer cache on calls 1 and 7")
            return self.result

        if self.arm == "dedup6":
            return self.native(*args, padding_mode=padding_mode)

        if x.ndim != 3 or x.shape[:2] != (1, h*w):
            raise RuntimeError(f"Unexpected cache layout: {x.shape}")
        image = x.transpose(1, 2).reshape(1, x.size(2), h, w).float()
        out = self.F.grid_sample(
            image, self.grid, mode="nearest",
            padding_mode=padding_mode, align_corners=False
        )
        return out.flatten(2).transpose(1, 2).contiguous(), self.result[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=3260233994)
    p.add_argument("--q", type=int, default=256)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not 0 < a.q < 40000 or a.repeats < 1 or not 0 <= a.seed < 2**32:
        p.error("Invalid Q, repeats or seed")
    out = a.out.resolve()
    if out.exists():
        p.error("Use a new output path")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "encoder_cost"))
    import hooks
    original_install = hooks.install

    def attach(model, ae, native):
        warp = Warp(native)
        state = original_install(model, ae, warp)
        state["warp_test"] = warp
        return state

    with patch.object(hooks, "install", attach):
        w, ds, pairs, model, state, net, _ = configure()

    torch = w.base.torch
    warp = state["warp_test"]
    pair = pairs[0]
    arms = ("native7", "dedup6", "shared6")
    ids = [w.query_ids(a.seed, i, a.q) for i in (0, len(pairs))]

    def start():
        warp.start("native7")
        w.base._reset_temporal_state(model)
        state.update(mode="warm", variant="row6", check=False, cache=None,
                     pose=None, indices=None, projection=None, output=None)
        w.forward(net, ds, pair["previous"], pair["scene"], w.PAIR_SEED, state)

    def step(arm, stage=0, check=False):
        warp.start(arm)  # Recompute for every new frame and pose.
        state.update(mode="measure", check=check, indices=ids[stage])
        frame = pair[("measured", "following")[stage]]
        wall, _ = w.forward(net, ds, frame, pair["scene"], w.PAIR_SEED+1+stage, state)
        if warp.calls != 7:
            raise RuntimeError(f"Expected seven source calls, got {warp.calls}")
        if check:
            return snapshot(state, torch.as_tensor(ids[stage], device="cuda"))
        rec = state["record"]
        return dict(warp_ms=w.base.ms(rec["warp"]), wrapper_ms=w.base.ms(rec["total"]),
                    core_ms=w.base.ms(rec["core"]), e2e_ms=wall)

    # Check both the current frame and the next frame consuming its caches.
    for arm in arms:
        start()
        observed = [step(arm, i, True) for i in (0, 1)]
        if arm == "native7":
            ref = observed
        else:
            err = max(compare(torch, x, y) for x, y in zip(ref, observed))
            print(f"PASS {arm}, current + following frame, max_abs={err:.6g}", flush=True)
    del ref, observed

    orders = list(itertools.permutations(arms))
    rows = {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="") as f:
        writer = None
        for r in range(a.repeats):
            for arm in orders[r % len(orders)]:
                start()
                vals = step(arm)
                rows[r, arm] = vals
                row = dict(seed=a.seed, q=a.q, scene=pair["scene"], frame=pair["measured"],
                           repeat=r, arm=arm, **vals)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
            print(f"Measured {r+1}/{a.repeats}", flush=True)

    for left, right in (("native7","dedup6"), ("dedup6","shared6"), ("native7","shared6")):
        for key in ("warp_ms", "wrapper_ms", "core_ms", "e2e_ms"):
            gains = [rows[r,left][key] - rows[r,right][key] for r in range(a.repeats)]
            print(f"{left:7} -> {right:7}  {key:10}  gain={median(gains):+8.3f} ms"
                  f"  faster={sum(g > 0 for g in gains)}/{len(gains)}")
    print(out)


if __name__ == "__main__":
    main()
