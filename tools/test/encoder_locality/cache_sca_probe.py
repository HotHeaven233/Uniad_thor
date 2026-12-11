import argparse
import csv
import importlib
import inspect
import sys
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
from generate_data import configure, snapshot, compare
from warp_ab import Warp


def build_merge():
    from torch.utils.cpp_extension import load_inline

    cu = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

__global__ void fill_rows(const float* history, const float* active,
                          const int* source, float* out, int channels,
                          long hs, long hc, long as_, long ac) {
    int row = blockIdx.x;
    int src = source[row];
    for (int c = threadIdx.x; c < channels; c += blockDim.x) {
        out[(long)row * channels + c] = src >= 0
            ? history[(long)src * hs + c * hc]
            : active[(long)(-1 - src) * as_ + c * ac];
    }
}

torch::Tensor merge_rows(torch::Tensor h, torch::Tensor a, torch::Tensor m) {
    TORCH_CHECK(h.is_cuda() && h.device()==a.device() && h.device()==m.device());
    TORCH_CHECK(h.scalar_type()==at::kFloat && a.scalar_type()==at::kFloat &&
                m.scalar_type()==at::kInt && m.is_contiguous());
    TORCH_CHECK(h.dim()==3 && a.dim()==3 && h.size(0)==1 && a.size(0)==1 &&
                h.size(1)==m.numel() && h.size(2)==a.size(2));
    c10::cuda::CUDAGuard guard(h.device());
    auto out = torch::empty(h.sizes(), h.options());
    fill_rows<<<m.numel(), 256, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        h.data_ptr<float>(), a.data_ptr<float>(), m.data_ptr<int>(),
        out.data_ptr<float>(), h.size(2), h.stride(1), h.stride(2),
        a.stride(1), a.stride(2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""
    ext = load_inline(
        name="thor_merge_rows_v1",
        cpp_sources="torch::Tensor merge_rows(torch::Tensor,torch::Tensor,torch::Tensor);",
        cuda_sources=cu, functions=["merge_rows"], extra_cuda_cflags=["-O3"],
    )
    return ext.merge_rows


def make_fused(compact, merge):
    # Reuse the installed B forward. Change only its per-layer cache writeback.
    src = inspect.getsource(compact)
    old = ("full = history.to(dtype=dtype, copy=True, memory_format=torch.contiguous_format)\n"
           "            full.index_copy_(1, ids, active)")
    if src.count(old) != 1:
        raise RuntimeError("Unexpected optimized.compact version; cache-write block differs")
    ns = dict(compact.__globals__, write_cache=merge)
    exec(compile(src.replace(old, "full = write_cache(history, active)"),
                 "<fused_compact>", "exec"), ns)
    return ns["compact"]


def coverage_rows(loc, shapes, counts, tile):
    # loc layout: camera, padded query, head, level, sampling point, xy.
    for cam, nq in enumerate(counts):
        for lev, (h, w) in enumerate(shapes):
            xy = loc[cam, :nq, :, lev].reshape(-1, 2)
            xy = xy * np.array([w, h], np.float32) - np.float32(0.5)
            x, y = xy.T
            keep = (x > -1) & (x < w) & (y > -1) & (y < h)
            x, y = x[keep], y[keep]
            u, v = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)

            pixels = np.zeros((h, w), bool)
            for dx in (0, 1):
                for dy in (0, 1):
                    xx, yy = u + dx, v + dy
                    ok = ((xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
                          & (np.abs(x-xx) < 1) & (np.abs(y-yy) < 1))
                    pixels[yy[ok], xx[ok]] = True

            yy, xx = np.nonzero(pixels)
            cols = (w + tile - 1) // tile
            blocks = np.unique((yy // tile) * cols + xx // tile)
            by, bx = np.divmod(blocks, cols)
            covered = np.sum(np.minimum(tile, h-by*tile) * np.minimum(tile, w-bx*tile))
            yield dict(camera=cam, level=lev, h=int(h), w=int(w), visible=int(nq),
                       total=int(h*w), pixels=len(yy), block_pixels=int(covered))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["cache", "coverage"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=3260233994)
    p.add_argument("--q", type=int, default=256)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--scene", type=int, choices=[0, 1, 2], default=0)
    a = p.parse_args()
    if not 0 < a.q < 40000 or a.repeats < 1 or not 0 <= a.seed < 2**32:
        p.error("Invalid seed, Q or repeats")
    out = a.out.resolve()
    if out.exists():
        p.error("Choose a fresh --out")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "encoder_cost"))
    import hooks
    import torch
    native_install = hooks.install
    kernel = build_merge() if a.mode == "cache" else None

    def attach(model, ae, native):
        baseline = Warp(native)

        def warp(x, *args, **kw):
            if state["arm"] == "shared6":
                return baseline(x, *args, **kw)

            if state["map"] is None:
                # Native nearest/border sampling of cell IDs preserves its
                # exact source selection, including at boundaries.
                src = native(labels, *args, **kw)[0].reshape(-1).int()
                ids = state["device_ids"]
                src.index_copy_(0, ids, -1 - torch.arange(
                    ids.numel(), device=x.device, dtype=torch.int32))
                state["map"] = src

            # The fused writeback reads the original per-layer history.
            return x, None

        state = native_install(model, ae, warp)
        state["baseline"] = baseline
        return state

    with patch.object(hooks, "install", attach):
        w, ds, pairs, model, state, net, _ = configure()

    pair = pairs[a.scene]
    labels = torch.arange(40000, device="cuda", dtype=torch.float32).reshape(1, -1, 1)
    ids = [w.query_ids(a.seed, i, a.q) for i in (a.scene, a.scene + len(pairs))]
    compact = hooks.compact
    fused = make_fused(compact, lambda h,v: kernel(h,v,state["map"])) if kernel else None

    def start():
        w.base._reset_temporal_state(model)
        state.update(mode="warm", variant="row6", check=False, cache=None, pose=None,
                     arm="shared6", indices=None, output=None, projection=None)
        w.forward(net, ds, pair["previous"], pair["scene"], w.PAIR_SEED+3*a.scene, state)

    def step(arm, i=0, check=False):
        state["baseline"].start("shared6")
        state.update(mode="measure", indices=ids[i], arm=arm, check=check, map=None)
        with patch.object(hooks, "compact", compact if arm == "shared6" else fused):
            wall, _ = w.forward(net, ds, pair[("measured", "following")[i]], pair["scene"],
                                w.PAIR_SEED+3*a.scene+i+1, state)
        if check:
            return snapshot(state, torch.as_tensor(ids[i], device="cuda"))
        r = state["record"]
        return dict(wrapper=w.base.ms(r["total"]), core=w.base.ms(r["core"]), e2e=wall)

    out.parent.mkdir(parents=True, exist_ok=True)
    common = dict(scene=pair["scene"], seed=a.seed, q=a.q)

    if a.mode == "cache":
        arms = ("shared6", "fused")
        for arm in arms:
            start()
            obs = [step(arm, i, True) for i in (0, 1)]
            if arm == "shared6":
                ref = obs
            else:
                err = max(compare(torch, x, y) for x,y in zip(ref, obs))
                print("PASS current + following frame; max_abs =", err, flush=True)
        del obs, ref

        rows = {}
        with out.open("x", newline="") as f:
            writer = None
            for r in range(a.repeats):
                for arm in (arms if r % 2 == 0 else arms[::-1]):
                    start()
                    val = step(arm)
                    rows[r, arm] = val
                    row = dict(common, frame=pair["measured"], repeat=r, arm=arm, **val)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()

            for k in ("wrapper", "core", "e2e"):
                gains = [rows[r,"shared6"][k] - rows[r,"fused"][k]
                         for r in range(a.repeats)]
                print(f"{k}: paired gain {median(gains):+.3f} ms, "
                      f"faster {sum(x > 0 for x in gains)}/{len(gains)}")
    else:
        layers = model.pts_bbox_head.transformer.encoder.layers
        sca = layers[0].attentions[1]
        scope = importlib.import_module(type(sca.deformable_attention).__module__)
        original = scope.MultiScaleDeformableAttnFunction_fp32
        start()
        with out.open("x", newline="") as f:
            writer = None
            for i in (0, 1):
                masks, inputs = [], []
                native = sca.forward

                def see(*args, **kw):
                    masks.append(kw["bev_mask"].detach())
                    return native(*args, **kw)

                def sample(v, sh, st, loc, weights, stride):
                    inputs.append((sh.detach(), loc.detach()))
                    return original.apply(v, sh, st, loc, weights, stride)

                proxy = type("Tap", (), {"apply": staticmethod(sample)})
                with ExitStack() as stack:
                    stack.enter_context(patch.object(sca, "forward", see))
                    stack.enter_context(patch.object(
                        scope, "MultiScaleDeformableAttnFunction_fp32", proxy))
                    step("shared6", i)

                if len(masks) != 1 or len(inputs) != len(layers):
                    raise RuntimeError("SCA capture mismatch")
                counts = masks[0].any(-1)[:,0].sum(-1).cpu().tolist()
                totals = np.zeros(3, dtype=np.int64)
                for lid, (sh, loc) in enumerate(inputs):
                    if tuple(loc.shape[:2]) != (len(counts), max(counts)):
                        raise RuntimeError("Camera packing mismatch")
                    for stats in coverage_rows(loc.float().cpu().numpy(),
                                               sh.cpu().tolist(), counts, 8):
                        row = dict(common, frame=pair[("measured","following")[i]],
                                   layer=lid, **stats)
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=row)
                            writer.writeheader()
                        writer.writerow(row)
                        totals += [stats["total"], stats["pixels"], stats["block_pixels"]]
                print(f"frame {i}: pixel {totals[1]/totals[0]:.1%}, "
                      f"8x8 block {totals[2]/totals[0]:.1%}", flush=True)
                del inputs, masks
    print(out)


if __name__ == "__main__":
    main()
