import argparse
import ast
import importlib
import inspect
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import sca_hybrid_ab as old
from tail_kernel import build


def bits(x, y, label):
    if x.dtype != y.dtype or x.shape != y.shape or not torch.equal(
        x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)
    ):
        raise AssertionError(f"Bitwise mismatch: {label}")


def compare(t, ref, got):
    for k in ref:
        bits(ref[k], got[k], k)
    return 0.


class Probe:
    def __init__(self, ext):
        self.ext = ext

    def call(self, arm, k, sca, native, args, kw, check, diag):
        mask = kw["bev_mask"]
        if k == 0:
            self.spans = []
            self.mask = mask
            self.counts = (mask[:, 0].any(-1).sum(-1).contiguous()
                           if arm == "C" or check else None)
        if check and not torch.equal(mask, self.mask):
            raise ValueError("Visibility changed between encoder layers")

        m = sca.deformable_attention
        scope = importlib.import_module(type(m).__module__)
        original = scope.MultiScaleDeformableAttnFunction_fp32.apply
        hits = []

        def sample(v, sh, st, loc, wt, step):
            if int(step) < v.size(0):
                raise ValueError("This pilot requires a single im2col chunk")
            begin = old.event() if diag else None
            if arm == "A":
                out = original(v, sh, st, loc, wt, step)
            else:
                cnt = self.counts if arm == "C" else st
                out = self.ext.run(v, sh, st, loc, wt, cnt, arm == "C")
            if diag:
                self.spans.append((begin, old.event()))

            if check:
                valid = torch.arange(loc.size(1), device=v.device)[None, :] < self.counts[:, None]
                if loc.size(1) != int(self.counts.max()) or loc.size(0) != len(self.counts):
                    raise ValueError("Unexpected camera packing")
                if arm != "A":
                    ref = original(v, sh, st, loc, wt, step)
                    if arm == "B":
                        bits(out, ref, "A/B all sampler rows")
                    else:
                        bits(out[valid], ref[valid], "A/C valid sampler rows")
                        # If downstream accidentally uses a padded row, validation will expose it.
                        out[~valid] = float("nan")
                if k == 0 and arm == "C":
                    print("valid rows:", self.counts.tolist(),
                          "packed width:", loc.size(1), flush=True)
            hits.append(1)
            return out

        with ExitStack() as stack:
            if check:
                deform = m.forward

                def inspect_pack(*pos, **opts):
                    packed = opts["query"]
                    reference = opts["reference_points"]
                    q = args[0] if args else kw["query"]
                    if kw.get("query_pos") is not None:
                        q = q + kw["query_pos"]
                    for cam, vis in enumerate(mask[:, 0].any(-1)):
                        ids = vis.nonzero(as_tuple=True)[0]
                        bits(packed[cam, :len(ids)], q[0, ids], "packed query prefix")
                        bits(reference[cam, :len(ids)], kw["reference_points_cam"][cam, 0, ids],
                             "packed reference prefix")
                    return deform(*pos, **opts)

                stack.enter_context(patch.object(m, "forward", inspect_pack))
            tap = type("Tap", (), {"apply": staticmethod(sample)})
            stack.enter_context(patch.object(scope, "MultiScaleDeformableAttnFunction_fp32", tap))
            result = native(*args, **kw)
        if len(hits) != 1:
            raise RuntimeError(f"Expected one sampler call, got {len(hits)}")
        return result

    def sampler_ms(self):
        return sum(a.elapsed_time(b) for a, b in self.spans)


def adapt(src):
    tree = ast.parse(src)
    fun = next(n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and n.name == "spatial")
    routes = [
        n for n in fun.body if isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
        and isinstance(n.test.left, ast.Name) and n.test.left.id == "arm" and n.orelse
    ]
    if len(routes) != 1:
        raise RuntimeError("Unexpected sca_hybrid_ab.py routing")
    fun.body[fun.body.index(routes[0])] = ast.parse(
        "y=probe.call(arm,k,sca,native,args,kw,check,diag)"
    ).body[0]

    ret = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
               and any(t.arg == "sca_ms" for t in n.keywords))
    ret.keywords.append(ast.keyword(
        arg="sampler_ms",
        value=ast.parse('probe.sampler_ms() if diag else ""', mode="eval").body
    ))

    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            n.value = {"native":"A", "post":"B", "mixed":"C"}.get(n.value, n.value)
            if "->mixed" in n.value:
                n.value = n.value.replace("->mixed", "->C")
        if isinstance(n, ast.List) and len(n.elts) == 1 and getattr(n.elts[0], "value", None) == "sca_ms":
            n.elts.insert(0, ast.Constant("sampler_ms"))
    return compile(ast.fix_missing_locations(tree), "<tail-pilot>", "exec")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--q", type=int, default=16384)
    p.add_argument("--scene", type=int, choices=range(3), default=0)
    p.add_argument("--seed", type=int, default=3260233994)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=6)
    a = p.parse_args()
    if not 0 < a.q < 40000 or not 0 <= a.seed < 2**32 or a.repeats < 1:
        p.error("Invalid benchmark arguments")
    code = adapt(inspect.getsource(old.main))
    ext = build(a.out.parent/"mmcv_source")
    ns = dict(vars(old), build=lambda: ext, probe=Probe(ext), compare=compare)
    exec(code, ns)
    ns["main"](a)
