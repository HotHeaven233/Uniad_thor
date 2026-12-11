import inspect
import textwrap
from types import MethodType

import torch


def cached_geometry(cache, refs, mask):
    if not cache:
        ids = [m[0].sum(-1).nonzero().squeeze(-1) for m in mask]
        width = max(map(len, ids))
        packed = refs.new_zeros((1, len(ids), width, refs.size(3), 2))
        for cam, rows in enumerate(ids):
            packed[0, cam, :len(rows)] = refs[cam, 0, rows]
        count = (mask.sum(-1) > 0).permute(1, 2, 0).sum(-1).clamp(min=1.0)
        cache.append((ids, width, packed, count))
    return cache[0]


def shared(m, query, rows, width):
    q = query.size(1)
    h, l, p = m.num_heads, m.num_levels, m.num_points

    # One zero query reproduces the two projections' biases on padded rows.
    x = torch.cat((query[0], query.new_zeros((1, query.size(-1)))), dim=0)
    offsets = m.sampling_offsets(x).view(q+1, h, l, p, 2)
    weights = m.attention_weights(x).view(q+1, h, l*p).softmax(-1).view(q+1, h, l, p)

    index = torch.full((len(rows), width), q, dtype=torch.long, device=x.device)
    for cam, ids in enumerate(rows):
        index[cam, :len(ids)] = ids
    return offsets[index], weights[index]


def section(src, first, following, replacement):
    if src.count(first) != 1:
        raise RuntimeError(f"Unexpected native forward at {first!r}")
    left = src.index(first)
    right = src.index(following, left + len(first))
    return src[:left] + replacement + src[right:]


def once(src, old, new):
    if src.count(old) != 1:
        raise RuntimeError(f"Unexpected native forward at {old!r}")
    return src.replace(old, new, 1)


def variant(mod, edit, **extra):
    fn = inspect.unwrap(type(mod).forward)
    src = edit(textwrap.dedent(inspect.getsource(fn)))
    ns = {**fn.__globals__, **extra}
    exec(compile(src, f"<SCA {edit.__name__}>", "exec"), ns)
    return MethodType(ns["forward"], mod)


def outer_b(src):
    src = section(src, "    indexes = []", "    num_cams, l, bs, embed_dims", """
    indexes, max_len, reference_points_rebatch, count = cached_geometry(
        frame_cache, reference_points_cam, bev_mask)
    queries_rebatch = query.new_zeros([bs, self.num_cams, max_len, self.embed_dims])
    for i, rows in enumerate(indexes):
        queries_rebatch[0, i, :len(rows)] = query[0, rows]

""")
    return section(src, "    count = bev_mask.sum", "    slots = slots /", "")


def outer_c(src):
    src = section(src, "    queries_rebatch = query.new_zeros",
                  "    reference_points_rebatch =", "")
    src = once(src,
        "queries_rebatch[j, i, :len(index_query_per_img)] = query[j, index_query_per_img]",
        "pass")
    return once(src,
        "query=queries_rebatch.view(bs*self.num_cams, max_len, self.embed_dims)",
        "query=query, camera_rows=indexes")


def inner_c(src):
    src = once(src, "bs, num_query, _ = query.shape",
               "bs, num_query = reference_points.shape[:2]")
    return section(src, "    sampling_offsets = self.sampling_offsets(query)",
                   "    if reference_points.shape[-1] == 2:", """
    sampling_offsets, attention_weights = shared(
        self, query, kwargs["camera_rows"], num_query)

""")


def inner_d(src):
    # Keep the native value projection, offset projection, weights and softmax.
    return section(src, "    if reference_points.shape[-1] == 2:",
                   "    return output", """
    output = fused(value, spatial_shapes, level_start_index, reference_points,
                   sampling_offsets, attention_weights, self.im2col_step)
""")


def make_methods(scas, fused, cache):
    methods = {arm: [] for arm in "ABCD"}
    for sca in scas:
        m = sca.deformable_attention
        if not m.batch_first or sca.num_cams != 6:
            raise ValueError("Expected batch-first six-camera SCA")
        methods["B"].append((sca, variant(sca, outer_b,
            cached_geometry=cached_geometry, frame_cache=cache)))
        methods["C"].extend([
            (sca, variant(sca, outer_c)),
            (m, variant(m, inner_c, shared=shared)),
        ])
        methods["D"].append((m, variant(m, inner_d, fused=fused)))
    return methods
