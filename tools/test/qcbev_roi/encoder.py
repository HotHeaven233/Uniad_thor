"""Port the previously measured B+C+D2 implementation; scope cache to one selective call."""
import hashlib
from pathlib import Path
from functools import wraps
from torch.utils.cpp_extension import load_inline
from four_ops import section, variant, shared, cached_geometry, inner_c, outer_c
import torch


def outer(src):
    src = section(outer_c(src), "    indexes = []", "    num_cams, l, bs, embed_dims",
                  "    indexes, max_len, reference_points_rebatch, count = geom(reference_points_cam, bev_mask)\n")
    return section(src,"    count = bev_mask.sum","    slots = slots /","")


def inner(src):
    return section(inner_c(src),"    if reference_points.shape[-1] == 2:",
                   "    if torch.cuda.is_available() and value.is_cuda:",
                   "    sampling_locations = fused(reference_points, sampling_offsets, spatial_shapes)\n")


def install(model, check):
    enc = model.pts_bbox_head.transformer.encoder
    scas = [layer.attentions[1] for layer in enc.layers]
    m = scas[0].deformable_attention
    dims = (m.num_heads,m.num_levels,m.num_points,enc.num_points_in_pillar)
    if len(scas)!=6 or dims[2]%dims[3]:
        raise ValueError("Unexpected encoder configuration")
    src = "".join(f"#define THOR_D2_{k} {int(v)}\n" for k,v in zip(("NH","NL","NP","NZ"),dims))
    src += Path(__file__).with_name("coord.cu").read_text()
    fused = load_inline(name="thor_d2_"+hashlib.sha256(src.encode()).hexdigest()[:12],
        cpp_sources="torch::Tensor coords(torch::Tensor,torch::Tensor,torch::Tensor);",
        cuda_sources=src, functions=["coords"],extra_cuda_cflags=["-O3","--ftz=false","--prec-div=true"]).coords
    active = False
    cache, identity = [], []
    counts = dict(calls=0, verified=0)
    def geom(ref,mask):
        if not identity or ref is not identity[0] or mask is not identity[1]:
            cache.clear()
            identity[:] = [ref,mask]
        return cached_geometry(cache,ref,mask)
    for sca in scas:
        m = sca.deformable_attention
        if not m.batch_first or sca.num_cams!=6:
            raise ValueError("Expected batch-first six-camera attention")
        def wrap(sca, m):
            native, native_m = sca.forward,m.forward
            opt = variant(sca, outer, geom=geom)
            opt_m = variant(m, inner, shared=shared, fused=fused)
            def run(query,*args,**kwargs):
                if not active or query.shape[0]!=1 or query.dtype!=torch.float32 or not query.is_cuda:
                    return native(query,*args,**kwargs)
                reference = native(query,*args,**kwargs) if check else None
                m.forward = opt_m
                try:
                    output = opt(query,*args,**kwargs)
                finally:
                    m.forward = native_m
                if reference is not None:
                    torch.testing.assert_close(output,reference,rtol=1e-3,atol=1e-4)
                    counts["verified"] += 1
                counts["calls"] += 1
                return output
            sca.forward = run
        wrap(sca,m)

    original = enc.forward_selective
    @wraps(original)
    def selective(*args,**kw):
        nonlocal active
        active = True
        try:
            return original(*args,**kw)
        finally:
            active = False
            cache.clear()
            identity.clear()
    enc.forward_selective = selective
    return counts
