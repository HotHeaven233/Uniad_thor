"""Inference-only selective BEV encoder for the Thor FP32, batch-one experiment."""
import torch


def camera_plan(refs, mask):
    visible = mask.any(-1)[:, 0]
    indices = [v.nonzero(as_tuple=True)[0] for v in visible]
    width = max(map(len, indices))
    cams, _, _, depth, _ = refs.shape
    packed = refs.new_zeros((cams, width, depth, 2))
    for cam, ids in enumerate(indices):
        packed[cam, :len(ids)] = refs[cam, 0].index_select(0, ids)
    counts = visible.sum(0).clamp_min(1).to(refs.dtype)
    return indices, packed, counts


def spatial_cached(module, query, key, value, plan, spatial_shapes, level_start_index):
    indices, refs, counts = plan
    cams, width = refs.shape[:2]
    slots = torch.zeros_like(query)
    if width:
        packed = query.new_zeros((cams, width, query.size(-1)))
        for cam, ids in enumerate(indices):
            packed[cam, :len(ids)] = query[0].index_select(0, ids)
        # Batch one: native SCA's permute/reshape exposes precisely these views.
        updates = module.deformable_attention(query=packed, key=key[:, :, 0, :],
                    value=value[:, :, 0, :], reference_points=refs,
                    spatial_shapes=spatial_shapes, level_start_index=level_start_index)
        for cam, ids in enumerate(indices):
            slots[0, ids] += updates[cam, :len(ids)]
    return module.dropout(module.output_proj(slots / counts[None, :, None])) + query


def compact(enc, bev_query, key, value, *, ids, variant, historical, mark,
            bev_h, bev_w, bev_pos, spatial_shapes, level_start_index,
            prev_bev, shift, img_metas, **kwargs):
    # Warm and full-grid frames are routed through the reference code by the driver.
    n, bs, channels = bev_query.shape
    if bs != 1 or not 0 < len(ids) < n or len(historical) != len(enc.layers):
        raise ValueError('Expected a positive selective workload, batch one, and per-layer history')
    device, dtype = bev_query.device, bev_query.dtype
    opts = dict(bs=bs, device=device, dtype=dtype)
    with mark('geometry'):
        grid = enc.get_reference_points(bev_h, bev_w, enc.pc_range[5]-enc.pc_range[2],
                                        enc.num_points_in_pillar, dim='3d', **opts)
        refs3 = grid.index_select(2, ids)
        if variant in ('D', 'W'):
            cams, mask = enc.point_sampling(refs3, enc.pc_range, img_metas)
        else:
            cams, mask = enc.point_sampling(grid, enc.pc_range, img_metas)
            cams, mask = cams.index_select(2, ids), mask.index_select(2, ids)
        ref2 = enc.get_reference_points(bev_h, bev_w, dim='2d', **opts).index_select(1, ids)
        shifted = ref2 + shift[:, None, None, :]
        query = bev_query.permute(1, 0, 2)
        previous = query if prev_bev is None else (
            prev_bev.permute(1, 0, 2) if prev_bev.size(0)==n else prev_bev)
        temporal = torch.stack((previous, query), dim=1).reshape(2, n, channels)
        refpair = torch.cat((shifted if prev_bev is not None else ref2, ref2), dim=0)
        pos = bev_pos.permute(1, 0, 2).index_select(1, ids)
        active = query.index_select(1, ids)
        shape = ids.new_tensor([[bev_h, bev_w]])
        start = ids.new_zeros(1)
    with mark('sca_plan'):
        packed = camera_plan(cams, mask) if variant in ('C','D','W') else None
    caches = []
    for layer, history in zip(enc.layers, historical):
        tsa, sca = layer.attentions
        with mark('tsa'):
            active = layer.norms[0](tsa.forward_selective(query=active, key=None, value=temporal,
                identity=active, query_pos=pos, reference_points=refpair, spatial_shapes=shape,
                level_start_index=start, query_index=ids))
        with mark('sca'):
            active = layer.norms[1](sca(active, key, value, None, reference_points=refs3,
                reference_points_cam=cams, mask=None, spatial_shapes=spatial_shapes,
                level_start_index=level_start_index, bev_h=bev_h, bev_w=bev_w, bev_mask=mask,
                camera_plan=packed))
        with mark('ffn'):
            active = layer.norms[2](layer.ffns[0](active, None))
        with mark('cache_write'):
            full = history.to(dtype=dtype, copy=True, memory_format=torch.contiguous_format)
            full.index_copy_(1, ids, active)
            caches.append(full.detach())
    # Native head may mutate its returned BEV; keep the last historical cache independent.
    return full.clone(), caches
