"""Inference-only selective BEV encoder for the Thor FP32, batch-one experiment."""
import torch


def compact(enc, bev_query, key, value, *, ids, variant, historical, mark, tile, check_state,
            bev_h, bev_w, bev_pos, spatial_shapes, level_start_index,
            prev_bev, shift, img_metas, **kwargs):
    # Warm and full-grid frames are routed through the reference code by the driver.
    n, bs, channels = bev_query.shape
    if bs != 1 or not 0 < len(ids) < n or len(historical) != len(enc.layers):
        raise ValueError('Expected a positive selective workload, batch one, and per-layer history')
    device, dtype = bev_query.device, bev_query.dtype
    opts = dict(bs=bs, device=device, dtype=dtype)
    if variant.startswith('tile'):
        # Unique secondary key preserves row-major order inside each spatial tile.
        with mark('order'):
            y = ids // bev_w
            x = ids % bev_w
            block = (y // tile) * ((bev_w + tile - 1) // tile) + x // tile
            ids = ids.index_select(0, (block * n + ids).argsort())
    if check_state is not None:
        check_state['executed_ids'] = ids
    with mark('geometry'):
        grid = enc.get_reference_points(bev_h, bev_w, enc.pc_range[5]-enc.pc_range[2],
                                        enc.num_points_in_pillar, dim='3d', **opts)
        refs3 = grid.index_select(2, ids)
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
    history_active = None
    if variant.endswith('1'):
        with mark('history_gather'):
            history_active = temporal[:bs, ids, :]
    caches = []
    for layer, history in zip(enc.layers, historical):
        tsa, sca = layer.attentions
        with mark('tsa'):
            active = layer.norms[0](tsa.forward_selective(query=active, key=None, value=temporal,
                identity=active, query_pos=pos, reference_points=refpair, spatial_shapes=shape,
                level_start_index=start, query_index=ids, history_active=history_active, mark=mark))
        with mark('sca'):
            active = layer.norms[1](sca(active, key, value, None, reference_points=refs3,
                reference_points_cam=cams, mask=None, spatial_shapes=spatial_shapes,
                level_start_index=level_start_index, bev_h=bev_h, bev_w=bev_w, bev_mask=mask))
        with mark('ffn'):
            active = layer.norms[2](layer.ffns[0](active, None))
        with mark('cache_write'):
            full = history.to(dtype=dtype, copy=True, memory_format=torch.contiguous_format)
            full.index_copy_(1, ids, active)
            caches.append(full.detach())
    # Native head may mutate its returned BEV; keep the last historical cache independent.
    return full.clone(), caches
