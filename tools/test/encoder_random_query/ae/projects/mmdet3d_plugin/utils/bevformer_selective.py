"""Selective BEVFormer execution used by QC-BEV temporal reuse.

Only scheduled update queries are recomputed; reuse queries are filled from motion-compensated historical BEV features while global value tensors are retained where deformable attention requires full sampling support."""

from __future__ import annotations
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from torchvision.transforms.functional import rotate as tv_rotate

from projects.mmdet3d_plugin.utils.bev_change_analysis import (
    warp_prev_bev_to_current,
)


# =====================================================================
# 辅助
# =====================================================================

def _ensure_bs_first(tensor, N):
    """将 (N, bs, C) 或 (bs, N, C) 统一到 (bs, N, C)。"""
    if tensor.shape[0] == N and tensor.shape[1] != N:
        return tensor.permute(1, 0, 2)
    return tensor


@torch.no_grad()
def _compute_prev_bev_warped(
        prev_bev, l2g_r_prev, l2g_t_prev, l2g_r_curr, l2g_t_curr,
        bev_h, bev_w, pc_range,
):
    """rigid warp 助手，统一 padding_mode='border'（避免边界 0 值）"""
    warped, _ = warp_prev_bev_to_current(
        prev_bev=prev_bev,
        l2g_r_prev=l2g_r_prev, l2g_t_prev=l2g_t_prev,
        l2g_r_curr=l2g_r_curr, l2g_t_curr=l2g_t_curr,
        bev_h=bev_h, bev_w=bev_w, pc_range=pc_range,
        padding_mode='border',
    )
    return warped  # (bs, H*W, C)


# =====================================================================
# TemporalSelfAttention 级别：选择性前向 (彻底解决维度崩溃)
# =====================================================================

def _tsa_forward_selective(
        self,
        query,
        key=None,
        value=None,
        identity=None,
        query_pos=None,
        key_padding_mask=None,
        reference_points=None,
        spatial_shapes=None,
        level_start_index=None,
        query_index=None,  # <-- 新增：S 子集的索引
        **kwargs
):
    """
    专为 TemporalSelfAttention 设计的选择性前向传播。
    解耦了局部历史(用于拼接预测offset)与全局特征图(用于可变形采样)。
    """
    if value is None:
        assert self.batch_first
        bs, len_bev, c = query.shape
        value = torch.stack([query, query], 1).reshape(bs * 2, len_bev, c)

    if identity is None:
        identity = query
    if query_pos is not None:
        query = query + query_pos

    if not self.batch_first:
        query = query.permute(1, 0, 2)
        value = value.permute(1, 0, 2)

    bs, num_query, embed_dims = query.shape
    _, num_value, _ = value.shape

    # === 核心修复逻辑 ===
    # 如果传入了 query_index (|S| 的索引)，我们从全量的 value (N) 中切片出对应的历史状态
    # 以保证与 query (|S|) 拼接时的维度对齐
    if query_index is not None:
        history_query = value[:bs, query_index, :]
        query_concat = torch.cat([history_query, query], -1)
    else:
        query_concat = torch.cat([value[:bs], query], -1)

    value = self.value_proj(value)

    if key_padding_mask is not None:
        value = value.masked_fill(key_padding_mask[..., None], 0.0)

    value = value.reshape(bs * self.num_bev_queue, num_value, self.num_heads, -1)

    # 偏移量和权重的预测，基于局部的 query_concat (|S|)
    sampling_offsets = self.sampling_offsets(query_concat)
    sampling_offsets = sampling_offsets.view(
        bs, num_query, self.num_heads, self.num_bev_queue, self.num_levels, self.num_points, 2)

    attention_weights = self.attention_weights(query_concat).view(
        bs, num_query, self.num_heads, self.num_bev_queue, self.num_levels * self.num_points)
    attention_weights = attention_weights.softmax(-1)
    attention_weights = attention_weights.view(
        bs, num_query, self.num_heads, self.num_bev_queue, self.num_levels, self.num_points)

    attention_weights = attention_weights.permute(0, 3, 1, 2, 4, 5).reshape(
        bs * self.num_bev_queue, num_query, self.num_heads, self.num_levels, self.num_points).contiguous()

    sampling_offsets = sampling_offsets.permute(0, 3, 1, 2, 4, 5, 6).reshape(
        bs * self.num_bev_queue, num_query, self.num_heads, self.num_levels, self.num_points, 2)

    if reference_points.shape[-1] == 2:
        offset_normalizer = torch.stack(
            [spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
        sampling_locations = reference_points[:, :, None, :, None, :] \
                             + sampling_offsets / offset_normalizer[None, None, None, :, None, :]
    else:
        raise ValueError("reference_points must be 2D")

    # === 可变形注意力调用 ===
    # 此时 value 依然是全局尺寸 (N)，sampling_locations 是局部尺寸 (|S|)
    if torch.cuda.is_available() and value.is_cuda:
        from projects.mmdet3d_plugin.uniad.modules.multi_scale_deformable_attn_function import \
            MultiScaleDeformableAttnFunction_fp32
        output = MultiScaleDeformableAttnFunction_fp32.apply(
            value, spatial_shapes, level_start_index, sampling_locations,
            attention_weights, self.im2col_step)
    else:
        from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch
        output = multi_scale_deformable_attn_pytorch(
            value, spatial_shapes, sampling_locations, attention_weights)

    output = output.permute(1, 2, 0)
    output = output.view(num_query, embed_dims, bs, self.num_bev_queue)
    output = output.mean(-1)
    output = output.permute(2, 0, 1)

    output = self.output_proj(output)
    return self.dropout(output) + identity


# =====================================================================
# Encoder 级别：带逐层缓存的全量 forward
# =====================================================================

def _forward_full_with_cache(
        self,  # BEVFormerEncoder
        bev_query, key, value,
        *args,
        bev_h=None, bev_w=None,
        bev_pos=None,
        spatial_shapes=None,
        level_start_index=None,
        valid_ratios=None,
        prev_bev=None,
        shift=0.,
        img_metas=None,
        **kwargs,
):
    """Run the ordinary full-query encoder and cache every layer output.
    
    Returns (bev_embed, layer_cache) for use by subsequent selective frames.
    """
    N = bev_h * bev_w
    bs = bev_query.size(1)
    device = bev_query.device
    dtype = bev_query.dtype

    ref_3d = self.get_reference_points(
        bev_h, bev_w,
        self.pc_range[5] - self.pc_range[2],
        self.num_points_in_pillar,
        dim='3d', bs=bs, device=device, dtype=dtype,
    )
    ref_2d = self.get_reference_points(
        bev_h, bev_w, dim='2d',
        bs=bs, device=device, dtype=dtype,
    )
    reference_points_cam, bev_mask = self.point_sampling(
        ref_3d, self.pc_range, img_metas,
    )

    shift_ref_2d = ref_2d
    shift_ref_2d += shift[:, None, None, :]

    bev_query = bev_query.permute(1, 0, 2)
    bev_pos = bev_pos.permute(1, 0, 2)

    if prev_bev is not None:
        prev_bev_bs = _ensure_bs_first(prev_bev, N)
        prev_bev_v = torch.stack(
            [prev_bev_bs, bev_query], dim=1,
        ).reshape(bs * 2, N, -1)
        hybird_ref_2d = torch.stack(
            [shift_ref_2d, ref_2d], dim=1,
        ).reshape(bs * 2, N, 1, 2)
    else:
        prev_bev_v = None
        hybird_ref_2d = torch.stack(
            [ref_2d, ref_2d], dim=1,
        ).reshape(bs * 2, N, 1, 2)

    output = bev_query
    layer_cache = []

    for layer in self.layers:
        output = layer(
            output, key, value,
            bev_pos=bev_pos,
            ref_2d=hybird_ref_2d,
            ref_3d=ref_3d,
            bev_h=bev_h, bev_w=bev_w,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            reference_points_cam=reference_points_cam,
            bev_mask=bev_mask,
            prev_bev=prev_bev_v,
        )
        layer_cache.append(output.detach().clone())

    return output, layer_cache


# =====================================================================
# Encoder 级别：选择性 forward
# =====================================================================

def _encoder_forward_selective(
        self,  # BEVFormerEncoder
        bev_query, key, value,
        *args,
        bev_h=None, bev_w=None,
        bev_pos=None,
        spatial_shapes=None,
        level_start_index=None,
        valid_ratios=None,
        prev_bev=None,
        shift=0.,
        img_metas=None,
        update_mask=None,
        prev_bev_warped=None,
        prev_layer_bevs_warped=None,
        **kwargs,
):
    """Recompute only queries marked by update_mask in each encoder layer.
    
    Reuse queries are filled from motion-compensated historical layer outputs; the function falls back to the full path when selective inputs are absent.
    """
    if update_mask is None or prev_bev_warped is None:
        return self._forward_full_with_cache(
            bev_query, key, value,
            bev_h=bev_h, bev_w=bev_w, bev_pos=bev_pos,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            prev_bev=prev_bev, shift=shift,
            img_metas=img_metas, **kwargs,
        )

    N = bev_h * bev_w
    bs = bev_query.size(1)
    device = bev_query.device
    dtype = bev_query.dtype

    ref_3d = self.get_reference_points(
        bev_h, bev_w,
        self.pc_range[5] - self.pc_range[2],
        self.num_points_in_pillar,
        dim='3d', bs=bs, device=device, dtype=dtype,
    )
    ref_2d = self.get_reference_points(
        bev_h, bev_w, dim='2d',
        bs=bs, device=device, dtype=dtype,
    )
    reference_points_cam, bev_mask = self.point_sampling(
        ref_3d, self.pc_range, img_metas,
    )

    shift_ref_2d = ref_2d
    shift_ref_2d += shift[:, None, None, :]

    bev_query = bev_query.permute(1, 0, 2)
    bev_pos = bev_pos.permute(1, 0, 2)

    if prev_bev is not None:
        prev_bev_temporal = _ensure_bs_first(prev_bev, N)
    else:
        prev_bev_temporal = None

    S_idx = update_mask.nonzero(as_tuple=False).squeeze(-1)
    R_idx = (~update_mask).nonzero(as_tuple=False).squeeze(-1)
    nS = int(S_idx.numel())
    nR = int(R_idx.numel())

    if nS == 0:
        cache = (prev_layer_bevs_warped if prev_layer_bevs_warped
                 else [prev_bev_warped.clone() for _ in self.layers])
        return prev_bev_warped.contiguous(), cache

    if nS == N:
        return self._forward_full_with_cache(
            bev_query.permute(1, 0, 2), key, value,
            bev_h=bev_h, bev_w=bev_w,
            bev_pos=bev_pos.permute(1, 0, 2),
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            prev_bev=prev_bev, shift=shift,
            img_metas=img_metas, **kwargs,
        )

    full_bev = prev_bev_warped.to(dtype=dtype).clone()
    full_bev[:, S_idx, :] = bev_query[:, S_idx, :]

    ref_3d_S = ref_3d[:, :, S_idx, :].contiguous()
    reference_points_cam_S = reference_points_cam[:, :, S_idx, :, :].contiguous()
    bev_mask_S = bev_mask[:, :, S_idx, :].contiguous()
    bev_pos_S = bev_pos[:, S_idx, :].contiguous()

    # ★ 构建全量尺度的 Value (TSA 依靠此进行全局变形采样)
    if prev_bev_temporal is not None:
        prev_bev_v_fixed = torch.stack(
            [prev_bev_temporal, bev_query], dim=1,
        ).reshape(bs * 2, N, -1)
        hybird_ref_2d_full = torch.stack(
            [shift_ref_2d, ref_2d], dim=1,
        ).reshape(bs * 2, N, 1, 2)
    else:
        prev_bev_v_fixed = torch.stack(
            [bev_query, bev_query], dim=1,
        ).reshape(bs * 2, N, -1)
        hybird_ref_2d_full = torch.stack(
            [ref_2d, ref_2d], dim=1,
        ).reshape(bs * 2, N, 1, 2)

    hybird_ref_2d_S = hybird_ref_2d_full[:, S_idx, :, :].contiguous()

    layer_cache = []

    for lid, layer in enumerate(self.layers):
        tsa = layer.attentions[0]
        sca = layer.attentions[1]
        norm_tsa = layer.norms[0]
        norm_sca = layer.norms[1]
        ffn_mod = layer.ffns[0]
        norm_ffn = layer.norms[2]

        # ---- 5a: TSA 仅 S 子集运行 (调用我们修补的 forward_selective) ----
        query_S = full_bev[:, S_idx, :].contiguous()

        output_S = tsa.forward_selective(
            query=query_S,
            key=None,
            value=prev_bev_v_fixed,  # (2bs, N, C) 保持全局形状以供采样
            identity=query_S,
            query_pos=bev_pos_S,
            reference_points=hybird_ref_2d_S,
            spatial_shapes=torch.tensor([[bev_h, bev_w]], device=device),
            level_start_index=torch.tensor([0], device=device),
            query_index=S_idx,  # 传入子集索引供内部截断
        )

        output_S = norm_tsa(output_S)

        # ---- 5b: SCA 仅 S 子集 ----
        output_S = sca(
            output_S, key, value,
            None,
            reference_points=ref_3d_S,
            reference_points_cam=reference_points_cam_S,
            mask=None,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            bev_h=bev_h, bev_w=bev_w,
            bev_mask=bev_mask_S,
        )
        output_S = norm_sca(output_S)

        # ---- 5c: FFN 仅 S 子集 ----
        output_S = ffn_mod(output_S, None)
        output_S = norm_ffn(output_S)

        # ---- 5d: 合并回完整 BEV ----
        full_bev = torch.empty_like(full_bev)
        full_bev[:, S_idx, :] = output_S

        if nR > 0:
            fill = (
                prev_layer_bevs_warped[lid]
                if prev_layer_bevs_warped is not None
                   and lid < len(prev_layer_bevs_warped)
                else prev_bev_warped
            )
            full_bev[:, R_idx, :] = fill[:, R_idx, :].to(dtype)

        layer_cache.append(full_bev.detach().clone())

    return full_bev.contiguous(), layer_cache


# =====================================================================
# Transformer 级别：selective 入口
# =====================================================================

def _transformer_get_bev_features_selective(
        self,
        mlvl_feats,
        bev_queries,
        bev_h, bev_w,
        grid_length=(0.512, 0.512),
        bev_pos=None,
        prev_bev=None,
        img_metas=None,
        update_mask=None,
        prev_bev_warped=None,
        prev_layer_bevs_warped=None,
):
    """Prepare transformer inputs and invoke selective BEV encoding."""
    bs = mlvl_feats[0].size(0)
    bev_queries = bev_queries.unsqueeze(1).repeat(1, bs, 1)
    bev_pos = bev_pos.flatten(2).permute(2, 0, 1)

    delta_x = np.array([each['can_bus'][0] for each in img_metas])
    delta_y = np.array([each['can_bus'][1] for each in img_metas])
    ego_angle = np.array(
        [each['can_bus'][-2] / np.pi * 180 for each in img_metas]
    )
    grid_length_y = grid_length[0]
    grid_length_x = grid_length[1]
    translation_length = np.sqrt(delta_x ** 2 + delta_y ** 2)
    translation_angle = np.arctan2(delta_y, delta_x) / np.pi * 180
    bev_angle = ego_angle - translation_angle
    shift_y = translation_length * np.cos(bev_angle / 180 * np.pi) \
              / grid_length_y / bev_h
    shift_x = translation_length * np.sin(bev_angle / 180 * np.pi) \
              / grid_length_x / bev_w
    shift_y = shift_y * self.use_shift
    shift_x = shift_x * self.use_shift
    shift = bev_queries.new_tensor([shift_x, shift_y]).permute(1, 0)

    if prev_bev is not None:
        if prev_bev.shape[1] == bev_h * bev_w:
            prev_bev = prev_bev.permute(1, 0, 2)
        if self.rotate_prev_bev:
            for i in range(bs):
                rotation_angle = img_metas[i]['can_bus'][-1]
                tmp_prev_bev = prev_bev[:, i].reshape(
                    bev_h, bev_w, -1).permute(2, 0, 1)
                tmp_prev_bev = tv_rotate(
                    tmp_prev_bev, rotation_angle, center=self.rotate_center
                )
                tmp_prev_bev = tmp_prev_bev.permute(1, 2, 0).reshape(
                    bev_h * bev_w, 1, -1)
                prev_bev[:, i] = tmp_prev_bev[:, 0]

    can_bus = bev_queries.new_tensor(
        [each['can_bus'] for each in img_metas]
    )
    can_bus = self.can_bus_mlp(can_bus)[None, :, :]
    bev_queries = bev_queries + can_bus * self.use_can_bus

    feat_flatten = []
    spatial_shapes = []
    for lvl, feat in enumerate(mlvl_feats):
        bs, num_cam, c, h, w = feat.shape
        spatial_shape = (h, w)
        feat = feat.flatten(3).permute(1, 0, 3, 2)
        if self.use_cams_embeds:
            feat = feat + self.cams_embeds[:, None, None, :].to(feat.dtype)
        feat = feat + self.level_embeds[None, None, lvl:lvl + 1, :].to(feat.dtype)
        spatial_shapes.append(spatial_shape)
        feat_flatten.append(feat)
    feat_flatten = torch.cat(feat_flatten, 2)
    spatial_shapes = torch.as_tensor(
        spatial_shapes, dtype=torch.long, device=bev_pos.device
    )
    level_start_index = torch.cat(
        (spatial_shapes.new_zeros((1,)),
         spatial_shapes.prod(1).cumsum(0)[:-1])
    )
    feat_flatten = feat_flatten.permute(0, 2, 1, 3)

    bev_embed, layer_cache = self.encoder.forward_selective(
        bev_queries, feat_flatten, feat_flatten,
        bev_h=bev_h, bev_w=bev_w,
        bev_pos=bev_pos,
        spatial_shapes=spatial_shapes,
        level_start_index=level_start_index,
        prev_bev=prev_bev,
        shift=shift,
        img_metas=img_metas,
        update_mask=update_mask,
        prev_bev_warped=prev_bev_warped,
        prev_layer_bevs_warped=prev_layer_bevs_warped,
    )
    return bev_embed, layer_cache


# =====================================================================
# Monkey-patch 注入
# =====================================================================

def patch_bevformer_selective(model) -> None:
    """Install selective encoder/TSA methods on one constructed UniAD model.
    
    The patch is process-local and idempotent; model weights are not changed.
    """
    transformer = model.pts_bbox_head.transformer
    encoder = transformer.encoder

    if hasattr(encoder, '_selective_patched'):
        return

    encoder.forward_selective = (
        _encoder_forward_selective.__get__(encoder)
    )
    encoder._forward_full_with_cache = (
        _forward_full_with_cache.__get__(encoder)
    )
    transformer.get_bev_features_selective = (
        _transformer_get_bev_features_selective.__get__(transformer)
    )

    # ★ 将新的 selective 方法注入到所有的 TSA 层中
    for layer in encoder.layers:
        tsa = layer.attentions[0]
        tsa.forward_selective = _tsa_forward_selective.__get__(tsa)

    encoder._selective_patched = True
    transformer._selective_patched = True
    #print("[bevformer_selective] patched encoder/tsa/transformer")


# =====================================================================
# 顶层入口：get_bev_features_selective
# =====================================================================

def get_bev_features_selective(
        pts_bbox_head,
        mlvl_feats,
        img_metas,
        prev_bev: Optional[torch.Tensor],
        S: List[int],
        Q_reuse: List[int],
        l2g_r_prev, l2g_t_prev,
        l2g_r_curr, l2g_t_curr,
        strategy: str = 'compute',
        prev_layer_bevs: Optional[List[torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[List[torch.Tensor]]]:
    """Produce current-frame BEV features using selective temporal reuse.
    
    S contains query indices recomputed on the current frame and Q_reuse contains query indices filled from historical BEV features. The strategy argument selects full, post-hoc feature replacement, or true selective encoder computation.
    """
    bev_h = pts_bbox_head.bev_h
    bev_w = pts_bbox_head.bev_w
    pc_range = pts_bbox_head.pc_range

    if strategy == 'none' or prev_bev is None or l2g_r_prev is None:
        bev_embed, bev_pos = pts_bbox_head.get_bev_features(
            mlvl_feats=mlvl_feats, img_metas=img_metas, prev_bev=prev_bev,
        )
        return bev_embed, bev_pos, None

    if strategy == 'feature':
        bev_embed, bev_pos = pts_bbox_head.get_bev_features(
            mlvl_feats=mlvl_feats, img_metas=img_metas, prev_bev=prev_bev,
        )
        if len(Q_reuse) > 0:
            N = bev_h * bev_w
            is_hw_first = (bev_embed.dim() == 3 and bev_embed.shape[0] == N)
            bev_embed_bsf = (bev_embed.permute(1, 0, 2).contiguous()
                             if is_hw_first else bev_embed)
            warped = _compute_prev_bev_warped(
                prev_bev, l2g_r_prev, l2g_t_prev,
                l2g_r_curr, l2g_t_curr, bev_h, bev_w, pc_range,
            )
            Q_reuse_idx = torch.tensor(
                Q_reuse, dtype=torch.long, device=bev_embed.device,
            )
            bev_embed_bsf = bev_embed_bsf.clone()
            bev_embed_bsf[:, Q_reuse_idx, :] = warped[:, Q_reuse_idx, :].to(
                bev_embed_bsf.dtype
            )
            if is_hw_first:
                bev_embed_bsf = bev_embed_bsf.permute(1, 0, 2).contiguous()
            bev_embed = bev_embed_bsf
        return bev_embed, bev_pos, None

    assert strategy == 'compute'
    assert hasattr(pts_bbox_head.transformer, 'get_bev_features_selective'), \
        "请先调用 patch_bevformer_selective(model)"

    N = bev_h * bev_w
    device = mlvl_feats[0].device

    update_mask = torch.zeros(N, dtype=torch.bool, device=device)
    update_mask[torch.tensor(S, dtype=torch.long, device=device)] = True

    warped = _compute_prev_bev_warped(
        prev_bev, l2g_r_prev, l2g_t_prev,
        l2g_r_curr, l2g_t_curr, bev_h, bev_w, pc_range,
    )

    prev_layer_bevs_warped = None
    if prev_layer_bevs is not None:
        prev_layer_bevs_warped = []
        for layer_bev in prev_layer_bevs:
            w = _compute_prev_bev_warped(
                layer_bev, l2g_r_prev, l2g_t_prev,
                l2g_r_curr, l2g_t_curr, bev_h, bev_w, pc_range,
            )
            prev_layer_bevs_warped.append(w)

    bs = mlvl_feats[0].size(0)
    dtype = mlvl_feats[0].dtype
    bev_queries = pts_bbox_head.bev_embedding.weight.to(dtype)
    bev_mask_dummy = torch.zeros(
        (bs, bev_h, bev_w), device=device,
    ).to(dtype)
    bev_pos = pts_bbox_head.positional_encoding(bev_mask_dummy).to(dtype)

    bev_embed, layer_cache = pts_bbox_head.transformer.get_bev_features_selective(
        mlvl_feats=mlvl_feats,
        bev_queries=bev_queries,
        bev_h=bev_h, bev_w=bev_w,
        grid_length=(pts_bbox_head.real_h / bev_h,
                     pts_bbox_head.real_w / bev_w),
        bev_pos=bev_pos,
        prev_bev=prev_bev,
        img_metas=img_metas,
        update_mask=update_mask,
        prev_bev_warped=warped,
        prev_layer_bevs_warped=prev_layer_bevs_warped,
    )

    return bev_embed, bev_pos, layer_cache