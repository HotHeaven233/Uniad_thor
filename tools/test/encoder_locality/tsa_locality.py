"""Adapted from the bundled AE selective TSA (ae/LICENSE).
Only the history lookup and optional diagnostic scopes differ.
"""
import torch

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
        history_active=None,
        mark=None,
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
        if history_active is None:
            with mark('history_gather'):
                history_query = value[:bs, query_index, :]
        else:
            history_query = history_active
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
        with mark('tsa_sampling'):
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
