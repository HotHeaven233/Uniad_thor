"""
BEV temporal-change analysis and historical-query replacement utilities.

The module preserves the repository's existing Figure 3 analysis and extends
Figure 4 replacement with an optional strict-category mode. By default,
``fill_shortage_with_random=True`` keeps the previous behavior unchanged.
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


STAT_KEYS = [
    'corridor_obj',
    'corridor_bg',
    'near_obj',
    'near_bg',
    'edge_obj',
    'edge_bg',
]
VALID_CATEGORIES = set(STAT_KEYS)

# Paper Table II: descending priority order T1 -> T6.
TIER_ORDER = (
    'corridor_obj',
    'near_obj',
    'edge_obj',
    'corridor_bg',
    'near_bg',
    'edge_bg',
)

SHORTAGE_POLICIES = {
    'strict',
    'next_tier',
    'global_random',
}


# ---------------------------------------------------------------------------
# 1. Warp
# ---------------------------------------------------------------------------


def warp_prev_bev_to_current(
    prev_bev: torch.Tensor,
    l2g_r_prev,
    l2g_t_prev,
    l2g_r_curr,
    l2g_t_curr,
    bev_h: int,
    bev_w: int,
    pc_range: list,
    padding_mode: str = 'zeros',
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Warp a historical BEV tensor into the current LiDAR frame.

    Args:
        prev_bev:
            Historical BEV in ``(H*W, B, C)``, ``(B, H*W, C)`` or
            ``(B, C, H, W)`` layout.
        l2g_r_prev, l2g_t_prev:
            Historical LiDAR-to-global rotation and translation.
        l2g_r_curr, l2g_t_curr:
            Current LiDAR-to-global rotation and translation.
        bev_h, bev_w:
            BEV grid size.
        pc_range:
            ``[xmin, ymin, zmin, xmax, ymax, zmax]`` in metres.
        padding_mode:
            PyTorch ``grid_sample`` padding mode.

    Returns:
        warped:
            Tensor in ``(B, H*W, C)`` layout.
        valid_mask:
            Boolean tensor of shape ``(H*W,)`` identifying geometrically valid
            samples from the historical BEV extent.
    """
    n_queries = bev_h * bev_w
    device = prev_bev.device

    if prev_bev.dim() == 3:
        if prev_bev.shape[0] == n_queries:
            normalized = prev_bev.permute(1, 2, 0)
        elif prev_bev.shape[1] == n_queries:
            normalized = prev_bev.permute(0, 2, 1)
        else:
            raise ValueError(
                f'prev_bev.shape={prev_bev.shape} does not match '
                f'H*W={n_queries}'
            )

        batch_size, channels, _ = normalized.shape
        prev_4d = normalized.reshape(
            batch_size,
            channels,
            bev_h,
            bev_w,
        ).float()
    elif prev_bev.dim() == 4:
        prev_4d = prev_bev.float()
        batch_size, channels = prev_4d.shape[:2]
    else:
        raise ValueError(
            f'Unsupported prev_bev.dim()={prev_bev.dim()}'
        )

    def as_tensor(value):
        if isinstance(value, torch.Tensor):
            return value.to(
                device=device,
                dtype=torch.float32,
            )
        return torch.as_tensor(
            np.array(value),
            device=device,
            dtype=torch.float32,
        )

    rotation_prev = as_tensor(l2g_r_prev).reshape(3, 3)
    translation_prev = as_tensor(l2g_t_prev).reshape(3)
    rotation_curr = as_tensor(l2g_r_curr).reshape(3, 3)
    translation_curr = as_tensor(l2g_t_curr).reshape(3)

    rotation_prev_inv = torch.linalg.inv(
        rotation_prev.cpu()
    ).to(
        rotation_prev.device,
        dtype=rotation_prev.dtype,
    )

    ws = torch.arange(
        bev_w,
        device=device,
        dtype=torch.float32,
    )
    hs = torch.arange(
        bev_h,
        device=device,
        dtype=torch.float32,
    )

    try:
        grid_h, grid_w = torch.meshgrid(
            hs,
            ws,
            indexing='ij',
        )
    except TypeError:
        grid_h, grid_w = torch.meshgrid(hs, ws)

    x_curr = (
        pc_range[0]
        + (grid_w + 0.5) / bev_w
        * (pc_range[3] - pc_range[0])
    )
    y_curr = (
        pc_range[1]
        + (grid_h + 0.5) / bev_h
        * (pc_range[4] - pc_range[1])
    )

    points_curr = torch.stack(
        [x_curr, y_curr, torch.zeros_like(x_curr)],
        dim=-1,
    ).reshape(-1, 3)

    points_global = points_curr @ rotation_curr + translation_curr
    points_prev = (
        points_global - translation_prev
    ) @ rotation_prev_inv

    u = (
        2.0
        * (points_prev[:, 0] - pc_range[0])
        / (pc_range[3] - pc_range[0])
        - 1.0
    )
    v = (
        2.0
        * (points_prev[:, 1] - pc_range[1])
        / (pc_range[4] - pc_range[1])
        - 1.0
    )

    valid_mask = (
        (u >= -1.0)
        & (u <= 1.0)
        & (v >= -1.0)
        & (v <= 1.0)
    )

    sampling_grid = torch.stack(
        [u, v],
        dim=-1,
    ).reshape(
        1,
        bev_h,
        bev_w,
        2,
    ).expand(
        batch_size,
        -1,
        -1,
        -1,
    ).to(dtype=prev_4d.dtype)

    warped = F.grid_sample(
        prev_4d,
        sampling_grid,
        mode='nearest',
        padding_mode=padding_mode,
        align_corners=False,
    )

    warped = warped.reshape(
        batch_size,
        channels,
        n_queries,
    ).transpose(1, 2).contiguous()

    return warped, valid_mask


# ---------------------------------------------------------------------------
# 2. Object mask
# ---------------------------------------------------------------------------


def compute_object_mask(
    bboxes,
    scores: Optional[torch.Tensor],
    bev_h: int,
    bev_w: int,
    pc_range: list,
    score_thresh: float = 0.2,
    device='cuda',
) -> torch.Tensor:
    """Project detected 3D boxes to an axis-aligned BEV occupancy mask."""
    n_queries = bev_h * bev_w
    object_mask = torch.zeros(
        n_queries,
        dtype=torch.bool,
        device=device,
    )

    if bboxes is None or len(bboxes) == 0:
        return object_mask

    keep = (
        (scores > score_thresh).cpu()
        if scores is not None
        else slice(None)
    )
    filtered_bboxes = bboxes[keep]

    if len(filtered_bboxes) == 0:
        return object_mask

    bev_boxes = filtered_bboxes.bev.cpu().numpy()
    x_scale = bev_w / (pc_range[3] - pc_range[0])
    y_scale = bev_h / (pc_range[4] - pc_range[1])
    object_mask_np = np.zeros(n_queries, dtype=bool)

    for box_x, box_y, box_dx, box_dy, box_yaw in bev_boxes:
        half_x = box_dx * 0.5
        half_y = box_dy * 0.5
        cosine = np.cos(box_yaw)
        sine = np.sin(box_yaw)

        local_corners = np.array(
            [
                [half_x, half_y],
                [half_x, -half_y],
                [-half_x, -half_y],
                [-half_x, half_y],
            ]
        )
        rotation = np.array(
            [[cosine, -sine], [sine, cosine]]
        )
        world_corners = (
            local_corners @ rotation.T
            + np.array([box_x, box_y])
        )

        xmin = float(
            np.clip(
                world_corners[:, 0].min(),
                pc_range[0],
                pc_range[3],
            )
        )
        xmax = float(
            np.clip(
                world_corners[:, 0].max(),
                pc_range[0],
                pc_range[3],
            )
        )
        ymin = float(
            np.clip(
                world_corners[:, 1].min(),
                pc_range[1],
                pc_range[4],
            )
        )
        ymax = float(
            np.clip(
                world_corners[:, 1].max(),
                pc_range[1],
                pc_range[4],
            )
        )

        if xmax <= xmin or ymax <= ymin:
            continue

        wmin = max(
            0,
            int((xmin - pc_range[0]) * x_scale),
        )
        wmax = min(
            bev_w,
            int(np.ceil((xmax - pc_range[0]) * x_scale)),
        )
        hmin = max(
            0,
            int((ymin - pc_range[1]) * y_scale),
        )
        hmax = min(
            bev_h,
            int(np.ceil((ymax - pc_range[1]) * y_scale)),
        )

        if wmax <= wmin or hmax <= hmin:
            continue

        for row in range(hmin, hmax):
            start = row * bev_w + wmin
            end = row * bev_w + wmax
            object_mask_np[start:end] = True

    return torch.from_numpy(object_mask_np).to(device)


# ---------------------------------------------------------------------------
# 3. Trajectory distance
# ---------------------------------------------------------------------------


def compute_traj_distance(
    bev_h: int,
    bev_w: int,
    pc_range: list,
    trajectory: Optional[List[Tuple[float, float]]] = None,
    device='cuda',
) -> torch.Tensor:
    """Compute each BEV cell's minimum distance to the planned trajectory."""
    ws = torch.arange(
        bev_w,
        device=device,
        dtype=torch.float32,
    )
    hs = torch.arange(
        bev_h,
        device=device,
        dtype=torch.float32,
    )

    try:
        grid_h, grid_w = torch.meshgrid(
            hs,
            ws,
            indexing='ij',
        )
    except TypeError:
        grid_h, grid_w = torch.meshgrid(hs, ws)

    x_flat = (
        pc_range[0]
        + (grid_w + 0.5) / bev_w
        * (pc_range[3] - pc_range[0])
    ).reshape(-1)
    y_flat = (
        pc_range[1]
        + (grid_h + 0.5) / bev_h
        * (pc_range[4] - pc_range[1])
    ).reshape(-1)

    if trajectory is None or len(trajectory) == 0:
        trajectory_points = torch.tensor(
            [[step * 2.5, 0.0] for step in range(1, 7)],
            device=device,
            dtype=torch.float32,
        )
    else:
        trajectory_points = torch.tensor(
            trajectory,
            device=device,
            dtype=torch.float32,
        )

    grid_points = torch.stack(
        [x_flat, y_flat],
        dim=-1,
    ).unsqueeze(1)
    trajectory_points = trajectory_points.unsqueeze(0)

    return (
        (grid_points - trajectory_points)
        .norm(dim=-1)
        .min(dim=-1)
        .values
    )


# ---------------------------------------------------------------------------
# 4. Trajectory coordinate transform
# ---------------------------------------------------------------------------


def transform_traj_to_current_frame(
    trajectory: List[Tuple[float, float]],
    l2g_r_prev,
    l2g_t_prev,
    l2g_r_curr,
    l2g_t_curr,
    device='cpu',
) -> List[Tuple[float, float]]:
    """Transform trajectory points from previous to current LiDAR frame."""
    if trajectory is None or len(trajectory) == 0:
        return trajectory

    trajectory_tensor = torch.tensor(
        trajectory,
        dtype=torch.float32,
        device=device,
    )
    n_points = trajectory_tensor.shape[0]

    def as_tensor(value):
        if isinstance(value, torch.Tensor):
            return value.to(
                device=device,
                dtype=torch.float32,
            )
        return torch.as_tensor(
            np.array(value),
            device=device,
            dtype=torch.float32,
        )

    rotation_prev = as_tensor(l2g_r_prev).reshape(3, 3)
    translation_prev = as_tensor(l2g_t_prev).reshape(3)
    rotation_curr = as_tensor(l2g_r_curr).reshape(3, 3)
    translation_curr = as_tensor(l2g_t_curr).reshape(3)
    rotation_curr_inv = torch.linalg.inv(rotation_curr)

    trajectory_3d = torch.cat(
        [
            trajectory_tensor,
            torch.zeros(n_points, 1, device=device),
        ],
        dim=-1,
    )
    global_points = (
        trajectory_3d @ rotation_prev
        + translation_prev
    )
    current_points = (
        global_points - translation_curr
    ) @ rotation_curr_inv

    points_np = current_points[:, :2].cpu().numpy()
    return [
        (float(point[0]), float(point[1]))
        for point in points_np
    ]


# ---------------------------------------------------------------------------
# 5. Category masks
# ---------------------------------------------------------------------------


def _build_category_masks(
    bev_h: int,
    bev_w: int,
    pc_range: list,
    bboxes,
    scores: Optional[torch.Tensor],
    trajectory: Optional[List[Tuple[float, float]]],
    score_thresh: float,
    r_lane: float,
    r_near: float,
    valid_mask: Optional[torch.Tensor],
    device,
) -> Dict[str, torch.Tensor]:
    """Build the six BEV category masks used by Figures 3 and 4."""
    trajectory_distance = compute_traj_distance(
        bev_h,
        bev_w,
        pc_range,
        trajectory,
        device,
    )
    object_mask = compute_object_mask(
        bboxes,
        scores,
        bev_h,
        bev_w,
        pc_range,
        score_thresh,
        device,
    )

    ws = torch.arange(
        bev_w,
        device=device,
        dtype=torch.float32,
    )
    hs = torch.arange(
        bev_h,
        device=device,
        dtype=torch.float32,
    )

    try:
        grid_h, grid_w = torch.meshgrid(
            hs,
            ws,
            indexing='ij',
        )
    except TypeError:
        grid_h, grid_w = torch.meshgrid(hs, ws)

    x_flat = (
        pc_range[0]
        + (grid_w + 0.5) / bev_w
        * (pc_range[3] - pc_range[0])
    ).reshape(-1)
    y_flat = (
        pc_range[1]
        + (grid_h + 0.5) / bev_h
        * (pc_range[4] - pc_range[1])
    ).reshape(-1)
    ego_distance = torch.sqrt(x_flat ** 2 + y_flat ** 2)

    in_corridor = trajectory_distance <= r_lane
    in_near = (~in_corridor) & (ego_distance <= r_near)
    in_edge = (~in_corridor) & (ego_distance > r_near)

    if valid_mask is None:
        base_mask = torch.ones(
            bev_h * bev_w,
            dtype=torch.bool,
            device=device,
        )
    else:
        base_mask = valid_mask

    return {
        'corridor_obj': in_corridor & object_mask & base_mask,
        'corridor_bg': in_corridor & ~object_mask & base_mask,
        'near_obj': in_near & object_mask & base_mask,
        'near_bg': in_near & ~object_mask & base_mask,
        'edge_obj': in_edge & object_mask & base_mask,
        'edge_bg': in_edge & ~object_mask & base_mask,
    }


# ---------------------------------------------------------------------------
# 6. Figure 3 statistics
# ---------------------------------------------------------------------------


def categorize_and_compute_change(
    bev_curr: torch.Tensor,
    bev_warped: torch.Tensor,
    valid_mask: torch.Tensor,
    bev_h: int,
    bev_w: int,
    pc_range: list,
    bboxes=None,
    scores: Optional[torch.Tensor] = None,
    trajectory: Optional[List[Tuple[float, float]]] = None,
    score_thresh: float = 0.2,
    r_lane: float = 3.5,
    r_near: float = 10.0,
) -> Dict:
    """Compute L2, L1 and cosine statistics for the six categories."""
    device = bev_curr.device
    difference = bev_curr.float() - bev_warped.float()

    l2_distance = difference.norm(
        p=2,
        dim=-1,
    ).mean(dim=0)
    l1_distance = difference.norm(
        p=1,
        dim=-1,
    ).mean(dim=0)
    cosine_similarity = F.cosine_similarity(
        bev_curr.float(),
        bev_warped.float(),
        dim=-1,
    ).mean(dim=0)

    category_masks = _build_category_masks(
        bev_h,
        bev_w,
        pc_range,
        bboxes,
        scores,
        trajectory,
        score_thresh,
        r_lane,
        r_near,
        valid_mask,
        device,
    )

    names_cn = {
        'corridor_obj': '走廊-有目标',
        'corridor_bg': '走廊-无目标',
        'near_obj': '近场-有目标',
        'near_bg': '近场-无目标',
        'edge_obj': '边缘-有目标',
        'edge_bg': '边缘-无目标',
    }

    stats = {}

    for key, mask in category_masks.items():
        count = int(mask.sum().item())

        if count > 0:
            masked_l2 = l2_distance[mask]
            mean_l2 = float(masked_l2.mean().item())
            std_l2 = (
                float(masked_l2.std().item())
                if count > 1
                else 0.0
            )
            median_l2 = float(masked_l2.median().item())
            max_l2 = float(masked_l2.max().item())
            mean_l1 = float(l1_distance[mask].mean().item())
            mean_cos = float(
                cosine_similarity[mask].mean().item()
            )
        else:
            mean_l2 = float('nan')
            std_l2 = float('nan')
            median_l2 = float('nan')
            max_l2 = float('nan')
            mean_l1 = float('nan')
            mean_cos = float('nan')

        stats[key] = {
            'name_cn': names_cn[key],
            'count': count,
            'mean_l2': mean_l2,
            'std_l2': std_l2,
            'median_l2': median_l2,
            'max_l2': max_l2,
            'mean_l1': mean_l1,
            'mean_cos': mean_cos,
        }

    return stats


def analyze_bev_change(
    bev_curr: torch.Tensor,
    prev_bev: torch.Tensor,
    l2g_r_prev,
    l2g_t_prev,
    l2g_r_curr,
    l2g_t_curr,
    bev_h: int,
    bev_w: int,
    pc_range: list,
    bboxes=None,
    scores: Optional[torch.Tensor] = None,
    trajectory: Optional[List[Tuple[float, float]]] = None,
    score_thresh: float = 0.2,
    r_lane: float = 3.5,
    r_near: float = 10.0,
    frame_idx: int = 0,
    print_results: bool = True,
) -> Tuple[Dict, torch.Tensor]:
    """Warp, align, categorize and summarize BEV temporal changes."""
    bev_warped, valid_mask = warp_prev_bev_to_current(
        prev_bev,
        l2g_r_prev,
        l2g_t_prev,
        l2g_r_curr,
        l2g_t_curr,
        bev_h,
        bev_w,
        pc_range,
        padding_mode='zeros',
    )

    if trajectory is not None:
        trajectory_aligned = transform_traj_to_current_frame(
            trajectory,
            l2g_r_prev,
            l2g_t_prev,
            l2g_r_curr,
            l2g_t_curr,
            device=bev_warped.device,
        )
    else:
        trajectory_aligned = None

    n_queries = bev_h * bev_w
    if bev_curr.shape[0] == n_queries:
        bev_curr_normalized = bev_curr.permute(
            1,
            0,
            2,
        ).contiguous()
    else:
        bev_curr_normalized = bev_curr

    stats = categorize_and_compute_change(
        bev_curr_normalized,
        bev_warped,
        valid_mask,
        bev_h,
        bev_w,
        pc_range,
        bboxes=bboxes,
        scores=scores,
        trajectory=trajectory_aligned,
        score_thresh=score_thresh,
        r_lane=r_lane,
        r_near=r_near,
    )

    # if print_results:
    #     print(f'\n[BEV变化分析] frame={frame_idx}')
    #     print(f"  {'类别':<12}  {'均值L2':>8}  {'有效格数':>8}")
    #     print('  ' + '-' * 36)
    #
    #     for values in stats.values():
    #         if values['mean_l2'] == values['mean_l2']:
    #             mean_text = f"{values['mean_l2']:.4f}"
    #         else:
    #             mean_text = '   N/A'
    #
    #         print(
    #             f"  {values['name_cn']:<12}  "
    #             f"{mean_text:>8}  "
    #             f"{values['count']:>8d}"
    #         )

    return stats, bev_warped


# ---------------------------------------------------------------------------
# 7. Figure 4 historical-query replacement
# ---------------------------------------------------------------------------


def replace_category_queries(
    bev_embed: torch.Tensor,
    hist_bev: torch.Tensor,
    l2g_r_hist,
    l2g_t_hist,
    l2g_r_curr,
    l2g_t_curr,
    bev_h: int,
    bev_w: int,
    pc_range: list,
    category: str,
    N: int,
    bboxes=None,
    scores: Optional[torch.Tensor] = None,
    trajectory: Optional[List[Tuple[float, float]]] = None,
    score_thresh: float = 0.2,
    r_lane: float = 3.5,
    r_near: float = 10.0,
    rng_seed: Optional[int] = None,
    fill_shortage_with_random: bool = True,
    shortage_policy: Optional[str] = None,
    endpoint_stability_ordering: bool = False,
    endpoint_size: int = 5000,
) -> Tuple[torch.Tensor, Dict]:
    """Replace current-frame BEV queries with warped historical features.

    Shortage policies:
        ``strict``:
            Select only from ``category``. The actual count may be below N.

        ``next_tier``:
            Follow the descending tier order::

                corridor_obj -> near_obj -> edge_obj
                -> corridor_bg -> near_bg -> edge_bg

            Start from ``category`` and cascade only toward lower-priority
            tiers when the requested tier contains fewer than N queries.

            If ``endpoint_stability_ordering`` is enabled, the function first
            constructs the exact random endpoint set that the original
            ``next_tier`` policy would select at ``endpoint_size``. It then
            reorders queries only inside each tier from low replacement risk
            to high replacement risk. The requested N uses a prefix of that
            reordered endpoint set. Consequently, N=endpoint_size preserves
            the original endpoint membership.

        ``global_random``:
            Select all available queries from ``category``, then randomly fill
            from every remaining BEV query regardless of tier.

    ``shortage_policy=None`` is backward-compatible:
        - ``fill_shortage_with_random=True``  -> ``global_random``
        - ``fill_shortage_with_random=False`` -> ``strict``

    The stability risk uses current-frame and warped historical BEV features:
    70 percent cosine-distance rank plus 30 percent L2-distance rank. Invalid
    warp positions remain in the endpoint set but are ordered after valid
    positions. No additional files or console output are produced here.
    """
    if category not in VALID_CATEGORIES:
        raise ValueError(
            f'category must be one of {VALID_CATEGORIES}, got {category!r}'
        )
    if N < 0:
        raise ValueError(f'N must be non-negative, got {N}')
    if endpoint_size < 0:
        raise ValueError(
            f'endpoint_size must be non-negative, got {endpoint_size}'
        )

    if shortage_policy is None:
        shortage_policy = (
            'global_random'
            if fill_shortage_with_random
            else 'strict'
        )

    if shortage_policy not in SHORTAGE_POLICIES:
        raise ValueError(
            'shortage_policy must be one of '
            f'{sorted(SHORTAGE_POLICIES)}, got {shortage_policy!r}'
        )

    n_queries = bev_h * bev_w
    device = bev_embed.device

    is_hw_first = (
        bev_embed.dim() == 3
        and bev_embed.shape[0] == n_queries
    )

    if is_hw_first:
        bev_work = bev_embed.permute(
            1,
            0,
            2,
        ).contiguous()
    elif (
        bev_embed.dim() == 3
        and bev_embed.shape[1] == n_queries
    ):
        bev_work = bev_embed
    else:
        raise ValueError(
            f'bev_embed.shape={bev_embed.shape} does not match '
            f'H*W={n_queries}'
        )

    hist_warped, valid_mask = warp_prev_bev_to_current(
        hist_bev,
        l2g_r_hist,
        l2g_t_hist,
        l2g_r_curr,
        l2g_t_curr,
        bev_h,
        bev_w,
        pc_range,
        padding_mode='border',
    )

    # valid_mask is deliberately not applied while constructing categories.
    # This keeps the N=endpoint_size membership identical to the original
    # next_tier endpoint construction. Invalid entries are only ordered last.
    category_masks = _build_category_masks(
        bev_h,
        bev_w,
        pc_range,
        bboxes,
        scores,
        trajectory,
        score_thresh,
        r_lane,
        r_near,
        valid_mask=None,
        device=device,
    )

    category_indices = {
        tier: category_masks[tier].nonzero(
            as_tuple=False
        ).squeeze(-1)
        for tier in TIER_ORDER
    }
    n_available = int(category_indices[category].numel())

    generator = torch.Generator(device=device)
    if rng_seed is not None:
        generator.manual_seed(int(rng_seed))

    selected_parts = []
    selected_counts = {
        tier: 0
        for tier in TIER_ORDER
    }

    def sample_indices(
        candidates: torch.Tensor,
        count: int,
    ) -> torch.Tensor:
        """Randomly select at most count entries without replacement."""
        available = int(candidates.numel())
        take = min(max(int(count), 0), available)

        if take == 0:
            return torch.empty(
                0,
                dtype=torch.long,
                device=device,
            )

        permutation = torch.randperm(
            available,
            generator=generator,
            device=device,
        )
        return candidates[permutation[:take]]

    def rank_normalize(
        values: torch.Tensor,
        candidate_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Convert values to deterministic ranks in [0, 1]."""
        count = int(values.numel())
        if count <= 1:
            return torch.zeros(
                count,
                dtype=torch.float32,
                device=device,
            )

        # Query index supplies a deterministic secondary key for ties.
        tie_break = (
            candidate_ids.float()
            / float(max(n_queries - 1, 1))
            * 1e-7
        )
        order = torch.argsort(
            values.float() + tie_break,
            descending=False,
        )
        ranks = torch.empty(
            count,
            dtype=torch.float32,
            device=device,
        )
        ranks[order] = torch.arange(
            count,
            dtype=torch.float32,
            device=device,
        )
        return ranks / float(count - 1)

    def order_endpoint_by_stability(
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        """Order one fixed endpoint tier subset from low to high risk."""
        if candidates.numel() <= 1:
            return candidates

        current_features = bev_work.index_select(
            1,
            candidates,
        ).float()
        historical_features = hist_warped.index_select(
            1,
            candidates,
        ).float()

        cosine_similarity = F.cosine_similarity(
            current_features,
            historical_features,
            dim=-1,
        ).mean(dim=0).clamp(
            min=-1.0,
            max=1.0,
        )
        cosine_difference = 1.0 - cosine_similarity

        l2_difference = (
            current_features - historical_features
        ).square().mean(
            dim=-1
        ).mean(
            dim=0
        )

        risk = (
            0.70
            * rank_normalize(
                cosine_difference,
                candidates,
            )
            + 0.30
            * rank_normalize(
                l2_difference,
                candidates,
            )
        )

        # Preserve invalid queries in the fixed endpoint membership so that
        # N=endpoint_size remains unchanged, but keep them out of small-N
        # prefixes whenever enough valid endpoint queries are available.
        risk = risk.masked_fill(
            ~valid_mask[candidates],
            2.0,
        )

        tie_break = (
            candidates.float()
            / float(max(n_queries - 1, 1))
            * 1e-6
        )
        order = torch.argsort(
            risk + tie_break,
            descending=False,
        )
        return candidates[order]

    if N > 0:
        if shortage_policy == 'strict':
            chosen = sample_indices(
                category_indices[category],
                N,
            )
            if chosen.numel() > 0:
                selected_parts.append(chosen)
            selected_counts[category] = int(
                chosen.numel()
            )

        elif shortage_policy == 'next_tier':
            start_tier = TIER_ORDER.index(category)

            if endpoint_stability_ordering:
                endpoint_target = max(
                    int(N),
                    int(endpoint_size),
                )
                endpoint_remaining = endpoint_target
                endpoint_parts = []
                endpoint_tiers = []

                # Reproduce the original random next_tier construction for
                # endpoint_target. The same seed therefore gives the same
                # endpoint membership as the original N=endpoint_target run.
                for tier in TIER_ORDER[start_tier:]:
                    if endpoint_remaining <= 0:
                        break

                    endpoint_part = sample_indices(
                        category_indices[tier],
                        endpoint_remaining,
                    )
                    endpoint_count = int(
                        endpoint_part.numel()
                    )

                    if endpoint_count > 0:
                        endpoint_parts.append(endpoint_part)
                        endpoint_tiers.append(tier)
                        endpoint_remaining -= endpoint_count

                # Keep the cascade and per-tier membership unchanged. Only
                # reorder each fixed tier subset, then take a global prefix.
                remaining = int(N)
                for tier, endpoint_part in zip(
                    endpoint_tiers,
                    endpoint_parts,
                ):
                    if remaining <= 0:
                        break

                    ordered_part = order_endpoint_by_stability(
                        endpoint_part
                    )
                    take = min(
                        remaining,
                        int(ordered_part.numel()),
                    )
                    chosen = ordered_part[:take]
                    count = int(chosen.numel())

                    if count > 0:
                        selected_parts.append(chosen)
                        selected_counts[tier] = count
                        remaining -= count
            else:
                remaining = int(N)

                for tier in TIER_ORDER[start_tier:]:
                    if remaining <= 0:
                        break

                    chosen = sample_indices(
                        category_indices[tier],
                        remaining,
                    )
                    count = int(chosen.numel())

                    if count > 0:
                        selected_parts.append(chosen)
                        selected_counts[tier] = count
                        remaining -= count

        else:
            # global_random: backward-compatible behavior.
            primary = sample_indices(
                category_indices[category],
                N,
            )
            primary_count = int(primary.numel())

            if primary_count > 0:
                selected_parts.append(primary)
            selected_counts[category] = primary_count

            remaining = int(N) - primary_count

            if remaining > 0:
                all_indices = torch.arange(
                    n_queries,
                    device=device,
                )
                remaining_mask = torch.ones(
                    n_queries,
                    dtype=torch.bool,
                    device=device,
                )
                remaining_mask[
                    category_indices[category]
                ] = False

                random_pool = all_indices[remaining_mask]
                random_fill = sample_indices(
                    random_pool,
                    remaining,
                )
                if random_fill.numel() > 0:
                    selected_parts.append(random_fill)

    if selected_parts:
        replace_idx = torch.cat(
            selected_parts,
            dim=0,
        )
    else:
        replace_idx = torch.empty(
            0,
            dtype=torch.long,
            device=device,
        )

    n_from_category = selected_counts[category]
    n_total_replaced = int(replace_idx.numel())
    n_from_fallback = (
        n_total_replaced - n_from_category
    )

    bev_out = bev_work.clone()

    if replace_idx.numel() > 0:
        historical_slice = hist_warped.index_select(
            1,
            replace_idx,
        )
        bev_out.index_copy_(
            1,
            replace_idx,
            historical_slice.to(bev_out.dtype),
        )
        valid_warp_fraction = float(
            valid_mask[replace_idx]
            .float()
            .mean()
            .item()
        )
    else:
        valid_warp_fraction = float('nan')

    if is_hw_first:
        bev_out = bev_out.permute(
            1,
            0,
            2,
        ).contiguous()

    info = {
        'category': category,
        'shortage_policy': shortage_policy,
        'N_requested': int(N),
        'N_available': int(n_available),
        'N_from_category': int(n_from_category),
        # Retained for compatibility with existing CSV/sweep code.
        'N_from_random': int(n_from_fallback),
        'N_total_replaced': int(n_total_replaced),
        'fill_shortage_with_random': bool(
            shortage_policy == 'global_random'
        ),
        'replaced_idx': replace_idx.cpu(),
        'valid_warp_frac': valid_warp_fraction,
        'tier_counts': {
            tier: int(selected_counts[tier])
            for tier in TIER_ORDER
        },
    }

    for tier in TIER_ORDER:
        info[f'N_{tier}'] = int(
            selected_counts[tier]
        )

    return bev_out, info

# ---------------------------------------------------------------------------
# 8. Persistence
# ---------------------------------------------------------------------------


SUB_METRICS = [
    'count',
    'mean_l2',
    'std_l2',
    'median_l2',
    'max_l2',
    'mean_l1',
    'mean_cos',
]


def save_stats_to_csv(
    stats_list: List[Dict],
    filepath: str = 'bev_change_stats.csv',
) -> None:
    """Append per-frame Figure 3 statistics to CSV."""
    if not stats_list:
        return

    fieldnames = ['frame'] + [
        f'{category}_{metric}'
        for category in STAT_KEYS
        for metric in SUB_METRICS
    ]
    write_header = not os.path.exists(filepath)

    with open(
        filepath,
        'a',
        newline='',
        encoding='utf-8',
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction='ignore',
        )

        if write_header:
            writer.writeheader()

        for stats_dict in stats_list:
            flat_row = {}

            if 'frame' in stats_dict:
                flat_row['frame'] = stats_dict['frame']

            for category in STAT_KEYS:
                if category not in stats_dict:
                    continue

                for metric in SUB_METRICS:
                    column_name = f'{category}_{metric}'
                    flat_row[column_name] = stats_dict[
                        category
                    ].get(
                        metric,
                        float('nan'),
                    )

            writer.writerow(flat_row)


def save_summary_to_csv(
    stats_list: List[Dict],
    filepath: str = 'bev_change_summary.csv',
) -> None:
    """Write the repository's frame-mean Figure 3 summary CSV."""
    if not stats_list:
        return

    n_frames = len(stats_list)
    row = {
        'frame': f'mean_of_{n_frames}_frames'
    }

    for category in STAT_KEYS:
        for metric in SUB_METRICS:
            column_name = f'{category}_{metric}'
            values = []

            for stats in stats_list:
                if (
                    category in stats
                    and metric in stats[category]
                ):
                    value = stats[category][metric]
                    if value == value:
                        values.append(value)

            row[column_name] = (
                float(sum(values) / len(values))
                if values
                else float('nan')
            )

    fieldnames = ['frame'] + [
        f'{category}_{metric}'
        for category in STAT_KEYS
        for metric in SUB_METRICS
    ]

    with open(
        filepath,
        'w',
        newline='',
        encoding='utf-8',
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction='ignore',
        )
        writer.writeheader()
        writer.writerow(row)
