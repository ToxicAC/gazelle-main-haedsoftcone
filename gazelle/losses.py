import math
import torch
import torch.nn.functional as F


def angular_soft_cone_loss(
    pred_heatmaps,
    gt_heatmaps,
    teacher_bboxes,
    gt_points,
    half_angle_deg=15.0,
    angular_power=2.0,
    gt_protect_threshold=0.0,
    protect_kernel=1,
    origin_ignore_px=2.0,
    eps=1e-6,
):
    """Progressive soft-cone angular regularizer.

    Args:
        pred_heatmaps: [B, H, W] sigmoid outputs.
        gt_heatmaps: [B, H, W] Gaussian GT heatmaps.
        teacher_bboxes: [B, 4] normalized stable bbox (before jitter/expansion).
        gt_points: [B, 2] normalized [x, y] GT gaze points.
        half_angle_deg: half-angle of the no-penalty cone (default 15 -> full 30).
        angular_power: controls growth rate outside cone (default 2).
        gt_protect_threshold: protect GT Gaussian support from penalty.
        protect_kernel: odd max-pool kernel to dilate GT protection region.
        origin_ignore_px: ignore radius around head center in output pixels.
        eps: numerical stability constant.

    Returns:
        loss_cone: scalar differentiable tensor.
        stats: dict of detached scalar tensors / Python floats.
        debug_maps: dict of angle_weight, penalty_weight, gt_protect_mask,
                     origin_mask, delta_angle.
    """
    assert pred_heatmaps.ndim == 3
    B, H, W = pred_heatmaps.shape
    assert gt_heatmaps.shape == pred_heatmaps.shape
    assert teacher_bboxes.shape == (B, 4)
    assert gt_points.shape == (B, 2)

    device = pred_heatmaps.device
    dtype = pred_heatmaps.dtype

    # --- normalized pixel-center grid ---
    grid_y, grid_x = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij",
    )
    px = (grid_x + 0.5) / float(W)  # [H, W]
    py = (grid_y + 0.5) / float(H)  # [H, W]

    # broadcast to [B, H, W]
    px = px.unsqueeze(0).expand(B, -1, -1)
    py = py.unsqueeze(0).expand(B, -1, -1)

    # --- head center from teacher bbox ---
    hx = (teacher_bboxes[:, 0] + teacher_bboxes[:, 2]) / 2.0  # [B]
    hy = (teacher_bboxes[:, 1] + teacher_bboxes[:, 3]) / 2.0  # [B]
    hx = hx.unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1]
    hy = hy.unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1]

    # --- GT direction (unit vector) ---
    gt_dx = gt_points[:, 0:1] - hx.view(B, 1)  # [B, 1]
    gt_dy = gt_points[:, 1:2] - hy.view(B, 1)  # [B, 1]
    gt_norm_raw = torch.sqrt(gt_dx ** 2 + gt_dy ** 2)
    gt_norm = gt_norm_raw.clamp_min(eps)
    ux = gt_dx / gt_norm  # [B, 1]
    uy = gt_dy / gt_norm  # [B, 1]
    ux = ux.unsqueeze(-1)  # [B, 1, 1]
    uy = uy.unsqueeze(-1)  # [B, 1, 1]

    # --- candidate direction (unit vector) ---
    pixel_dx = px - hx  # [B, H, W]
    pixel_dy = py - hy  # [B, H, W]
    pixel_norm = torch.sqrt(pixel_dx ** 2 + pixel_dy ** 2 + eps)
    vx = pixel_dx / pixel_norm  # [B, H, W]
    vy = pixel_dy / pixel_norm  # [B, H, W]

    # --- angle between GT direction and candidate direction ---
    dot = (ux * vx + uy * vy).clamp(-1.0, 1.0)  # [B, H, W]
    cross = ux * vy - uy * vx  # [B, H, W]
    delta_angle = torch.atan2(torch.abs(cross), dot)  # [B, H, W], range [0, pi]

    # --- progressive outside-cone penalty ---
    half_angle_rad = math.radians(half_angle_deg)
    excess_angle = F.relu(delta_angle - half_angle_rad)  # [B, H, W]

    angle_weight = (
        excess_angle / (math.pi - half_angle_rad + eps)
    ).pow(angular_power)
    angle_weight = angle_weight.clamp(0.0, 1.0)  # [B, H, W]

    # --- origin ignore mask ---
    origin_ignore_norm = origin_ignore_px / float(max(H, W))
    origin_mask = (pixel_norm >= origin_ignore_norm).to(dtype)  # [B, H, W]

    # --- GT support protection ---
    gt_protect_mask = (gt_heatmaps > gt_protect_threshold).to(dtype)  # [B, H, W]

    if protect_kernel > 1:
        assert protect_kernel % 2 == 1
        gt_protect_mask = F.max_pool2d(
            gt_protect_mask.unsqueeze(1),
            kernel_size=protect_kernel,
            stride=1,
            padding=protect_kernel // 2,
        ).squeeze(1)
    gt_protect_mask = gt_protect_mask.clamp(0.0, 1.0)

    # --- combined penalty weight ---
    penalty_weight = angle_weight * origin_mask * (1.0 - gt_protect_mask)  # [B, H, W]

    # --- weighted violation (pred_heatmaps MUST NOT be detached in numerator) ---
    weighted_violation = pred_heatmaps * penalty_weight  # [B, H, W]

    # --- normalizer (detached) ---
    normalizer = pred_heatmaps.detach().sum(dim=(-2, -1)).clamp_min(eps)  # [B]

    loss_per_sample = weighted_violation.sum(dim=(-2, -1)) / normalizer  # [B]

    # --- valid sample mask ---
    bbox_finite = torch.isfinite(teacher_bboxes).all(dim=-1)  # [B]
    gt_finite = torch.isfinite(gt_points).all(dim=-1)  # [B]
    gt_in_range = (
        (gt_points[:, 0] >= 0.0)
        & (gt_points[:, 0] <= 1.0)
        & (gt_points[:, 1] >= 0.0)
        & (gt_points[:, 1] <= 1.0)
    )  # [B]
    bbox_valid = (
        (teacher_bboxes[:, 0] < teacher_bboxes[:, 2])
        & (teacher_bboxes[:, 1] < teacher_bboxes[:, 3])
    )  # [B]
    gt_dir_valid = (gt_norm_raw.view(B) > eps)  # [B]

    valid_mask = (
        bbox_finite & gt_finite & gt_in_range & bbox_valid & gt_dir_valid
    )  # [B]

    valid_count = valid_mask.sum().clamp_min(1.0)

    # Always compute from loss_per_sample to keep graph connected
    loss_cone = (loss_per_sample * valid_mask.to(dtype)).sum() / valid_count

    # --- stats ---
    with torch.no_grad():
        valid_ratio = valid_mask.float().mean().item()

        valid_angle_w = angle_weight[valid_mask] if valid_mask.any() else angle_weight[:0]
        valid_penalty_w = penalty_weight[valid_mask] if valid_mask.any() else penalty_weight[:0]
        valid_violation = weighted_violation[valid_mask] if valid_mask.any() else weighted_violation[:0]

        mean_angle_weight = valid_angle_w.mean().item() if valid_angle_w.numel() > 0 else 0.0
        mean_penalty_weight = valid_penalty_w.mean().item() if valid_penalty_w.numel() > 0 else 0.0
        mean_weighted_violation = valid_violation.mean().item() if valid_violation.numel() > 0 else 0.0

        # peak violation ratio: how many valid samples have their heatmap peak outside the no-penalty cone
        peak_violation_ratio = 0.0
        if valid_mask.any():
            valid_preds = pred_heatmaps[valid_mask]  # [N, H, W]
            valid_angles = angle_weight[valid_mask]  # [N, H, W]
            flat_idx = valid_preds.flatten(start_dim=1).argmax(dim=1)  # [N]
            peak_angle_w = valid_angles.flatten(start_dim=1)[
                torch.arange(valid_angles.shape[0], device=device), flat_idx
            ]  # [N]
            peak_violation_ratio = (peak_angle_w > 0).float().mean().item()

    stats = {
        "cone_loss": loss_cone.item() if loss_cone.requires_grad or loss_cone.numel() == 1 else 0.0,
        "cone_valid_ratio": valid_ratio,
        "cone_mean_angle_weight": mean_angle_weight,
        "cone_mean_penalty_weight": mean_penalty_weight,
        "cone_mean_weighted_violation": mean_weighted_violation,
        "cone_peak_violation_ratio": peak_violation_ratio,
    }

    debug_maps = {
        "angle_weight": angle_weight.detach(),
        "penalty_weight": penalty_weight.detach(),
        "gt_protect_mask": gt_protect_mask.detach(),
        "origin_mask": origin_mask.detach(),
        "delta_angle": delta_angle.detach(),
    }

    return loss_cone, stats, debug_maps
