"""Visualize angular soft cone penalty maps for different half-angle settings."""
import argparse
import math
import sys
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

sys.path.insert(0, ".")
from gazelle.losses import angular_soft_cone_loss
from gazelle.utils import get_heatmap


def visualize(args):
    H, W = 64, 64
    teacher_bbox = torch.tensor([[0.10, 0.45, 0.20, 0.55]])
    gt_point = torch.tensor([[0.85, 0.50]])

    # head center
    hx = (0.10 + 0.20) / 2  # 0.15
    hy = (0.45 + 0.55) / 2  # 0.50

    # GT direction
    gt_dx = 0.85 - hx
    gt_dy = 0.50 - hy
    gt_angle = math.atan2(gt_dy, gt_dx)

    # dummy prediction (uniform)
    pred = torch.ones(1, H, W) * 0.01

    # GT heatmap
    gt_hm = get_heatmap(0.85, 0.50, H, W).unsqueeze(0)

    loss, stats, debug = angular_soft_cone_loss(
        pred, gt_hm, teacher_bbox, gt_point,
        half_angle_deg=args.half_angle_deg,
        angular_power=args.angular_power,
    )

    aw = debug["angle_weight"][0].numpy()
    pw = debug["penalty_weight"][0].numpy()
    om = debug["origin_mask"][0].numpy()
    gpm = debug["gt_protect_mask"][0].numpy()
    da = debug["delta_angle"][0].numpy()

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 1. angle_weight
    im0 = axes[0, 0].imshow(aw, cmap="hot", vmin=0, vmax=1, origin="upper")
    axes[0, 0].set_title("angle_weight")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    # 2. penalty_weight
    im1 = axes[0, 1].imshow(pw, cmap="hot", vmin=0, vmax=pw.max() if pw.max() > 0 else 1, origin="upper")
    axes[0, 1].set_title("penalty_weight")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    # 3. delta_angle (degrees)
    im2 = axes[0, 2].imshow(np.degrees(da), cmap="viridis", origin="upper")
    axes[0, 2].set_title("delta_angle (degrees)")
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046)

    # 4. GT protect mask
    axes[1, 0].imshow(gpm, cmap="gray", vmin=0, vmax=1, origin="upper")
    axes[1, 0].set_title("gt_protect_mask")

    # 5. origin mask
    axes[1, 1].imshow(om, cmap="gray", vmin=0, vmax=1, origin="upper")
    axes[1, 1].set_title("origin_mask")

    # 6. combined: angle_weight overlay with cone boundaries
    axes[1, 2].imshow(aw, cmap="hot", vmin=0, vmax=1, origin="upper")
    # draw teacher bbox
    rect = patches.Rectangle(
        (0.10 * W, 0.45 * H), (0.20 - 0.10) * W, (0.55 - 0.45) * H,
        linewidth=2, edgecolor='lime', facecolor='none'
    )
    axes[1, 2].add_patch(rect)
    # head center
    axes[1, 2].plot(hx * W, hy * H, 'g+', markersize=12, markeredgewidth=2)
    # GT point
    axes[1, 2].plot(0.85 * W, 0.50 * H, 'y*', markersize=12)
    # center ray
    ray_len = 0.4 * W
    axes[1, 2].annotate(
        '', xy=(hx * W + ray_len * math.cos(gt_angle), hy * H + ray_len * math.sin(gt_angle)),
        xytext=(hx * W, hy * H),
        arrowprops=dict(arrowstyle='->', color='yellow', lw=2)
    )
    # cone boundaries
    half_rad = math.radians(args.half_angle_deg)
    for sign, color in [(-1, 'cyan'), (1, 'cyan')]:
        angle = gt_angle + sign * half_rad
        axes[1, 2].annotate(
            '', xy=(hx * W + ray_len * math.cos(angle), hy * H + ray_len * math.sin(angle)),
            xytext=(hx * W, hy * H),
            arrowprops=dict(arrowstyle='->', color=color, lw=1, linestyle='dashed')
        )
    axes[1, 2].set_title(f"cone overlay (half={args.half_angle_deg}°, pow={args.angular_power})")

    for ax in axes.flat:
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)

    fig.suptitle(
        f"Angular Soft Cone: half_angle={args.half_angle_deg}°, angular_power={args.angular_power}\n"
        f"Full cone width = {2 * args.half_angle_deg}°, loss={loss.item():.6f}",
        fontsize=14,
    )
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    print(f"Saved visualization to {args.output}")

    # verify inside-cone penalty is exactly zero
    inside_mask = aw == 0.0
    print(f"  Inside-cone pixels (angle_weight==0): {inside_mask.sum()}/{H*W}")
    print(f"  Outside-cone pixels (angle_weight>0): {(~inside_mask).sum()}/{H*W}")
    print(f"  Max angle_weight: {aw.max():.4f}")
    print(f"  Loss: {loss.item():.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--half_angle_deg", type=float, default=15.0)
    parser.add_argument("--angular_power", type=float, default=2.0)
    parser.add_argument("--output", type=str, default="cone_visualization.png")
    args = parser.parse_args()
    visualize(args)
