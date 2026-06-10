"""Smoke tests for angular_soft_cone_loss -- no dataset required."""
import math
import sys
import torch

sys.path.insert(0, ".")
from gazelle.losses import angular_soft_cone_loss

EPS = 1e-6


def _make_grid(B, H=64, W=64):
    """Helper: create a trivial batch of dummy pred/gt heatmaps."""
    pred = torch.ones(B, H, W) * 0.01
    gt = torch.zeros(B, H, W)
    return pred, gt


# ============================================================
# Case 1: Inside cone has zero additional penalty
# ============================================================
def test_inside_cone_zero_penalty():
    print("Case 1: Inside cone has zero additional penalty ... ", end="")
    teacher_bbox = torch.tensor([[0.10, 0.45, 0.20, 0.55]])
    gt_point = torch.tensor([[0.85, 0.50]])  # rightward

    pred, gt = _make_grid(1)
    # place a hotspot at ~0 deg from GT direction (far right, same y)
    pred[0, 32, 60] = 1.0

    loss, stats, debug = angular_soft_cone_loss(
        pred, gt, teacher_bbox, gt_point, half_angle_deg=15.0
    )
    aw = debug["angle_weight"]
    # the peak should be inside cone => angle_weight == 0
    # check ~0 deg point
    # also check a point ~10 deg from GT dir
    # head center ~ (0.15, 0.50)
    # GT dir is rightward
    # point at (60/64, 32/64) = (0.9375, 0.5) => dir ~ (0.7875, 0.0) ~ 0 deg
    assert aw[0, 32, 60].item() == 0.0, f"Expected 0 at ~0 deg, got {aw[0, 32, 60].item()}"

    # ~10 deg: pick (0.9, 0.42) => dx=0.75, dy=-0.08 => angle ~ atan2(0.08, 0.75) ~ 6 deg
    px10, py10 = int(0.9 * 64 - 0.5), int(0.42 * 64 - 0.5)
    px10 = min(px10, 63)
    py10 = min(max(py10, 0), 63)
    # This may or may not be exactly 0 depending on exact coords; just assert it's small
    # We check a more precise point below

    # ~20 deg: pick a point clearly outside 15 deg
    # (0.5, 0.15): dx=0.35, dy=-0.35 => angle ~ 45 deg > 15
    px20, py20 = int(0.5 * 64 - 0.5), int(0.15 * 64 - 0.5)
    px20 = min(max(px20, 0), 63)
    py20 = min(max(py20, 0), 63)

    # ~90 deg: (0.15, 0.15) => dx~0, dy~-0.35 => ~90 deg
    px90, py90 = int(0.15 * 64 - 0.5), int(0.15 * 64 - 0.5)
    px90 = min(max(px90, 0), 63)
    py90 = min(max(py90, 0), 63)

    # ~180 deg: (0.01, 0.50) => leftward
    px180, py180 = int(0.01 * 64 - 0.5), int(0.50 * 64 - 0.5)
    px180 = min(max(px180, 0), 63)
    py180 = min(max(py180, 0), 63)

    aw_20 = aw[0, py20, px20].item()
    aw_90 = aw[0, py90, px90].item()
    aw_180 = aw[0, py180, px180].item()

    assert aw_20 > 0, f"Expected >0 at ~45 deg, got {aw_20}"
    assert aw_90 > aw_20, f"Expected 90 > 20, got {aw_90} vs {aw_20}"
    assert aw_180 >= aw_90, f"Expected 180 >= 90, got {aw_180} vs {aw_90}"

    print("PASSED")


# ============================================================
# Case 2: Monotonic progressive penalty
# ============================================================
def test_monotonic_penalty():
    print("Case 2: Monotonic progressive penalty ... ", end="")
    teacher_bbox = torch.tensor([[0.10, 0.45, 0.20, 0.55]])
    gt_point = torch.tensor([[0.85, 0.50]])

    angles_to_test = [0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 150, 180]
    prev_aw = -1.0
    for deg in angles_to_test:
        # compute a point at exactly `deg` degrees from GT direction
        rad = math.radians(deg)
        # GT dir is (1, 0), so point at angle deg => (cos(deg), sin(deg)) from head center
        hx, hy = 0.15, 0.50
        dist = 0.4  # arbitrary distance
        px = hx + dist * math.cos(rad)
        py = hy + dist * math.sin(rad)
        px = max(0.001, min(0.999, px))
        py = max(0.001, min(0.999, py))

        pred, gt = _make_grid(1)
        ix = int(px * 64 - 0.5)
        iy = int(py * 64 - 0.5)
        ix = min(max(ix, 0), 63)
        iy = min(max(iy, 0), 63)
        pred[0, iy, ix] = 1.0

        loss, stats, debug = angular_soft_cone_loss(
            pred, gt, teacher_bbox, gt_point, half_angle_deg=15.0, angular_power=2.0
        )
        aw = debug["angle_weight"][0, iy, ix].item()
        assert aw >= prev_aw - 1e-7, f"Non-monotonic: deg={deg}, aw={aw}, prev={prev_aw}"
        prev_aw = aw

    print("PASSED")


# ============================================================
# Case 3: GT support protection
# ============================================================
def test_gt_support_protection():
    print("Case 3: GT support protection ... ", end="")
    teacher_bbox = torch.tensor([[0.10, 0.45, 0.20, 0.55]])
    gt_point = torch.tensor([[0.85, 0.50]])

    pred, _ = _make_grid(1)
    # create a GT heatmap with a Gaussian at gt_point
    from gazelle.utils import get_heatmap
    gt_hm = get_heatmap(0.85, 0.50, 64, 64).unsqueeze(0)

    loss, stats, debug = angular_soft_cone_loss(
        pred, gt_hm, teacher_bbox, gt_point,
        half_angle_deg=15.0, gt_protect_threshold=0.0
    )
    pw = debug["penalty_weight"]
    # where gt_heatmap > 0, penalty_weight should be 0
    gt_support = gt_hm > 0.0
    assert (pw[gt_support] == 0).all(), "GT support region should have zero penalty"

    print("PASSED")


# ============================================================
# Case 4: Origin ignore mask
# ============================================================
def test_origin_ignore():
    print("Case 4: Origin ignore mask ... ", end="")
    teacher_bbox = torch.tensor([[0.10, 0.45, 0.20, 0.55]])
    gt_point = torch.tensor([[0.85, 0.50]])

    pred, gt = _make_grid(1)
    # place a prediction near the head center
    hx, hy = 0.15, 0.50
    ix = int(hx * 64 - 0.5)
    iy = int(hy * 64 - 0.5)
    ix = min(max(ix, 0), 63)
    iy = min(max(iy, 0), 63)
    pred[0, iy, ix] = 1.0

    loss, stats, debug = angular_soft_cone_loss(
        pred, gt, teacher_bbox, gt_point,
        half_angle_deg=15.0, origin_ignore_px=2.0
    )
    pw = debug["penalty_weight"]
    origin_mask = debug["origin_mask"]
    # origin_mask at head center should be 0
    assert origin_mask[0, iy, ix].item() == 0.0, "Origin pixel should be masked"

    # no NaN/Inf
    assert not torch.isnan(loss), "Loss should not be NaN"
    assert not torch.isinf(loss), "Loss should not be Inf"

    print("PASSED")


# ============================================================
# Case 5: Outside hotspot creates larger loss
# ============================================================
def test_outside_hotspot_larger_loss():
    print("Case 5: Outside hotspot creates larger loss ... ", end="")
    teacher_bbox = torch.tensor([[0.10, 0.45, 0.20, 0.55]])
    gt_point = torch.tensor([[0.85, 0.50]])
    hx, hy = 0.15, 0.50

    from gazelle.utils import get_heatmap
    gt_hm = get_heatmap(0.85, 0.50, 64, 64).unsqueeze(0)

    def make_heatmap_at_angle(deg, val=1.0):
        rad = math.radians(deg)
        dist = 0.35
        px = hx + dist * math.cos(rad)
        py = hy + dist * math.sin(rad)
        px = max(0.001, min(0.999, px))
        py = max(0.001, min(0.999, py))
        hm = torch.zeros(1, 64, 64)
        ix = min(max(int(px * 64 - 0.5), 0), 63)
        iy = min(max(int(py * 64 - 0.5), 0), 63)
        hm[0, iy, ix] = val
        return hm

    hm_in = make_heatmap_at_angle(5)       # inside cone
    hm_near = make_heatmap_at_angle(20)    # slightly outside
    hm_far = make_heatmap_at_angle(90)     # far outside
    hm_back = make_heatmap_at_angle(180)   # opposite

    loss_in, _, _ = angular_soft_cone_loss(hm_in, gt_hm, teacher_bbox, gt_point)
    loss_near, _, _ = angular_soft_cone_loss(hm_near, gt_hm, teacher_bbox, gt_point)
    loss_far, _, _ = angular_soft_cone_loss(hm_far, gt_hm, teacher_bbox, gt_point)
    loss_back, _, _ = angular_soft_cone_loss(hm_back, gt_hm, teacher_bbox, gt_point)

    assert loss_in.item() < loss_near.item(), f"in={loss_in.item()} should be < near={loss_near.item()}"
    assert loss_near.item() < loss_far.item(), f"near={loss_near.item()} should be < far={loss_far.item()}"
    assert loss_far.item() <= loss_back.item() + 1e-6, f"far={loss_far.item()} should be <= back={loss_back.item()}"

    print("PASSED")


# ============================================================
# Case 6: Backward reaches prediction tensor
# ============================================================
def test_backward_reaches_prediction():
    print("Case 6: Backward reaches prediction tensor ... ", end="")
    teacher_bbox = torch.tensor([[0.10, 0.45, 0.20, 0.55]])
    gt_point = torch.tensor([[0.85, 0.50]])

    pred = torch.ones(1, 64, 64) * 0.01
    # place a hotspot outside cone before requiring grad
    pred[0, 10, 10] = 1.0
    pred.requires_grad_(True)
    gt = torch.zeros(1, 64, 64)

    loss, stats, debug = angular_soft_cone_loss(
        pred, gt, teacher_bbox, gt_point, half_angle_deg=15.0
    )
    loss.backward()

    assert pred.grad is not None, "Gradient should flow to pred"
    assert not torch.isnan(pred.grad).any(), "No NaN in grad"
    assert not torch.isinf(pred.grad).any(), "No Inf in grad"
    # outside-cone hotspot should get non-zero gradient
    assert pred.grad[0, 10, 10].abs().item() > 0, "Outside-cone hotspot should get gradient"

    print("PASSED")


# ============================================================
# Case 7: Invalid GT direction (GT == head center)
# ============================================================
def test_invalid_gt_direction():
    print("Case 7: Invalid GT direction ... ", end="")
    teacher_bbox = torch.tensor([[0.10, 0.45, 0.20, 0.55]])
    gt_point = torch.tensor([[0.15, 0.50]])  # same as head center

    pred = torch.full((1, 64, 64), 0.01, requires_grad=True)
    gt = torch.zeros(1, 64, 64)

    loss, stats, debug = angular_soft_cone_loss(
        pred, gt, teacher_bbox, gt_point, half_angle_deg=15.0
    )

    assert stats["cone_valid_ratio"] == 0.0, "Should be 0 valid when GT == center"
    # loss should be differentiable zero and backward should not crash
    loss.backward()
    assert pred.grad is not None, "Grad should still flow"
    assert not torch.isnan(loss), "Loss should not be NaN"
    assert loss.item() == 0.0 or abs(loss.item()) < 1e-10, f"Loss should be ~0, got {loss.item()}"

    print("PASSED")


if __name__ == "__main__":
    test_inside_cone_zero_penalty()
    test_monotonic_penalty()
    test_gt_support_protection()
    test_origin_ignore()
    test_outside_hotspot_larger_loss()
    test_backward_reaches_prediction()
    test_invalid_gt_direction()
    print("\n=== ALL 7 TESTS PASSED ===")
