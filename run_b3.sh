#!/bin/bash
python scripts/train_gazefollow.py \
    --model gazelle_dinov2_vitb14 \
    --lambda_cone 0.05 \
    --cone_half_angle_deg 15 \
    --cone_angular_power 2 \
    --cone_start_epoch 2 \
    --cone_ramp_epochs 3 \
    --prompt_expand_x 0.1 \
    --prompt_expand_y 0.1 \
    --exp_name soft_cone_half15_bbox_expand10
