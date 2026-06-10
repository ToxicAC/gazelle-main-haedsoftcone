import argparse
import csv
from datetime import datetime
import numpy as np
import os
import random
import torch
import torch.nn as nn

from gazelle.dataloader import GazeDataset, collate_fn
from gazelle.losses import angular_soft_cone_loss
from gazelle.model import get_gazelle_model
from gazelle.utils import gazefollow_auc, gazefollow_l2

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default="gazelle_dinov2_vitb14")
parser.add_argument('--data_path', type=str, default='/mnt/hdd/Dataset/gaze/gazefollow_extended')
parser.add_argument('--ckpt_save_dir', type=str, default='./experiments')
parser.add_argument('--exp_name', type=str, default='train_gazefollow')
parser.add_argument('--log_iter', type=int, default=10, help='how often to log loss during training')
parser.add_argument('--max_epochs', type=int, default=15)
parser.add_argument('--batch_size', type=int, default=60)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--n_workers', type=int, default=8)

# soft cone args
parser.add_argument('--lambda_cone', type=float, default=0.0)
parser.add_argument('--cone_half_angle_deg', type=float, default=15.0)
parser.add_argument('--cone_angular_power', type=float, default=2.0)
parser.add_argument('--cone_gt_protect_threshold', type=float, default=0.0)
parser.add_argument('--cone_protect_kernel', type=int, default=1)
parser.add_argument('--cone_origin_ignore_px', type=float, default=2.0)
parser.add_argument('--cone_start_epoch', type=int, default=2)
parser.add_argument('--cone_ramp_epochs', type=int, default=3)

# prompt bbox expansion args
parser.add_argument('--prompt_expand_x', type=float, default=0.0)
parser.add_argument('--prompt_expand_y', type=float, default=0.0)

# smoke test iteration limits
parser.add_argument('--max_train_iters', type=int, default=-1,
                    help='negative value means no train iteration limit')
parser.add_argument('--max_eval_iters', type=int, default=-1,
                    help='negative value means no eval iteration limit')

args = parser.parse_args()


def main():
    exp_dir = os.path.join(args.ckpt_save_dir, args.exp_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(exp_dir)

    # save config
    with open(os.path.join(exp_dir, "config.txt"), "w") as f:
        for k, v in sorted(vars(args).items()):
            f.write(f"{k}: {v}\n")

    # local CSV log
    train_log_path = os.path.join(exp_dir, "train_log.csv")
    eval_log_path = os.path.join(exp_dir, "eval_log.csv")

    train_log_fields = [
        "epoch", "iter", "loss_total", "loss_heatmap", "loss_cone",
        "lambda_cone_effective", "cone_valid_ratio", "cone_mean_angle_weight",
        "cone_mean_penalty_weight", "cone_mean_weighted_violation", "cone_peak_violation_ratio",
    ]
    eval_log_fields = ["epoch", "auc", "min_l2", "avg_l2"]

    with open(train_log_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=train_log_fields).writeheader()
    with open(eval_log_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=eval_log_fields).writeheader()

    model, transform = get_gazelle_model(args.model)
    model.cuda()

    for param in model.backbone.parameters(): # freeze backbone
        param.requires_grad = False
    print(f"Learnable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    train_dataset = GazeDataset(
        'gazefollow', args.data_path, 'train', transform,
        prompt_expand_x=args.prompt_expand_x,
        prompt_expand_y=args.prompt_expand_y,
    )
    train_dl = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=args.n_workers)
    eval_dataset = GazeDataset(
        'gazefollow', args.data_path, 'test', transform,
        prompt_expand_x=args.prompt_expand_x,
        prompt_expand_y=args.prompt_expand_y,
    )
    eval_dl = torch.utils.data.DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=args.n_workers)

    loss_fn = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs, eta_min=1e-7)

    best_min_l2 = 1.0
    best_epoch = None

    for epoch in range(args.max_epochs):
        # TRAIN EPOCH
        model.train()
        for cur_iter, batch in enumerate(train_dl):
            imgs, bboxes, teacher_bboxes, gazex, gazey, inout, heights, widths, heatmaps = batch

            optimizer.zero_grad()
            preds = model({"images": imgs.cuda(), "bboxes": [[bbox] for bbox in bboxes]})
            heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)

            heatmaps_cuda = heatmaps.cuda()
            loss_heatmap = loss_fn(heatmap_preds, heatmaps_cuda)

            if args.lambda_cone > 0:
                # compute warm-up coefficient for cone loss
                if epoch < args.cone_start_epoch:
                    lambda_cone_effective = 0.0
                elif args.cone_ramp_epochs <= 0:
                    lambda_cone_effective = args.lambda_cone
                else:
                    progress = min(1.0, float(epoch - args.cone_start_epoch + 1) / float(args.cone_ramp_epochs))
                    lambda_cone_effective = args.lambda_cone * progress

                gt_points = torch.tensor(
                    [[float(xs[0]), float(ys[0])] for xs, ys in zip(gazex, gazey)],
                    device=heatmap_preds.device,
                    dtype=heatmap_preds.dtype,
                )
                teacher_bbox_tensor = torch.tensor(
                    teacher_bboxes,
                    device=heatmap_preds.device,
                    dtype=heatmap_preds.dtype,
                )

                loss_cone, cone_stats, _ = angular_soft_cone_loss(
                    pred_heatmaps=heatmap_preds,
                    gt_heatmaps=heatmaps_cuda,
                    teacher_bboxes=teacher_bbox_tensor,
                    gt_points=gt_points,
                    half_angle_deg=args.cone_half_angle_deg,
                    angular_power=args.cone_angular_power,
                    gt_protect_threshold=args.cone_gt_protect_threshold,
                    protect_kernel=args.cone_protect_kernel,
                    origin_ignore_px=args.cone_origin_ignore_px,
                )
                loss_total = loss_heatmap + lambda_cone_effective * loss_cone
            else:
                loss_cone = torch.tensor(0.0)
                lambda_cone_effective = 0.0
                cone_stats = {
                    "cone_valid_ratio": 0.0,
                    "cone_mean_angle_weight": 0.0,
                    "cone_mean_penalty_weight": 0.0,
                    "cone_mean_weighted_violation": 0.0,
                    "cone_peak_violation_ratio": 0.0,
                }
                loss_total = loss_heatmap

            loss_total.backward()
            optimizer.step()

            if cur_iter % args.log_iter == 0:
                row = {
                    "epoch": epoch,
                    "iter": cur_iter,
                    "loss_total": round(loss_total.item(), 6),
                    "loss_heatmap": round(loss_heatmap.item(), 6),
                    "loss_cone": round(loss_cone.item(), 8),
                    "lambda_cone_effective": round(lambda_cone_effective, 6),
                    "cone_valid_ratio": round(cone_stats["cone_valid_ratio"], 4),
                    "cone_mean_angle_weight": round(cone_stats["cone_mean_angle_weight"], 6),
                    "cone_mean_penalty_weight": round(cone_stats["cone_mean_penalty_weight"], 6),
                    "cone_mean_weighted_violation": round(cone_stats["cone_mean_weighted_violation"], 8),
                    "cone_peak_violation_ratio": round(cone_stats["cone_peak_violation_ratio"], 4),
                }
                with open(train_log_path, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=train_log_fields).writerow(row)
                print("TRAIN EPOCH {}, iter {}/{}, loss_total={}, loss_heatmap={}, loss_cone={}, lambda_cone_eff={}".format(
                    epoch, cur_iter, len(train_dl),
                    round(loss_total.item(), 4), round(loss_heatmap.item(), 4),
                    round(loss_cone.item(), 6), round(lambda_cone_effective, 4)))

            if args.max_train_iters >= 0 and cur_iter + 1 >= args.max_train_iters:
                break

        scheduler.step()

        ckpt_path = os.path.join(exp_dir, 'epoch_{}.pt'.format(epoch))
        torch.save(model.get_gazelle_state_dict(), ckpt_path)
        print("Saved checkpoint to {}".format(ckpt_path))

        # EVAL EPOCH
        print("Running evaluation")
        model.eval()
        avg_l2s = []
        min_l2s = []
        aucs = []
        for cur_iter, batch in enumerate(eval_dl):
            imgs, bboxes, gazex, gazey, inout, heights, widths = batch

            with torch.no_grad():
                preds = model({"images": imgs.cuda(), "bboxes": [[bbox] for bbox in bboxes]})

            heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)
            for i in range(heatmap_preds.shape[0]):
                auc = gazefollow_auc(heatmap_preds[i], gazex[i], gazey[i], heights[i], widths[i])
                avg_l2, min_l2 = gazefollow_l2(heatmap_preds[i], gazex[i], gazey[i])
                aucs.append(auc)
                avg_l2s.append(avg_l2)
                min_l2s.append(min_l2)

            if args.max_eval_iters >= 0 and cur_iter + 1 >= args.max_eval_iters:
                break

        epoch_avg_l2 = np.mean(avg_l2s)
        epoch_min_l2 = np.mean(min_l2s)
        epoch_auc = np.mean(aucs)

        eval_row = {"epoch": epoch, "auc": round(epoch_auc, 6), "min_l2": round(epoch_min_l2, 6), "avg_l2": round(epoch_avg_l2, 6)}
        with open(eval_log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=eval_log_fields).writerow(eval_row)
        print("EVAL EPOCH {}: AUC={}, Min L2={}, Avg L2={}".format(epoch, round(epoch_auc, 4), round(epoch_min_l2, 4), round(epoch_avg_l2, 4)))

        if epoch_min_l2 < best_min_l2:
            best_min_l2 = epoch_min_l2
            best_epoch = epoch

    print("Completed training. Best Min L2 of {} obtained at epoch {}".format(round(best_min_l2, 4), best_epoch))
    print("Logs saved to: {}".format(exp_dir))

if __name__ == '__main__':
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    main()
