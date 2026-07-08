#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eo_disaster_agents.training.datasets import NPZSegmentationDataset
from eo_disaster_agents.training.segmentation_model import build_deeplabv3_resnet50, save_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练火灾/洪水专业智能体使用的分割工具。")
    parser.add_argument("--task", choices=["wildfire", "flood"], required=True)
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--wildfire_positive_weight", type=float, default=30.0, help="wildfire 有火样本过采样权重。")
    parser.add_argument("--wildfire_fire_class_weight", type=float, default=20.0, help="wildfire 火点类别 CE loss 权重。")
    parser.add_argument("--dice_weight", type=float, default=1.0, help="二分类任务 Dice loss 权重，默认 1.0。")
    parser.add_argument("--flood_patch_size", type=int, default=256, help="flood 训练滑窗大小，默认 256。")
    parser.add_argument("--flood_stride", type=int, default=128, help="flood 训练滑窗步长，默认 128。")
    return parser.parse_args()


def binary_dice_loss(logits: torch.Tensor, masks: torch.Tensor, class_index: int = 1, eps: float = 1e-6) -> torch.Tensor:
    """火点这类小目标用 Dice 约束，避免模型只学背景。"""
    probs = torch.softmax(logits, dim=1)[:, class_index]
    target = (masks == class_index).float()
    intersection = torch.sum(probs * target, dim=(1, 2))
    denom = torch.sum(probs, dim=(1, 2)) + torch.sum(target, dim=(1, 2))
    dice = (2.0 * intersection + eps) / (denom + eps)
    return 1.0 - dice.mean()


def segmentation_metrics(model: nn.Module, loader: DataLoader, device: torch.device, positive_class: int = 1) -> dict[str, float]:
    model.eval()
    correct = 0
    total = 0
    tp = 0
    fp = 0
    fn = 0
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)["out"]
            pred = logits.argmax(dim=1)
            correct += int((pred == masks).sum().item())
            total += int(masks.numel())
            pred_pos = pred == positive_class
            mask_pos = masks == positive_class
            tp += int((pred_pos & mask_pos).sum().item())
            fp += int((pred_pos & ~mask_pos).sum().item())
            fn += int((~pred_pos & mask_pos).sum().item())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2.0 * precision * recall) / max(precision + recall, 1e-12)
    iou = tp / max(tp + fp + fn, 1)
    return {
        "pixel_acc": correct / max(total, 1),
        "positive_precision": precision,
        "positive_recall": recall,
        "positive_f1": f1,
        "positive_iou": iou,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("训练分割工具必须使用 GPU/CUDA；当前环境未检测到可用 CUDA 设备。")

    # 论文中的 wildfire ML 工具使用 B8/B11/B12 三通道；这里用 B8A 近似 B8/NIR。
    channel_keys = ["B8A", "B11", "B12"] if args.task == "wildfire" else ["VV", "VH", "ratio"]
    num_classes = 2 if args.task == "wildfire" else 3
    patch_size = args.flood_patch_size if args.task == "flood" else None
    stride = args.flood_stride if args.task == "flood" else None
    train_ds = NPZSegmentationDataset(args.train_csv, channel_keys, patch_size=patch_size, stride=stride)
    sampler = None
    shuffle = True
    if args.task == "wildfire":
        weights = [train_ds.sample_weight(i, args.wildfire_positive_weight) for i in range(len(train_ds))]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        shuffle = False
        print(f"wildfire 正样本过采样权重：{args.wildfire_positive_weight}")
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=args.num_workers,
    )
    val_loader = None
    if args.val_csv:
        val_ds = NPZSegmentationDataset(args.val_csv, channel_keys, patch_size=patch_size, stride=stride)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = torch.device("cuda")
    print(f"使用 GPU 训练：{torch.cuda.get_device_name(device)}")
    model = build_deeplabv3_resnet50(in_channels=len(channel_keys), num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    class_weights = None
    if args.task == "wildfire":
        class_weights = torch.tensor([1.0, args.wildfire_fire_class_weight], dtype=torch.float32, device=device)
        print(f"wildfire 火点类别 CE 权重：{args.wildfire_fire_class_weight}")
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    best_score = -1.0
    best_metrics: dict[str, float] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        progress = tqdm(train_loader, desc=f"{args.task} 轮次 {epoch}/{args.epochs}")
        for images, masks in progress:
            images = images.to(device)
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)["out"]
            loss = criterion(logits, masks)
            if args.task == "wildfire" and args.dice_weight > 0:
                loss = loss + args.dice_weight * binary_dice_loss(logits, masks, class_index=1)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            progress.set_postfix(loss=round(float(loss.item()), 4))
        message = f"epoch={epoch} loss={total_loss / max(len(train_loader), 1):.4f}"
        if val_loader is not None:
            metrics = segmentation_metrics(model, val_loader, device, positive_class=1)
            message += (
                f" val_acc={metrics['pixel_acc']:.4f}"
                f" val_pos_iou={metrics['positive_iou']:.4f}"
                f" val_pos_f1={metrics['positive_f1']:.4f}"
                f" val_pos_recall={metrics['positive_recall']:.4f}"
            )
            score = metrics["positive_f1"] if args.task == "wildfire" else metrics["positive_iou"]
            if score > best_score:
                best_score = score
                best_metrics = metrics
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                save_checkpoint(
                    args.output,
                    model,
                    checkpoint_metadata(args, channel_keys, num_classes, device, best_metrics, epoch),
                )
                message += " [best]"
        print(message)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if val_loader is None:
        save_checkpoint(
            args.output,
            model,
            checkpoint_metadata(args, channel_keys, num_classes, device, best_metrics, args.epochs),
        )
    print(f"checkpoint 已保存到 {Path(args.output).resolve()}")


def checkpoint_metadata(
    args: argparse.Namespace,
    channel_keys: list[str],
    num_classes: int,
    device: torch.device,
    best_metrics: dict[str, float] | None,
    epoch: int,
) -> dict:
    metadata = {
        "task": args.task,
        "channel_keys": channel_keys,
        "in_channels": len(channel_keys),
        "num_classes": num_classes,
        "architecture": "deeplabv3_resnet50",
        "train_device": "cuda",
        "cuda_device_name": torch.cuda.get_device_name(device),
        "best_epoch": epoch,
        "best_metrics": best_metrics or {},
    }
    if args.task == "wildfire":
        metadata.update(
            {
                "positive_sample_weight": args.wildfire_positive_weight,
                "fire_class_weight": args.wildfire_fire_class_weight,
                "dice_weight": args.dice_weight,
                "checkpoint_selection_metric": "positive_f1",
            }
        )
    if args.task == "flood":
        metadata.update(
            {
                "patch_size": args.flood_patch_size,
                "stride": args.flood_stride,
                "postprocess": (
                    "keep 3-class logits, convert class 1 to binary flood; "
                    "class 2 permanent water is non-flood"
                ),
            }
        )
    return metadata


if __name__ == "__main__":
    main()
