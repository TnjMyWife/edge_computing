#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import tifffile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eo_disaster_agents.tools.flood import FloodTools
from eo_disaster_agents.utils import normalize01, save_binary_mask, save_prediction_gt_comparison, save_segmentation_overlay


def load_senforflood_s1(path: str) -> dict[str, np.ndarray]:
    """把 SenForFlood HxWx4 Sentinel-1 TIFF 转成 FloodTools 需要的字典。"""
    arr = tifffile.imread(path).astype(np.float32)
    if arr.ndim != 3 or arr.shape[-1] < 3:
        raise ValueError(f"{path} 不是预期的 HxWx4 Sentinel-1 TIFF")
    return {"VV": arr[..., 0], "VH": arr[..., 1], "ratio": arr[..., 2]}


def flood_base_rgb(s1: dict[str, np.ndarray]) -> np.ndarray:
    """和 FloodTools 保持一致的 SAR 伪彩色底图。"""
    return np.dstack([normalize01(s1["VV"]), normalize01(s1["VH"]), normalize01(s1["ratio"])])


def main() -> None:
    parser = argparse.ArgumentParser(description="在 SenForFlood CSV 上测试训练好的 flood 检测工具。")
    parser.add_argument("--csv", required=True, help="prepare_senforflood_indexes.py 生成的验证 CSV。")
    parser.add_argument("--checkpoint", required=True, help="训练好的 flood_deeplabv3.pt。")
    parser.add_argument("--visualization_dir", default="", help="可选：保存 flood mask/叠加图的目录。")
    parser.add_argument("--limit", type=int, default=20, help="最多测试多少个样本，默认 20。")
    args = parser.parse_args()

    tool = FloodTools(args.checkpoint or None, visualization_dir=args.visualization_dir or None)
    rows = []
    with Path(args.csv).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
            if len(rows) >= args.limit:
                break

    for row in rows:
        if args.visualization_dir:
            safe_event = row["event"].replace("/", "_")
            tool.visualization_dir = Path(args.visualization_dir) / f"{safe_event}_{row['patch_id']}"
        s1 = load_senforflood_s1(row["s1_path"])
        output = tool.ml_flood_segmentation(s1)
        if args.visualization_dir:
            gt = tifffile.imread(row["mask_path"]).astype(np.uint8)
            gt_flood = gt == 1
            gt_permanent_water = gt == 2
            pred_mask_path = output.get("visualization", {}).get("flood_mask_png", "")
            if pred_mask_path:
                from PIL import Image

                pred_flood = np.asarray(Image.open(pred_mask_path).convert("L")) > 0
            else:
                pred_flood = np.zeros_like(gt_flood)
            vis_dir = tool.visualization_dir / "flood"
            save_binary_mask(vis_dir / "gt_flood_mask.png", gt_flood)
            save_binary_mask(vis_dir / "gt_permanent_water_mask.png", gt_permanent_water)
            save_segmentation_overlay(
                vis_dir / "gt_flood_permanent_water_overlay.png",
                flood_base_rgb(s1),
                [
                    # GT 中 2 表示永久水域，蓝色显示；1 表示临时洪水，绿色显示。
                    (gt_permanent_water, (0, 136, 255)),
                    (gt_flood, (0, 220, 80)),
                ],
            )
            save_prediction_gt_comparison(
                vis_dir / "ml_flood_gt_pred_comparison.png",
                flood_base_rgb(s1),
                gt_flood,
                pred_flood,
                (0, 220, 80),
                (0, 136, 255),
            )
        print(
            row["event"],
            row["patch_id"],
            f"decision={output.get('decision', 'unknown')}",
            f"flood_area_km2={output.get('flood_area_km2', output['area_km2'])}",
            f"positive_pixels={output['positive_pixels']}",
            f"checkpoint={args.checkpoint}",
        )


if __name__ == "__main__":
    main()
