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

from eo_disaster_agents.tools.wildfire import WildfireTools, prepare_s2_bands
from eo_disaster_agents.utils import save_binary_mask, save_prediction_gt_comparison, save_segmentation_overlay


SENTINEL2_FIRE_BAND_INDEX = {
    "B02": 0,
    "B03": 1,
    "B04": 2,
    "B8A": 3,
    "B08": 3,
    "B11": 4,
    "B12": 5,
}

def load_sentinel2_fire_tiff(img_path: str, mask_path: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """读取新的 Sentinel-2 manual_annotated 256x256 火点样本。"""
    image = tifffile.imread(img_path).astype(np.float32)
    if image.ndim != 3 or image.shape[-1] < 6:
        raise ValueError(f"{img_path} 不是预期的 HxWx6 Sentinel-2 TIFF")
    s2 = {band: image[..., index].astype(np.float32) for band, index in SENTINEL2_FIRE_BAND_INDEX.items()}
    label = (tifffile.imread(mask_path) > 0).astype(np.uint8)
    return s2, label


def load_sample(row: dict[str, str]) -> tuple[str, str, dict[str, np.ndarray], np.ndarray]:
    """读取 Sentinel-2 manual_annotated TIFF 样本。"""
    img_path = Path(row["img_path"])
    s2, label = load_sentinel2_fire_tiff(row["img_path"], row["mask_path"])
    sample_group = row.get("scene", img_path.stem.split("_20m_stack")[0])
    sample_name = row.get("patch", img_path.stem)
    return sample_group, sample_name, s2, label


def fire_pixel_count(row: dict[str, str]) -> int:
    """快速判断样本是否包含人工标注火点。"""
    if (row.get("positive_pixels") or "").strip():
        return int(row["positive_pixels"])
    if (row.get("mask_path") or "").strip():
        return int(np.count_nonzero(tifffile.imread(row["mask_path"])))
    raise KeyError("wildfire CSV 必须包含 mask_path")


def load_binary_png(path: str, shape: tuple[int, int]) -> np.ndarray:
    """读取工具保存的黑白 mask；没有路径时返回全 0，避免测试可视化中断。"""
    if not path:
        return np.zeros(shape, dtype=bool)
    from PIL import Image

    return np.asarray(Image.open(path).convert("L")) > 0


def main() -> None:
    parser = argparse.ArgumentParser(description="在 Sentinel-2 fire CSV 上测试训练好的 wildfire 检测工具。")
    parser.add_argument("--csv", required=True, help="prepare_sentinel2_fire_indexes.py 生成的验证 CSV。")
    parser.add_argument("--checkpoint", required=True, help="训练好的 wildfire_deeplabv3.pt。")
    parser.add_argument("--visualization_dir", default="", help="可选：保存 wildfire mask/叠加图的目录。")
    parser.add_argument("--limit", type=int, default=20, help="最多测试多少个样本，默认 20。")
    parser.add_argument("--min_gt_pixels", type=int, default=1, help="只测试 GT 火点像素不少于该值的样本，默认 1。")
    parser.add_argument("--include_empty", action="store_true", help="同时测试 GT 无火样本；默认只测试 GT 有火样本。")
    args = parser.parse_args()

    tool = WildfireTools(args.checkpoint or None, visualization_dir=args.visualization_dir or None)
    rows = []
    scanned = 0
    skipped_empty = 0
    with Path(args.csv).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            scanned += 1
            gt_pixels = fire_pixel_count(row)
            if not args.include_empty and gt_pixels < args.min_gt_pixels:
                skipped_empty += 1
                continue
            rows.append(row)
            if len(rows) >= args.limit:
                break
    print(f"已选择 {len(rows)} 个样本；扫描 {scanned} 行，跳过 GT 无火样本 {skipped_empty} 个。")

    for row in rows:
        sample_group, sample_name, s2, label = load_sample(row)
        if args.visualization_dir:
            tool.visualization_dir = Path(args.visualization_dir) / f"{sample_group}_{sample_name}"

        outputs = tool.run_all(s2)
        ml_output = outputs["ml_active_fire"]
        index_output = outputs["index_active_fire"]
        burned_output = outputs["burned_area"]
        gt_pixels = int(np.count_nonzero(label))

        if args.visualization_dir:
            bands = prepare_s2_bands(s2)
            # 火点检测使用 B12/B11/B8A 假彩色作为底图，比自然色更容易看清明火。
            base_rgb = np.dstack([bands["B12"], bands["B11"], bands["B08"]])
            gt_mask = label > 0
            pred_mask_path = ml_output.get("visualization", {}).get("mask_png", "")
            if pred_mask_path:
                from PIL import Image

                pred_mask = np.asarray(Image.open(pred_mask_path).convert("L")) > 0
            else:
                pred_mask = np.zeros_like(gt_mask)
            vis_dir = tool.visualization_dir / "wildfire"
            save_binary_mask(vis_dir / "gt_fire_mask.png", gt_mask)
            save_prediction_gt_comparison(
                vis_dir / "ml_active_fire_gt_pred_comparison.png",
                base_rgb,
                gt_mask,
                pred_mask,
                (0, 220, 80),
                (255, 48, 32),
            )
            index_mask = load_binary_png(index_output.get("visualization", {}).get("mask_png", ""), gt_mask.shape)
            burned_mask = load_binary_png(burned_output.get("visualization", {}).get("mask_png", ""), gt_mask.shape)
            save_segmentation_overlay(
                vis_dir / "index_active_and_burned_overlay.png",
                base_rgb,
                [
                    # 黄色表示指数法检测到的活动火点，深灰表示 burned/hot evidence 区域。
                    (index_mask, (255, 186, 0)),
                    (burned_mask, (80, 80, 80)),
                ],
            )

        print(
            sample_group,
            sample_name,
            f"gt_fire_pixels={gt_pixels}",
            f"ml_decision={ml_output.get('decision', 'unknown')}",
            f"ml_area_km2={ml_output.get('active_fire_area_km2', ml_output['area_km2'])}",
            f"ml_pixels={ml_output['positive_pixels']}",
            f"index_pixels={index_output['positive_pixels']}",
            f"burned_pixels={burned_output['positive_pixels']}",
            f"checkpoint={args.checkpoint}",
        )


if __name__ == "__main__":
    main()
