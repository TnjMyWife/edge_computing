#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np

try:
    import tifffile
except ImportError:
    tifffile = None


def annotation_to_image_path(annotation_path: Path, image_dir: Path) -> Path:
    """由 mask 文件名推导对应的 256x256 Sentinel-2 patch 文件名。"""
    image_name = annotation_path.name.replace("_maskf_", "_")
    return image_dir / image_name


def scene_id_from_name(path: Path) -> str:
    """从 `T39TWN_20200823T072619_20m_stack_maskf_p00307.tif` 中取场景 ID。"""
    return path.name.split("_20m_stack")[0]


def count_positive_pixels(mask_path: Path) -> int:
    if tifffile is None:
        raise ImportError("统计 mask 需要安装 tifffile：python -m pip install tifffile")
    return int(np.count_nonzero(tifffile.imread(mask_path)))


def collect_rows(root: Path, check_shape: bool) -> list[dict[str, str]]:
    """扫描 Sentinel-2 manual_annotated 数据，配对影像和人工火点 mask。"""
    image_dir = root / "gdal_croped_full" / "imgs_256_with_nodata"
    annotation_dir = root / "gdal_croped_full" / "annotations"
    rows = []
    skipped = 0
    for mask_path in sorted(annotation_dir.glob("*.tif")):
        img_path = annotation_to_image_path(mask_path, image_dir)
        if not img_path.exists():
            skipped += 1
            continue
        positive_pixels = count_positive_pixels(mask_path)
        if check_shape:
            if tifffile is None:
                raise ImportError("使用 --check_shape 需要安装 tifffile：python -m pip install tifffile")
            image = tifffile.imread(img_path)
            mask = tifffile.imread(mask_path)
            if image.ndim != 3 or image.shape[-1] < 6 or mask.ndim != 2 or image.shape[:2] != mask.shape:
                skipped += 1
                continue
        rows.append(
            {
                "scene": scene_id_from_name(mask_path),
                "patch": mask_path.stem.rsplit("_", 1)[-1],
                "img_path": str(img_path.resolve()),
                "mask_path": str(mask_path.resolve()),
                "positive_pixels": str(positive_pixels),
            }
        )
    print(f"找到 {len(rows)} 个 Sentinel-2 fire 样本，跳过 {skipped} 个无法配对/坏样本。")
    return rows


def split_by_scene(rows: list[dict[str, str]], val_ratio: float, seed: int) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    scenes = sorted({row["scene"] for row in rows})
    rng = random.Random(seed)
    rng.shuffle(scenes)
    val_count = max(1, int(round(len(scenes) * val_ratio))) if scenes else 0
    val_scenes = set(scenes[:val_count])
    train_rows = [row for row in rows if row["scene"] not in val_scenes]
    val_rows = [row for row in rows if row["scene"] in val_scenes]
    return train_rows, val_rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["scene", "patch", "img_path", "mask_path", "positive_pixels"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    positives = sum(1 for row in rows if int(row["positive_pixels"]) > 0)
    print(f"已写入 {len(rows)} 行到 {path.resolve()}，其中 GT 有火 {positives} 个。")


def main() -> None:
    parser = argparse.ArgumentParser(description="从 Sentinel-2 manual_annotated 256x256 数据构建 wildfire 训练索引。")
    parser.add_argument("--root", required=True, help="manual_annotated 根目录，例如 data/raw/Sentinel2/manual_annotated。")
    parser.add_argument("--output", required=True, help="输出训练 CSV 路径。")
    parser.add_argument("--val_output", default="", help="可选：输出验证 CSV 路径。")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="验证 scene 比例，默认 0.2。")
    parser.add_argument("--seed", type=int, default=42, help="scene 划分随机种子。")
    parser.add_argument("--check_shape", action="store_true", help="读取 TIFF 检查影像/mask 尺寸，会稍慢。")
    args = parser.parse_args()

    rows = collect_rows(Path(args.root), args.check_shape)
    if args.val_output:
        train_rows, val_rows = split_by_scene(rows, args.val_ratio, args.seed)
        write_csv(Path(args.output), train_rows)
        write_csv(Path(args.val_output), val_rows)
    else:
        write_csv(Path(args.output), rows)


if __name__ == "__main__":
    main()
