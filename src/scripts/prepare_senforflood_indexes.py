#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path

try:
    import tifffile
except ImportError:
    tifffile = None


ID_RE = re.compile(r"^(\d+)_")


def tile_id(path: Path) -> str | None:
    """从 `000123_s1_during_flood.tif` 这类文件名中取 patch 编号。"""
    match = ID_RE.match(path.name)
    return match.group(1) if match else None


def indexed_tifs(folder: Path) -> dict[str, Path]:
    """把一个子目录下的 TIFF 按 patch 编号建立索引。"""
    if not folder.exists():
        return {}
    rows: dict[str, Path] = {}
    for path in sorted(folder.glob("*.tif")):
        patch_id = tile_id(path)
        if patch_id is not None:
            rows[patch_id] = path
    return rows


def valid_pair(s1_path: Path, mask_path: Path, check_shape: bool) -> bool:
    """可选检查 S1 和 mask 的尺寸，避免坏样本进训练 CSV。"""
    if not check_shape:
        return True
    if tifffile is None:
        raise ImportError("使用 --check_shape 需要安装 tifffile：python -m pip install tifffile")
    s1 = tifffile.imread(s1_path)
    mask = tifffile.imread(mask_path)
    return s1.ndim == 3 and s1.shape[-1] >= 3 and mask.ndim == 2 and s1.shape[:2] == mask.shape


def collect_rows(root: Path, check_shape: bool) -> list[dict[str, str]]:
    """扫描 SenForFlood 事件目录，配对 during-flood S1、flood_mask 和可选 terrain/LULC。"""
    rows = []
    skipped_events = 0
    skipped_pairs = 0

    for s1_dir in sorted(root.rglob("s1_during_flood")):
        event_dir = s1_dir.parent
        s1_index = indexed_tifs(s1_dir)
        mask_index = indexed_tifs(event_dir / "flood_mask")
        lulc_index = indexed_tifs(event_dir / "LULC")
        terrain_index = indexed_tifs(event_dir / "terrain")

        common_ids = sorted(set(s1_index) & set(mask_index))
        if not common_ids:
            skipped_events += 1
            continue

        for patch_id in common_ids:
            s1_path = s1_index[patch_id]
            mask_path = mask_index[patch_id]
            if not valid_pair(s1_path, mask_path, check_shape):
                skipped_pairs += 1
                continue
            rows.append(
                {
                    "event": str(event_dir.relative_to(root)),
                    "patch_id": patch_id,
                    "s1_path": str(s1_path.resolve()),
                    "mask_path": str(mask_path.resolve()),
                    # 这两列训练时暂不强制使用；保留给后续加地形/土地覆盖特征。
                    "terrain_path": str(terrain_index.get(patch_id, "")),
                    "lulc_path": str(lulc_index.get(patch_id, "")),
                }
            )

    print(f"找到 {len(rows)} 个 S1/mask 训练样本，跳过 {skipped_events} 个无标签事件，跳过 {skipped_pairs} 个坏样本。")
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["event", "patch_id", "s1_path", "mask_path", "terrain_path", "lulc_path"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"已写入 {len(rows)} 行到 {path.resolve()}")


def split_by_event(rows: list[dict[str, str]], val_ratio: float, seed: int) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """按事件划分训练/验证，避免同一洪水事件的相邻 patch 同时出现在两边。"""
    events = sorted({row["event"] for row in rows})
    rng = random.Random(seed)
    rng.shuffle(events)
    val_count = max(1, int(round(len(events) * val_ratio))) if events else 0
    val_events = set(events[:val_count])
    train_rows = [row for row in rows if row["event"] not in val_events]
    val_rows = [row for row in rows if row["event"] in val_events]
    return train_rows, val_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="从 SenForFlood TIFF 数据构建洪水训练 CSV 索引。")
    parser.add_argument("--root", required=True, help="SenForFlood 根目录，例如 data/raw/SenForFlood。")
    parser.add_argument("--output", required=True, help="输出训练 CSV 路径。")
    parser.add_argument("--val_output", default="", help="可选：输出验证 CSV 路径。")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="验证集事件比例，默认 0.15。")
    parser.add_argument("--seed", type=int, default=42, help="事件划分随机种子。")
    parser.add_argument("--check_shape", action="store_true", help="读取 TIFF 检查 S1/mask 尺寸，会稍慢。")
    args = parser.parse_args()

    rows = collect_rows(Path(args.root), args.check_shape)
    if not rows:
        print("没有找到可训练样本，请确认目录中包含 s1_during_flood 和 flood_mask。", file=sys.stderr)
        raise SystemExit(1)

    if args.val_output:
        train_rows, val_rows = split_by_event(rows, args.val_ratio, args.seed)
        write_csv(Path(args.output), train_rows)
        write_csv(Path(args.val_output), val_rows)
    else:
        write_csv(Path(args.output), rows)


if __name__ == "__main__":
    main()
