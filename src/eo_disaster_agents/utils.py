from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


EPS = 1e-6


def read_json(path: str | Path) -> Any:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize01(array: np.ndarray) -> np.ndarray:
    """把波段/图像鲁棒归一化到 [0, 1]，用于阈值判断和预览图生成。"""
    arr = np.asarray(array, dtype=np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr, dtype=np.float32)
    lo, hi = np.percentile(arr[finite], [2, 98])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def mask_area_km2(mask: np.ndarray, pixel_size_m: float) -> float:
    pixel_area_km2 = (pixel_size_m * pixel_size_m) / 1_000_000.0
    return round(float(np.count_nonzero(mask)) * pixel_area_km2, 4)


def save_rgb_preview(path: str | Path, rgb: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("RGB 预览图需要 HxWx3 输入")
    arr = np.stack([normalize01(rgb[..., i]) for i in range(3)], axis=-1)
    Image.fromarray((arr * 255).astype(np.uint8)).save(path)


def save_binary_mask(path: str | Path, mask: np.ndarray) -> str:
    """把二值分割结果保存成黑白 PNG，并返回绝对路径字符串。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (np.asarray(mask).astype(bool).astype(np.uint8) * 255)
    Image.fromarray(arr, mode="L").save(path)
    return str(path.resolve())


def rgb_to_uint8(rgb: np.ndarray) -> np.ndarray:
    """把任意三通道数组鲁棒转换成 uint8 RGB。"""
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("RGB 图像需要 HxWx3 输入")
    arr = np.stack([normalize01(rgb[..., i]) for i in range(3)], axis=-1)
    return (arr * 255).astype(np.uint8)


def mask_to_color(mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    """把二值 mask 转成彩色图，背景为黑色。"""
    mask_bool = np.asarray(mask).astype(bool)
    out = np.zeros((*mask_bool.shape, 3), dtype=np.uint8)
    out[mask_bool] = np.asarray(color, dtype=np.uint8)
    return out


def save_rgb_image(path: str | Path, rgb: np.ndarray) -> str:
    """保存原始 RGB/伪彩色底图，返回绝对路径字符串。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_to_uint8(rgb), mode="RGB").save(path)
    return str(path.resolve())


def save_segmentation_overlay(
    path: str | Path,
    base_rgb: np.ndarray,
    masks: list[tuple[np.ndarray, tuple[int, int, int]]],
    alpha: float = 0.45,
) -> str:
    """把分割 mask 半透明叠加到预览图上，方便肉眼检查工具输出。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    overlay = rgb_to_uint8(base_rgb).astype(np.float32)
    for mask, color in masks:
        mask_bool = np.asarray(mask).astype(bool)
        if mask_bool.shape != overlay.shape[:2]:
            raise ValueError("mask 尺寸必须和 base_rgb 一致")
        color_arr = np.asarray(color, dtype=np.float32)
        overlay[mask_bool] = (1.0 - alpha) * overlay[mask_bool] + alpha * color_arr
    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB").save(path)
    return str(path.resolve())


def make_segmentation_overlay(
    base_rgb: np.ndarray,
    masks: list[tuple[np.ndarray, tuple[int, int, int]]],
    alpha: float = 0.45,
) -> np.ndarray:
    """在内存中生成分割叠加图。"""
    overlay = rgb_to_uint8(base_rgb).astype(np.float32)
    for mask, color in masks:
        mask_bool = np.asarray(mask).astype(bool)
        if mask_bool.shape != overlay.shape[:2]:
            raise ValueError("mask 尺寸必须和 base_rgb 一致")
        color_arr = np.asarray(color, dtype=np.float32)
        overlay[mask_bool] = (1.0 - alpha) * overlay[mask_bool] + alpha * color_arr
    return np.clip(overlay, 0, 255).astype(np.uint8)


def save_segmentation_comparison(
    path: str | Path,
    base_rgb: np.ndarray,
    main_mask: np.ndarray,
    overlay_masks: list[tuple[np.ndarray, tuple[int, int, int]]],
    main_color: tuple[int, int, int],
) -> str:
    """保存原图、mask、叠加图三联对比图。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    base = rgb_to_uint8(base_rgb)
    mask_panel = mask_to_color(main_mask, main_color)
    overlay = make_segmentation_overlay(base_rgb, overlay_masks)
    comparison = np.concatenate([base, mask_panel, overlay], axis=1)
    Image.fromarray(comparison, mode="RGB").save(path)
    return str(path.resolve())


def save_prediction_gt_comparison(
    path: str | Path,
    base_rgb: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    gt_color: tuple[int, int, int],
    pred_color: tuple[int, int, int],
) -> str:
    """保存原图、人工标注、预测、预测叠加图四联对比图。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    base = rgb_to_uint8(base_rgb)
    gt_panel = mask_to_color(gt_mask, gt_color)
    pred_panel = mask_to_color(pred_mask, pred_color)
    overlay = make_segmentation_overlay(base_rgb, [(gt_mask, gt_color), (pred_mask, pred_color)])
    comparison = np.concatenate([base, gt_panel, pred_panel, overlay], axis=1)
    Image.fromarray(comparison, mode="RGB").save(path)
    return str(path.resolve())


def summarize_mask(mask: np.ndarray, pixel_size_m: float) -> dict[str, Any]:
    return {
        "positive_pixels": int(np.count_nonzero(mask)),
        "area_km2": mask_area_km2(mask, pixel_size_m),
        "coverage_fraction": round(float(np.mean(mask.astype(np.float32))), 6),
    }
