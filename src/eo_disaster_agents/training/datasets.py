from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils import normalize01


try:
    import tifffile
except ImportError:  
    tifffile = None


class NPZSegmentationDataset(Dataset):
    """火灾/洪水训练脚本共用的语义分割数据集。

    wildfire 任务使用 Sentinel-2 manual_annotated 256x256 TIFF：
    CSV 包含 `img_path` 和 `mask_path` 两列；影像通道顺序为
    B02、B03、B04、B8A、B11、B12。
    flood 任务可以直接使用 SenForFlood 格式：
    CSV 包含 `s1_path` 和 `mask_path` 两列；`s1_path` 指向 during-flood
    Sentinel-1 TIFF，通道顺序为 VV、VH、VV/VH ratio、Pixel Date。
    火灾任务默认 channel_keys 为 B02,B03,B04,B8A,B11,B12。
    洪水任务 channel_keys 应为 VV,VH,ratio。
    """

    S2_FIRE_TIFF_BAND_INDEX = {
        "B02": 0,
        "B03": 1,
        "B04": 2,
        "B08": 3,
        "B8A": 3,
        "B11": 4,
        "B12": 5,
    }

    def __init__(
        self,
        index_csv: str | Path,
        channel_keys: list[str],
        patch_size: int | None = None,
        stride: int | None = None,
    ):
        self.index_csv = Path(index_csv)
        self.channel_keys = channel_keys
        self.patch_size = patch_size
        self.stride = stride or patch_size
        self.rows = self.read_rows()
        self.items = self.build_items()

    def read_rows(self) -> list[dict[str, str]]:
        with self.index_csv.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        row, window = self.items[idx]
        if (row.get("img_path") or "").strip():
            return self.load_sentinel2_fire_tiff(row)
        if (row.get("s1_path") or "").strip():
            return self.load_senforflood_tiff(row, window)
        raise KeyError("训练 CSV 必须包含 img_path/mask_path 或 s1_path/mask_path")

    def sample_weight(self, idx: int, positive_weight: float = 20.0) -> float:
        """给采样器使用的样本权重；wildfire 有火样本会被更频繁采到。"""
        row, _ = self.items[idx]
        if (row.get("positive_pixels") or "").strip():
            return positive_weight if int(row["positive_pixels"]) > 0 else 1.0
        return 1.0

    def build_items(self) -> list[tuple[dict[str, str], tuple[int, int, int, int] | None]]:
        """为 flood 任务构造论文式滑窗训练样本；其他任务保持原样。"""
        if self.patch_size is None:
            return [(row, None) for row in self.rows]
        if tifffile is None:
            raise ImportError("生成滑窗训练样本需要安装 tifffile：python -m pip install tifffile")

        items: list[tuple[dict[str, str], tuple[int, int, int, int] | None]] = []
        for row in self.rows:
            s1_path = row.get("s1_path") or ""
            if not s1_path:
                items.append((row, None))
                continue
            with tifffile.TiffFile(s1_path) as tif:
                shape = tif.series[0].shape
            if len(shape) < 2:
                raise ValueError(f"{s1_path} 不是预期的 Sentinel-1 TIFF")
            height, width = int(shape[0]), int(shape[1])
            for y in window_starts(height, self.patch_size, self.stride):
                for x in window_starts(width, self.patch_size, self.stride):
                    items.append((row, (y, x, self.patch_size, self.patch_size)))
        return items

    def load_sentinel2_fire_tiff(self, row: dict[str, str]):
        """读取新的 Sentinel-2 manual_annotated 火点 TIFF 数据。

        影像是 HxWx6：B02、B03、B04、B8A、B11、B12。
        标注是 HxW 二值 mask：0=背景，1=明火/火点。
        """
        if tifffile is None:
            raise ImportError("读取 Sentinel-2 TIFF 需要安装 tifffile：python -m pip install tifffile")

        img_path = Path(row["img_path"])
        mask_path = Path(row["mask_path"])
        image_tiff = tifffile.imread(img_path).astype(np.float32)
        if image_tiff.ndim != 3 or image_tiff.shape[-1] < 6:
            raise ValueError(f"{img_path} 不是预期的 HxWx6 Sentinel-2 TIFF")

        channels = []
        for key in self.channel_keys:
            if key not in self.S2_FIRE_TIFF_BAND_INDEX:
                raise KeyError(f"Sentinel-2 fire TIFF 不支持波段 {key}")
            arr = image_tiff[..., self.S2_FIRE_TIFF_BAND_INDEX[key]]
            channels.append(normalize01(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)))
        image = np.stack(channels, axis=0).astype(np.float32)

        mask = tifffile.imread(mask_path).astype(np.int64)
        if mask.ndim != 2:
            raise ValueError(f"{mask_path} 不是二维火点 mask")
        mask = (mask > 0).astype(np.int64)
        return torch.from_numpy(image), torch.from_numpy(mask)

    def load_senforflood_tiff(self, row: dict[str, str], window: tuple[int, int, int, int] | None = None):
        """读取 SenForFlood 的 Sentinel-1 TIFF 和三类 flood_mask。

        SenForFlood 的 S1 TIFF 是 HxWx4：
        0=VV(dB), 1=VH(dB), 2=VV/VH ratio, 3=采集日期编码。论文的洪水
        ML 工具使用前三个 SAR 特征，因此这里默认忽略日期通道。
        训练/验证阶段按论文做固定步长滑窗，默认返回 256x256 重叠 patch。
        """
        if tifffile is None:
            raise ImportError("读取 SenForFlood TIFF 需要安装 tifffile：python -m pip install tifffile")

        s1_path = Path(row["s1_path"])
        mask_path = Path(row["mask_path"])
        s1 = tifffile.imread(s1_path).astype(np.float32)
        if s1.ndim != 3 or s1.shape[-1] < 3:
            raise ValueError(f"{s1_path} 不是预期的 HxWx4 Sentinel-1 TIFF")
        mask = tifffile.imread(mask_path).astype(np.int64)
        if mask.ndim != 2:
            raise ValueError(f"{mask_path} 不是二维 flood_mask")
        if window is not None:
            y, x, height, width = window
            s1 = crop_or_pad_image(s1, y, x, height, width)
            mask = crop_or_pad_mask(mask, y, x, height, width)

        channels = []
        for key in self.channel_keys:
            if key == "VV":
                arr = s1[..., 0]
            elif key == "VH":
                arr = s1[..., 1]
            elif key == "ratio":
                # 数据集第三通道已经提供 VV/VH ratio，避免重复计算和极值放大。
                arr = s1[..., 2]
            else:
                raise KeyError(f"SenForFlood TIFF 不支持波段 {key}")
            channels.append(normalize01(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)))
        image = np.stack(channels, axis=0).astype(np.float32)

        # SenForFlood flood_mask 已经是三类标签：0=干地/其他，1=洪水，2=永久水体。
        mask = np.where((mask >= 0) & (mask <= 2), mask, 0).astype(np.int64)
        return torch.from_numpy(image), torch.from_numpy(mask)


def window_starts(length: int, patch_size: int, stride: int) -> list[int]:
    """生成固定步长滑窗起点，并补齐最后一个窗口以覆盖边界。"""
    if length <= patch_size:
        return [0]
    starts = list(range(0, length - patch_size + 1, stride))
    last = length - patch_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def crop_or_pad_image(image: np.ndarray, y: int, x: int, height: int, width: int) -> np.ndarray:
    """裁剪 HxWxC 图像；遇到边界不足时用 0 补齐到固定窗口大小。"""
    patch = image[y : y + height, x : x + width, :]
    out = np.zeros((height, width, image.shape[-1]), dtype=image.dtype)
    out[: patch.shape[0], : patch.shape[1], :] = patch
    return out


def crop_or_pad_mask(mask: np.ndarray, y: int, x: int, height: int, width: int) -> np.ndarray:
    """裁剪 HxW mask；遇到边界不足时按背景类 0 补齐。"""
    patch = mask[y : y + height, x : x + width]
    out = np.zeros((height, width), dtype=mask.dtype)
    out[: patch.shape[0], : patch.shape[1]] = patch
    return out
