from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .utils import read_json


try:
    import tifffile
except ImportError:  # pragma: no cover - 只有读取 SenForFlood TIFF 时才需要。
    tifffile = None


@dataclass(frozen=True)
class EOSample:
    """一个已经配准好的 EO 样本，供星载灾害预警流程消费。"""

    sample_id: str
    s2_path: Path | None
    s1_path: Path | None
    rgb_path: Path | None
    label: str = "unknown"
    metadata: dict[str, Any] | None = None


class EODataStore:
    """加载样本清单和传感器数组。

    Sentinel-2 NPZ 期望 key：B02, B03, B04, B08, B11, B12。
    Sentinel-2 TIFF 兼容 manual_annotated：HxWx6，通道为 B02、B03、B04、B8A、B11、B12。
    Sentinel-1 NPZ 期望 key：VV, VH。
    Sentinel-1 TIFF 兼容 SenForFlood：HxWx4，通道为 VV、VH、VV/VH ratio、日期编码。
    """

    def __init__(self, root: str | Path, manifest_path: str | Path):
        self.root = Path(root)
        self.manifest_path = Path(manifest_path)
        self.samples = self.load_manifest()

    def resolve_path(self, raw: str | None) -> Path | None:
        if not raw:
            return None
        path = Path(raw)
        return path if path.is_absolute() else self.root / path

    def load_manifest(self) -> list[EOSample]:
        payload = read_json(self.manifest_path)
        samples: list[EOSample] = []
        for item in payload.get("samples", []):
            samples.append(
                EOSample(
                    sample_id=str(item["sample_id"]),
                    s2_path=self.resolve_path(item.get("s2_npz")),
                    s1_path=self.resolve_path(item.get("s1_npz")),
                    rgb_path=self.resolve_path(item.get("rgb_preview")),
                    label=str(item.get("label", "unknown")),
                    metadata=item.get("metadata", {}),
                )
            )
        return samples

    def get(self, sample_id: str) -> EOSample:
        for sample in self.samples:
            if sample.sample_id == sample_id:
                return sample
        raise KeyError(f"未知 sample_id: {sample_id}")

    def load_s2(self, sample: EOSample) -> dict[str, np.ndarray]:
        if sample.s2_path is None:
            raise FileNotFoundError(f"样本 {sample.sample_id} 没有 Sentinel-2 数据")
        if sample.s2_path.suffix.lower() in {".tif", ".tiff"}:
            if tifffile is None:
                raise ImportError("读取 Sentinel-2 TIFF 需要安装 tifffile：python -m pip install tifffile")
            arr = tifffile.imread(sample.s2_path).astype(np.float32)
            if arr.ndim != 3 or arr.shape[-1] < 6:
                raise ValueError(f"{sample.s2_path} 不是预期的 HxWx6 Sentinel-2 TIFF")
            return {
                "B02": arr[..., 0],
                "B03": arr[..., 1],
                "B04": arr[..., 2],
                "B8A": arr[..., 3],
                "B08": arr[..., 3],
                "B11": arr[..., 4],
                "B12": arr[..., 5],
            }
        data = np.load(sample.s2_path)
        return {key: data[key].astype(np.float32) for key in data.files}

    def load_s1(self, sample: EOSample) -> dict[str, np.ndarray]:
        if sample.s1_path is None:
            raise FileNotFoundError(f"样本 {sample.sample_id} 没有 Sentinel-1 数据")
        if sample.s1_path.suffix.lower() in {".tif", ".tiff"}:
            if tifffile is None:
                raise ImportError("读取 Sentinel-1 TIFF 需要安装 tifffile：python -m pip install tifffile")
            arr = tifffile.imread(sample.s1_path).astype(np.float32)
            if arr.ndim != 3 or arr.shape[-1] < 2:
                raise ValueError(f"{sample.s1_path} 不是预期的 HxWx4 Sentinel-1 TIFF")
            result = {"VV": arr[..., 0], "VH": arr[..., 1]}
            if arr.shape[-1] >= 3:
                result["ratio"] = arr[..., 2]
            return result
        data = np.load(sample.s1_path)
        return {key: data[key].astype(np.float32) for key in data.files}
