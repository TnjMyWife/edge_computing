from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..utils import (
    EPS,
    normalize01,
    save_binary_mask,
    save_rgb_image,
    save_segmentation_comparison,
    save_segmentation_overlay,
    summarize_mask,
)


S2_SCALE = 10000.0
S2_REFLECTANCE_MAX = 1.6
VISUALIZATION_PREFIX = {
    "ml_active_fire": "ml",
    "index_active_fire": "nhi",
    "burned_area": "burn",
}


def as_reflectance(arr: np.ndarray) -> np.ndarray:
    """把 Sentinel-2 L2A DN 值转换到反射率尺度。"""
    values = np.asarray(arr, dtype=np.float32)
    if np.issubdtype(arr.dtype, np.integer) or float(np.max(values)) > 2.0:
        values = values / S2_SCALE
    return np.clip(values, 0.0, S2_REFLECTANCE_MAX)


def prepare_s2_bands(s2: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """一次性取出 wildfire 工具需要的 S2 波段，避免每个工具重复处理。"""
    if "B8A" in s2 and "B08" not in s2:
        s2 = {**s2, "B08": s2["B8A"]}
    required = ("B02", "B03", "B04", "B08", "B11", "B12")
    missing = [key for key in required if key not in s2]
    if missing:
        raise KeyError(f"缺少必需的 Sentinel-2 波段：{missing}")
    return {key: as_reflectance(s2[key]) for key in required}


class WildfireTools:
    """野火专业智能体使用的 Sentinel-2 工具集合。

    专家智能体按固定顺序使用三个工具：
    1. ML active-fire segmentation；
    2. NHI 指数 active-fire segmentation，并用 MNDWI 去除水体误报；
    3. burned-area segmentation。
    """

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        pixel_size_m: float = 20.0,
        visualization_dir: str | Path | None = None,
    ):
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.pixel_size_m = pixel_size_m
        self.visualization_dir = Path(visualization_dir) if visualization_dir else None
        self._model = None
        self._device = None
        self._metadata: dict[str, Any] = {}

    def load_ml_model(self):
        """延迟加载野火分割模型。"""
        if self._model is not None:
            return self._model, self._device
        if not self.checkpoint or not self.checkpoint.exists():
            raise FileNotFoundError("野火 ML 工具需要有效 checkpoint，请传入 --wildfire_checkpoint。")
        try:
            import torch

            from ..training.segmentation_model import build_deeplabv3_resnet50
        except ModuleNotFoundError as exc:
            raise RuntimeError("缺少 torch/torchvision，无法运行 ML wildfire 工具。请先安装 requirements.txt。") from exc

        payload = torch.load(self.checkpoint, map_location="cpu")
        metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
        num_classes = int(metadata.get("num_classes", 2))
        in_channels = int(metadata.get("in_channels", len(metadata.get("channel_keys", [])) or 6))
        model = build_deeplabv3_resnet50(in_channels=in_channels, num_classes=num_classes)
        model.load_state_dict(payload["model_state"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        self._model = model
        self._device = device
        self._metadata = metadata
        return self._model, self._device

    def predict_active_fire_mask(self, bands: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, Any]]:
        """用训练好的 DeepLabV3 模型输出 active-fire 二值 mask。"""
        import torch

        model, device = self.load_ml_model()

        channel_keys = list(self._metadata.get("channel_keys") or [])
        if not channel_keys:
            in_channels = int(model.backbone.conv1.in_channels)
            if in_channels == 6:
                channel_keys = ["B02", "B03", "B04", "B08", "B11", "B12"]
            elif in_channels == 3:
                channel_keys = ["B08", "B11", "B12"]
            else:
                raise ValueError(f"wildfire checkpoint 输入通道数不支持：{in_channels}")
        channel_keys = ["B08" if key == "B8A" else key for key in channel_keys]
        channel_arrays = [bands[key] for key in channel_keys]
        image = np.stack([normalize01(arr) for arr in channel_arrays], axis=0).astype(np.float32)
        tensor = torch.from_numpy(image).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(tensor)["out"]
            prob = torch.softmax(logits, dim=1)
            pred = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)
            fire_prob = prob[0, 1].detach().cpu().numpy() if prob.shape[1] > 1 else pred.astype(np.float32)

        return pred > 0, {
            "max_fire_probability": round(float(np.max(fire_prob)), 6),
            "mean_fire_probability": round(float(np.mean(fire_prob)), 6),
            "channel_keys": channel_keys,
        }

    def spectral_active_fire_mask(self, bands: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, Any]]:
        """无训练权重时的轻量兜底：用 SWIR/NHI 热异常近似活动火区域。"""
        b3, b8, b11, b12 = bands["B03"], bands["B08"], bands["B11"], bands["B12"]
        nhi_swir = (b12 - b11) / (b12 + b11 + EPS)
        nhi_swnir = (b12 - b8) / (b12 + b8 + EPS)
        mndwi = (b3 - b11) / (b3 + b11 + EPS)
        water_mask = mndwi > 0.30
        mask = (b12 > 0.50) & ((nhi_swir > 0.18) | (nhi_swnir > 0.40)) & (~water_mask)
        return mask, {
            "nhi_swir_max": round(float(np.max(nhi_swir)), 4),
            "nhi_swnir_max": round(float(np.max(nhi_swnir)), 4),
            "water_mask_fraction": round(float(np.mean(water_mask)), 6),
            "thresholds": {
                "b12_min": 0.50,
                "nhi_swir_min": 0.18,
                "nhi_swnir_min": 0.40,
                "mndwi_water_min": 0.30,
            },
        }

    def build_base_rgb(self, bands: dict[str, np.ndarray]) -> np.ndarray:
        """用 B12/B11/B8A 火点增强假彩色做叠加图底图。"""
        return np.dstack([bands["B12"], bands["B11"], bands["B08"]])

    def save_visualization(
        self,
        tool_name: str,
        mask: np.ndarray,
        bands: dict[str, np.ndarray],
        color: tuple[int, int, int],
    ) -> dict[str, str]:
        """按需保存工具分割结果；未开启 visualization_dir 时不产生副作用。"""
        if self.visualization_dir is None:
            return {}
        base_rgb = self.build_base_rgb(bands)
        prefix = VISUALIZATION_PREFIX.get(tool_name, tool_name)
        mask_path = self.visualization_dir / "wildfire" / f"{prefix}_mask.png"
        overlay_path = self.visualization_dir / "wildfire" / f"{prefix}_overlay.png"
        base_path = self.visualization_dir / "wildfire" / f"{prefix}_base.png"
        comparison_path = self.visualization_dir / "wildfire" / f"{prefix}_cmp.png"
        return {
            "base_png": save_rgb_image(base_path, base_rgb),
            "mask_png": save_binary_mask(mask_path, mask),
            "overlay_png": save_segmentation_overlay(overlay_path, base_rgb, [(mask, color)]),
            "comparison_png": save_segmentation_comparison(comparison_path, base_rgb, mask, [(mask, color)], color),
        }

    def ml_active_fire_segmentation(self, bands: dict[str, np.ndarray]) -> dict[str, Any]:
        """运行 ML 活动火分割工具，并输出活动火面积。

        如果没有训练好的 checkpoint，使用 SWIR/NHI 阈值作为兜底，结果中会用
        tool_mode 标明，便于后续报告区分真实模型输出和兜底输出。
        """
        if self.checkpoint and self.checkpoint.exists():
            mask, model_stats = self.predict_active_fire_mask(bands)
            tool_mode = "deeplabv3_checkpoint"
        else:
            mask, model_stats = self.spectral_active_fire_mask(bands)
            tool_mode = "spectral_fallback_no_checkpoint"
        summary = summarize_mask(mask, self.pixel_size_m)
        visualization = self.save_visualization("ml_active_fire", mask, bands, (255, 48, 32))
        return {
            "tool": "ml_active_fire_segmentation",
            "tool_mode": tool_mode,
            "fire_detected": summary["positive_pixels"] > 0,
            "active_fire_area_km2": summary["area_km2"],
            "decision": "fire" if summary["positive_pixels"] > 0 else "no-fire",
            "visualization": visualization,
            **summary,
            **model_stats,
        }

    def index_active_fire_segmentation(self, bands: dict[str, np.ndarray]) -> dict[str, Any]:
        b3, b8, b11, b12 = bands["B03"], bands["B08"], bands["B11"], bands["B12"]
        nhi_swir = (b12 - b11) / (b12 + b11 + EPS)
        nhi_swnir = (b12 - b8) / (b12 + b8 + EPS)
        mndwi = (b3 - b11) / (b3 + b11 + EPS)
        water_mask = mndwi > 0.30
        # 新 Sentinel-2 256x256 火点切片里，明火像素常被 20m 混合像元稀释；
        # 用 val 集调参后，B12 阈值从 0.70 降到 0.50，同时提高 NHI 条件来压住误报。
        mask = (b12 > 0.50) & ((nhi_swir > 0.18) | (nhi_swnir > 0.40)) & (~water_mask)
        summary = summarize_mask(mask, self.pixel_size_m)
        visualization = self.save_visualization("index_active_fire", mask, bands, (255, 186, 0))
        return {
            "tool": "index_active_fire_segmentation",
            "fire_detected": summary["positive_pixels"] > 0,
            "thresholds": {
                "b12_min": 0.50,
                "nhi_swir_min": 0.18,
                "nhi_swnir_min": 0.40,
                "mndwi_water_min": 0.30,
            },
            "nhi_swir_max": round(float(np.max(nhi_swir)), 4),
            "nhi_swnir_max": round(float(np.max(nhi_swnir)), 4),
            "water_mask_fraction": round(float(np.mean(water_mask)), 6),
            "visualization": visualization,
            **summary,
        }

    def burned_area_segmentation(self, bands: dict[str, np.ndarray]) -> dict[str, Any]:
        b3, b4, b8, b11, b12 = bands["B03"], bands["B04"], bands["B08"], bands["B11"], bands["B12"]
        bai = 1.0 / (((0.1 - b4) ** 2) + ((0.06 - b8) ** 2) + EPS)
        nhi_swir = (b12 - b11) / (b12 + b11 + EPS)
        nhi_swnir = (b12 - b8) / (b12 + b8 + EPS)
        mndwi = (b3 - b11) / (b3 + b11 + EPS)
        water_mask = mndwi > 0.30
        # 这个数据集的 GT 标的是活动火/高温火点，不是纯过火迹地；
        # 经典 BAI 在 val 集上误报严重，所以这里用更保守的 SWIR 热异常作为 burned/hot evidence。
        burned = (b12 > 0.45) & (nhi_swir > 0.06) & (nhi_swnir > 0.40) & (~water_mask)
        summary = summarize_mask(burned, self.pixel_size_m)
        visualization = self.save_visualization("burned_area", burned, bands, (80, 80, 80))
        return {
            "tool": "burned_area_segmentation",
            "burned_area_detected": summary["positive_pixels"] > 0,
            "thresholds": {
                "b12_min": 0.45,
                "nhi_swir_min": 0.06,
                "nhi_swnir_min": 0.40,
                "mndwi_water_min": 0.30,
            },
            "bai_max": round(float(np.max(bai)), 4),
            "nhi_swir_max": round(float(np.max(nhi_swir)), 4),
            "nhi_swnir_max": round(float(np.max(nhi_swnir)), 4),
            "water_mask_fraction": round(float(np.mean(water_mask)), 6),
            "visualization": visualization,
            **summary,
        }

    def run_all(self, s2: dict[str, np.ndarray]) -> dict[str, Any]:
        bands = prepare_s2_bands(s2)
        return {
            "ml_active_fire": self.ml_active_fire_segmentation(bands),
            "index_active_fire": self.index_active_fire_segmentation(bands),
            "burned_area": self.burned_area_segmentation(bands),
        }
