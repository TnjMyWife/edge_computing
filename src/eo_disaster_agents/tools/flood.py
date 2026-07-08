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


FLOOD_WINDOW_SIZE = 256
FLOOD_WINDOW_STRIDE = 128
FLOOD_DECISION_COVERAGE_THRESHOLD = 0.001


def looks_like_db(arr: np.ndarray) -> bool:
    """判断 SAR 数值是否接近 dB 尺度；SenForFlood 原始 TIFF 通常是负 dB 值。"""
    finite = np.asarray(arr)[np.isfinite(arr)]
    return bool(finite.size and np.nanmedian(finite) < -2.0)


class FloodTools:
    """洪水专业智能体使用的 Sentinel-1 分割工具。

    工具输入为 VV、VH 和 VV/VH ratio。模型输出三类分割：
    0=背景/干地，1=临时淹没区，2=永久水体。
    后处理只把类别 1 计入洪水面积，类别 2 单独统计但不作为洪水。
    """

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        pixel_size_m: float = 10.0,
        visualization_dir: str | Path | None = None,
    ):
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.pixel_size_m = pixel_size_m
        self.visualization_dir = Path(visualization_dir) if visualization_dir else None
        self._model = None
        self._device = None
        self._metadata: dict[str, Any] = {}

    def load_ml_model(self):
        """延迟加载洪水分割模型。"""
        if self._model is not None:
            return self._model, self._device
        if not self.checkpoint or not self.checkpoint.exists():
            raise FileNotFoundError("洪水 ML 工具需要有效 checkpoint，请传入 --flood_checkpoint。")
        try:
            import torch

            from ..training.segmentation_model import build_deeplabv3_resnet50
        except ModuleNotFoundError as exc:
            raise RuntimeError("缺少 torch/torchvision，无法运行 ML flood 工具。请先安装 requirements.txt。") from exc

        payload = torch.load(self.checkpoint, map_location="cpu")
        metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
        num_classes = int(metadata.get("num_classes", 3))
        model = build_deeplabv3_resnet50(in_channels=3, num_classes=num_classes)
        model.load_state_dict(payload["model_state"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        self._model = model
        self._device = device
        self._metadata = metadata
        return self._model, self._device

    def predict_flood_masks(self, vv: np.ndarray, vh: np.ndarray, ratio: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """用三类 DeepLabV3 滑窗推理，返回洪水 mask、永久水体 mask 和诊断信息。"""
        model, device = self.load_ml_model()

        image = np.stack([vv, vh, ratio], axis=0).astype(np.float32)
        patch_size = int(self._metadata.get("patch_size") or FLOOD_WINDOW_SIZE)
        stride = int(self._metadata.get("stride") or FLOOD_WINDOW_STRIDE)
        logits_np = sliding_window_logits(model, image, device, patch_size, stride)
        prob_np = softmax_numpy(logits_np, axis=0)
        pred = np.argmax(logits_np, axis=0).astype(np.uint8)
        flood_prob = prob_np[1] if prob_np.shape[0] > 1 else pred.astype(np.float32)
        permanent_water_prob = prob_np[2] if prob_np.shape[0] > 2 else np.zeros_like(flood_prob)

        return pred == 1, pred == 2, {
            "window_size": patch_size,
            "window_stride": stride,
            "max_flood_probability": round(float(np.max(flood_prob)), 6),
            "mean_flood_probability": round(float(np.mean(flood_prob)), 6),
            "permanent_water_pixels": int(np.count_nonzero(pred == 2)),
            "max_permanent_water_probability": round(float(np.max(permanent_water_prob)), 6),
        }

    def sar_threshold_flood_masks(
        self,
        raw_vv: np.ndarray,
        raw_vh: np.ndarray,
        raw_ratio: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """无训练权重时的轻量兜底：用 SAR 暗水体响应近似临时淹没区。

        该方法只能用于生成演示结果，不区分永久水体；因此 permanent_water_mask
        返回全 0，并在 tool_mode 中标明 fallback。
        """
        if looks_like_db(raw_vv) or looks_like_db(raw_vh):
            dark_water = (raw_vv < -13.0) & (raw_vh < -19.0)
            ratio_gate = np.isfinite(raw_ratio) & (raw_ratio > 0.15) & (raw_ratio < 1.35)
            thresholds = {"vv_max_db": -13.0, "vh_max_db": -19.0, "ratio_min": 0.15, "ratio_max": 1.35}
        else:
            vv = np.clip(raw_vv, 0.0, 1.5)
            vh = np.clip(raw_vh, 0.0, 1.5)
            ratio = vv / (vh + EPS)
            dark_water = (vv < 0.25) & (vh < 0.28)
            ratio_gate = ratio < 1.35
            thresholds = {"vv_max": 0.25, "vh_max": 0.28, "ratio_max": 1.35}
        flood_mask = dark_water & ratio_gate
        permanent_water_mask = np.zeros_like(flood_mask, dtype=bool)
        return flood_mask, permanent_water_mask, {"thresholds": thresholds}

    def build_base_rgb(self, vv: np.ndarray, vh: np.ndarray, ratio: np.ndarray) -> np.ndarray:
        """用 VV、VH、VV/VH 构造 SAR 伪彩色底图，便于叠加查看洪水区域。"""
        return np.dstack([normalize01(vv), normalize01(vh), normalize01(ratio)])

    def save_visualization(
        self,
        flood_mask: np.ndarray,
        vv: np.ndarray,
        vh: np.ndarray,
        ratio: np.ndarray,
        permanent_water_mask: np.ndarray | None = None,
    ) -> dict[str, str]:
        """按需保存 flood 工具分割结果；未开启 visualization_dir 时不写文件。"""
        if self.visualization_dir is None:
            return {}
        output_dir = self.visualization_dir / "flood"
        base_rgb = self.build_base_rgb(vv, vh, ratio)
        masks = [(flood_mask, (0, 136, 255))]
        result = {
            "base_png": save_rgb_image(output_dir / "sar_base.png", base_rgb),
            "flood_mask_png": save_binary_mask(output_dir / "flood_mask.png", flood_mask),
        }
        if permanent_water_mask is not None:
            masks.append((permanent_water_mask, (0, 220, 180)))
            result["permanent_water_mask_png"] = save_binary_mask(
                output_dir / "water_mask.png",
                permanent_water_mask,
            )
        result["overlay_png"] = save_segmentation_overlay(
            output_dir / "flood_overlay.png",
            base_rgb,
            masks,
        )
        result["comparison_png"] = save_segmentation_comparison(
            output_dir / "flood_cmp.png",
            base_rgb,
            flood_mask,
            masks,
            (0, 136, 255),
        )
        return result

    def ml_flood_segmentation(self, s1: dict[str, np.ndarray]) -> dict[str, Any]:
        """运行洪水 ML 工具并返回结构化结果。

        输出字段供 Flood Specialist Agent 解释：
        - flood_detected/decision：固定阈值后的工具判定；
        - flood_area_km2：临时淹没区面积；
        - permanent_water_area_km2：永久水体面积，不计入洪水；
        - visualization：可选的本地可视化图片路径。
        """
        if "VV" not in s1 or "VH" not in s1:
            raise KeyError("缺少必需的 Sentinel-1 波段 VV 和 VH")
        raw_vv = np.asarray(s1["VV"], dtype=np.float32)
        raw_vh = np.asarray(s1["VH"], dtype=np.float32)
        raw_ratio = np.asarray(s1.get("ratio", raw_vv / (raw_vh + EPS)), dtype=np.float32)

        if self.checkpoint and self.checkpoint.exists():
            # 训练集 Dataset 对每个 SAR 特征做 percentile 归一化；推理时保持一致。
            vv_feature = normalize01(np.nan_to_num(raw_vv, nan=0.0, posinf=0.0, neginf=0.0))
            vh_feature = normalize01(np.nan_to_num(raw_vh, nan=0.0, posinf=0.0, neginf=0.0))
            ratio_feature = normalize01(np.nan_to_num(raw_ratio, nan=0.0, posinf=0.0, neginf=0.0))
            flood_mask, permanent_water_mask, model_stats = self.predict_flood_masks(vv_feature, vh_feature, ratio_feature)
            tool_mode = "deeplabv3_checkpoint"
        else:
            flood_mask, permanent_water_mask, model_stats = self.sar_threshold_flood_masks(raw_vv, raw_vh, raw_ratio)
            tool_mode = "sar_threshold_fallback_no_checkpoint"
        summary = summarize_mask(flood_mask, self.pixel_size_m)
        water_summary = summarize_mask(permanent_water_mask, self.pixel_size_m)
        visualization = self.save_visualization(flood_mask, raw_vv, raw_vh, raw_ratio, permanent_water_mask)
        decision = flood_decision(summary["coverage_fraction"])
        return {
            "tool": "ml_flood_segmentation",
            "tool_mode": tool_mode,
            "flood_detected": decision,
            "decision": "flood" if decision else "no-flood",
            "decision_coverage_threshold": FLOOD_DECISION_COVERAGE_THRESHOLD,
            "flood_area_km2": summary["area_km2"],
            "permanent_water_area_km2": water_summary["area_km2"],
            "vv_mean": round(float(np.mean(raw_vv)), 4),
            "vh_mean": round(float(np.mean(raw_vh)), 4),
            "visualization": visualization,
            **summary,
            **model_stats,
        }


def flood_decision(coverage_fraction: float) -> bool:
    """固定阈值后处理：只按临时淹没类别面积比例判定洪水。"""
    return float(coverage_fraction) >= FLOOD_DECISION_COVERAGE_THRESHOLD


def window_starts(length: int, patch_size: int, stride: int) -> list[int]:
    """生成固定步长滑窗起点，并补齐边界窗口。"""
    if length <= patch_size:
        return [0]
    starts = list(range(0, length - patch_size + 1, stride))
    last = length - patch_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def crop_or_pad_chw(image: np.ndarray, y: int, x: int, patch_size: int) -> tuple[np.ndarray, int, int]:
    """从 CxHxW 图像裁剪固定大小窗口，边界不足时补 0。"""
    _, height, width = image.shape
    patch = image[:, y : y + patch_size, x : x + patch_size]
    valid_h, valid_w = patch.shape[1], patch.shape[2]
    if valid_h == patch_size and valid_w == patch_size:
        return patch, valid_h, valid_w
    out = np.zeros((image.shape[0], patch_size, patch_size), dtype=image.dtype)
    out[:, :valid_h, :valid_w] = patch
    return out, valid_h, valid_w


def sliding_window_logits(model: Any, image: np.ndarray, device: Any, patch_size: int, stride: int) -> np.ndarray:
    """按论文式重叠滑窗推理，并对重叠区域 logits 求平均融合。"""
    import torch

    _, height, width = image.shape
    logits_sum: np.ndarray | None = None
    count = np.zeros((height, width), dtype=np.float32)
    ys = window_starts(height, patch_size, stride)
    xs = window_starts(width, patch_size, stride)
    with torch.no_grad():
        for y in ys:
            for x in xs:
                patch, valid_h, valid_w = crop_or_pad_chw(image, y, x, patch_size)
                tensor = torch.from_numpy(patch).unsqueeze(0).to(device)
                logits = model(tensor)["out"][0].detach().cpu().numpy().astype(np.float32)
                if logits_sum is None:
                    logits_sum = np.zeros((logits.shape[0], height, width), dtype=np.float32)
                logits_sum[:, y : y + valid_h, x : x + valid_w] += logits[:, :valid_h, :valid_w]
                count[y : y + valid_h, x : x + valid_w] += 1.0
    if logits_sum is None:
        raise RuntimeError("滑窗推理没有产生任何窗口")
    return logits_sum / np.maximum(count[None, :, :], 1.0)


def softmax_numpy(logits: np.ndarray, axis: int) -> np.ndarray:
    """numpy 版 softmax，用于滑窗融合后的概率诊断。"""
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)
