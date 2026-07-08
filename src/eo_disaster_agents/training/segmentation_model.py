from __future__ import annotations

import torch
from torch import nn
from torchvision.models.segmentation import deeplabv3_resnet50


def build_deeplabv3_resnet50(in_channels: int, num_classes: int) -> nn.Module:
    """为非 RGB 遥感波段构建 DeepLabV3-ResNet50 分割模型。"""
    model = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=num_classes)
    old_conv = model.backbone.conv1
    model.backbone.conv1 = nn.Conv2d(
        in_channels,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False,
    )
    nn.init.kaiming_normal_(model.backbone.conv1.weight, mode="fan_out", nonlinearity="relu")
    return model


def save_checkpoint(path: str, model: nn.Module, metadata: dict) -> None:
    torch.save({"model_state": model.state_dict(), "metadata": metadata}, path)
