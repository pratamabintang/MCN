"""
========
PyTorch implementation of MeCSAFNet for semantic segmentation.
========

Reference
---------
Ramos et al., "Multi-encoder ConvNeXt Network with Smooth Attentional
Feature Fusion for Multispectral Semantic Segmentation.", Neurocomputing 2026.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


_VARIANT_CHANNELS = {
    "tiny": (96, 192, 384, 768),
    "small": (96, 192, 384, 768),
    "base": (128, 256, 512, 1024),
    "large": (192, 384, 768, 1536),
}


class ASAU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w0 = nn.Parameter(torch.tensor(0.05))
        self.w1 = nn.Parameter(torch.tensor(0.5))
        self.w2 = nn.Parameter(torch.tensor(1.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = (1.0 - self.w0) * x
        return self.w0 * x + residual * torch.tanh(
            self.w2 * F.softplus(self.w1 * residual)
        )


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.decode = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            ASAU(),
            nn.PixelShuffle(upscale_factor=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(x)


def up_and_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.interpolate(
        x,
        size=y.shape[-2:],
        mode="bilinear",
        align_corners=True,
    ) + y


class SpatialAttention(nn.Module):
    def __init__(self, bias: bool = False) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size=7,
            stride=1,
            padding=3,
            dilation=1,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        max_out = torch.max(x, dim=1, keepdim=True).values
        avg_out = torch.mean(x, dim=1, keepdim=True)
        attention = torch.sigmoid(self.conv(torch.cat((max_out, avg_out), dim=1)))
        return attention * x


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden_channels = max(1, channels // reduction)
        self.linear = nn.Sequential(
            nn.Linear(channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        max_out = F.adaptive_max_pool2d(x, 1).flatten(1)
        avg_out = F.adaptive_avg_pool2d(x, 1).flatten(1)
        attention = torch.sigmoid(self.linear(max_out) + self.linear(avg_out))
        return attention[:, :, None, None] * x


class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)
        return self.spatial_attention(x)


class FPNFuse(nn.Module):
    def __init__(
        self,
        feature_channels: Sequence[int] = (32, 64, 128, 256),
        fpn_out: int = 32,
    ) -> None:
        super().__init__()
        if feature_channels[0] != fpn_out:
            raise ValueError("The first feature level must have fpn_out channels.")

        self.conv1x1 = nn.ModuleList(
            [nn.Conv2d(channels, fpn_out, kernel_size=1) for channels in feature_channels[1:]]
        )
        self.smooth_conv = nn.ModuleList(
            [
                nn.Conv2d(fpn_out, fpn_out, kernel_size=3, padding=1)
                for _ in range(len(feature_channels) - 1)
            ]
        )
        self.cbam_blocks = nn.ModuleList(
            [CBAM(fpn_out) for _ in range(len(feature_channels) - 1)]
        )
        self.smooth_act = nn.ModuleList(
            [ASAU() for _ in range(len(feature_channels) - 1)]
        )
        self.conv_fusion = nn.Sequential(
            nn.Conv2d(
                len(feature_channels) * fpn_out,
                fpn_out,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(fpn_out),
            ASAU(),
        )

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        projected: List[torch.Tensor] = [features[0]]
        projected.extend(
            projection(feature)
            for feature, projection in zip(features[1:], self.conv1x1)
        )

        pyramid = []
        for index in reversed(range(1, len(projected))):
            fused = up_and_add(projected[index], projected[index - 1])
            fused = self.smooth_conv[index - 1](fused)
            fused = self.smooth_act[index - 1](fused)
            pyramid.append(self.cbam_blocks[index - 1](fused))

        pyramid.reverse()
        pyramid.append(projected[-1])
        target_size = pyramid[0].shape[-2:]
        pyramid[1:] = [
            F.interpolate(
                feature,
                size=target_size,
                mode="bilinear",
                align_corners=True,
            )
            for feature in pyramid[1:]
        ]
        return self.conv_fusion(torch.cat(pyramid, dim=1))


class ConvNeXtDecoderBranch(nn.Module):
    """ConvNeXt encoder with a pixel-shuffle decoder.

    Input stem handling:
    - ``average_input_stem=False``: keep the pretrained 3-channel RGB stem
      (requires ``in_channels == 3``).
    - ``average_input_stem=True``: build an ``in_channels`` stem whose kernels
      are the pretrained RGB kernels averaged over the channel dimension. If
      ``rgb_indices`` is given, the input channels at those positions (in R, G,
      B order) instead receive the original pretrained R, G and B kernels.
    """

    def __init__(
        self,
        in_channels: int,
        variant: str,
        average_input_stem: bool,
        filters: int = 32,
        rgb_indices: Optional[Sequence[int]] = None,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = self._build_convnext(variant, pretrained)
        if average_input_stem:
            self._adapt_input_stem(in_channels, rgb_indices)
        elif in_channels != 3:
            raise ValueError("The visible branch requires exactly three RGB channels.")
        elif rgb_indices is not None:
            raise ValueError("rgb_indices requires average_input_stem=True.")

        _, stage2_channels, stage3_channels, stage4_channels = _VARIANT_CHANNELS[
            variant
        ]
        self.dec5 = DecoderBlock(stage4_channels, filters * 16)
        self.dec4 = DecoderBlock(stage4_channels + filters * 4, filters * 16)
        self.dec3 = DecoderBlock(stage4_channels + filters * 4, filters * 8)
        self.dec2 = DecoderBlock(stage3_channels + filters * 2, filters * 4)
        self.dec1 = DecoderBlock(stage2_channels + filters, filters * 2)

    @staticmethod
    def _build_convnext(variant: str, pretrained: bool = True) -> nn.Module:
        constructor = getattr(models, f"convnext_{variant}")
        weights_enum = getattr(
            models,
            f"ConvNeXt_{variant.capitalize()}_Weights",
            None,
        )
        if weights_enum is None:
            return constructor(pretrained=pretrained)
        return constructor(weights=weights_enum.DEFAULT if pretrained else None)

    def _adapt_input_stem(
        self,
        in_channels: int,
        rgb_indices: Optional[Sequence[int]] = None,
    ) -> None:
        if rgb_indices is not None:
            rgb_indices = [int(index) for index in rgb_indices]
            if len(rgb_indices) != 3 or len(set(rgb_indices)) != 3:
                raise ValueError("rgb_indices must contain three distinct indices (R, G, B).")
            if any(not 0 <= index < in_channels for index in rgb_indices):
                raise ValueError(
                    f"rgb_indices {rgb_indices} out of range for {in_channels} channels."
                )
        stem = self.backbone.features[0]
        old_conv: nn.Conv2d = stem[0]
        new_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            dilation=old_conv.dilation,
            groups=old_conv.groups,
            bias=old_conv.bias is not None,
            padding_mode=old_conv.padding_mode,
        )
        with torch.no_grad():
            mean_rgb = old_conv.weight.mean(dim=1, keepdim=True)
            new_conv.weight.copy_(mean_rgb.repeat(1, in_channels, 1, 1))
            if rgb_indices is not None:
                for rgb_channel, index in enumerate(rgb_indices):
                    new_conv.weight[:, index].copy_(old_conv.weight[:, rgb_channel])
            if old_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        stem[0] = new_conv

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        features = self.backbone.features
        enc0 = features[0](x)
        enc1 = features[2](features[1](enc0))
        enc2 = features[4](features[3](enc1))
        enc3 = features[6](features[5](enc2))
        enc4 = F.max_pool2d(features[7](enc3), kernel_size=2, stride=2)

        dec5 = self.dec5(F.max_pool2d(enc4, kernel_size=2, stride=2))
        dec4 = self.dec4(torch.cat((enc4, dec5), dim=1))
        dec3 = self.dec3(torch.cat((enc3, dec4), dim=1))
        dec2 = self.dec2(torch.cat((enc2, dec3), dim=1))
        dec1 = self.dec1(torch.cat((enc1, dec2), dim=1))
        return dec1, dec2, dec3, dec4


class MeCSAFNet(nn.Module):
    """Two-branch MeCSAFNet.

    Default mode (``branch_channels=None``): ``in_channels`` must be 4-6; the
    first three channels are RGB (pretrained stem kept as-is) and the remaining
    1-3 channels feed the second branch (mean-RGB stem).

    Custom split mode: ``branch_channels=(c1, c2)`` with ``c1 + c2 ==
    in_channels``. ``x[:, :c1]`` feeds the first branch and ``x[:, c1:]`` the
    second. A branch with ``c1 == 3`` and no ``rgb_indices`` keeps the
    pretrained RGB stem; otherwise its stem uses mean-RGB kernels, with
    ``rgb_indices`` (positions within branch 1, in R, G, B order) receiving the
    original R, G, B kernels. The second branch always uses mean-RGB kernels.
    Each ConvNeXt stem is followed by LayerNorm, so the stem output scale is
    normalised regardless of the channel count.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        variant: str = "base",
        branch_channels: Optional[Sequence[int]] = None,
        rgb_indices: Optional[Sequence[int]] = None,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if branch_channels is None:
            if not 4 <= in_channels <= 6:
                raise ValueError(
                    "MeCSAFNet expects 4 to 6 channels: RGB first, followed by "
                    "one to three non-visible or derived bands."
                )
            if rgb_indices is not None:
                raise ValueError("rgb_indices requires branch_channels to be set.")
            first_channels, second_channels = 3, in_channels - 3
            average_first_stem = False
        else:
            branch_channels = tuple(int(channels) for channels in branch_channels)
            if len(branch_channels) != 2 or min(branch_channels) < 1:
                raise ValueError("branch_channels must be two positive integers.")
            if sum(branch_channels) != in_channels:
                raise ValueError(
                    f"branch_channels {branch_channels} must sum to in_channels "
                    f"({in_channels})."
                )
            first_channels, second_channels = branch_channels
            average_first_stem = not (first_channels == 3 and rgb_indices is None)
        if num_classes < 1:
            raise ValueError("num_classes must be at least 1.")
        if not isinstance(variant, str):
            raise TypeError("variant must be a string.")
        variant = variant.lower().strip()
        if variant not in _VARIANT_CHANNELS:
            raise ValueError(
                f"Unknown ConvNeXt variant '{variant}'. "
                f"Expected one of {sorted(_VARIANT_CHANNELS)}."
            )

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.variant = variant
        self.branch_channels = (first_channels, second_channels)

        self.visible_branch = ConvNeXtDecoderBranch(
            in_channels=first_channels,
            variant=variant,
            average_input_stem=average_first_stem,
            rgb_indices=rgb_indices,
            pretrained=pretrained,
        )
        self.non_visible_branch = ConvNeXtDecoderBranch(
            in_channels=second_channels,
            variant=variant,
            average_input_stem=True,
            pretrained=pretrained,
        )
        self.fpn = FPNFuse((32, 64, 128, 256), 32)
        self.segmentation_head = nn.Conv2d(
            32,
            num_classes,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError("Expected input with shape [batch, channels, height, width].")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, received {x.shape[1]}."
            )
        height, width = x.shape[-2:]
        if height % 128 != 0 or width % 128 != 0:
            raise ValueError(
                "MeCSAFNet requires height and width divisible by 128; "
                f"received {height}x{width}."
            )

        split = self.branch_channels[0]
        visible = x[:, :split]
        non_visible = x[:, split:]
        visible_features = self.visible_branch(visible)
        non_visible_features = self.non_visible_branch(non_visible)
        fused_features = [
            torch.cat((visible_feature, non_visible_feature), dim=1)
            for visible_feature, non_visible_feature in zip(
                visible_features,
                non_visible_features,
            )
        ]
        fused = self.fpn(fused_features)
        fused = F.interpolate(
            fused,
            size=(height, width),
            mode="bicubic",
            align_corners=True,
        )
        return self.segmentation_head(fused)


__all__ = ["MeCSAFNet"]
