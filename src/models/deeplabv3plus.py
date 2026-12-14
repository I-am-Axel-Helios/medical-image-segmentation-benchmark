import torch

from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50, ResNet50_Weights


class ConvBNReLU(nn.Sequential):
    """Apply convolution, batch normalization, and ReLU activation."""

    def __init__(
        self,
        in_channels: int, out_channels: int,
        kernel_size: int = 3, stride: int = 1, dilation: int = 1
    ) -> None:
        padding = dilation * (kernel_size - 1) // 2

        super().__init__(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

class ASPPPooling(nn.Module):
    """Extract and broadcast global contextual features."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.projection = ConvBNReLU(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return global features at the input spatial resolution."""
        spatial_size = x.shape[-2:]

        x = self.pool(x)
        x = self.projection(x)
        x = F.interpolate(x, size=spatial_size, mode="bilinear", align_corners=False)

        return x

class ASPP(nn.Module):
    """Extract multi-scale contextual features using parallel atrous convolutions."""

    def __init__(
        self,
        in_channels: int, out_channels: int = 256,
        atrous_rates: tuple[int, ...] = (6, 12, 18),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        branches = [ConvBNReLU(in_channels, out_channels, kernel_size=1)]

        for rate in atrous_rates:
            branches.append(ConvBNReLU(in_channels, out_channels, kernel_size=3, dilation=rate))

        branches.append(ASPPPooling(in_channels, out_channels))

        self.branches = nn.ModuleList(branches)

        concatenated_channels = len(branches) * out_channels

        self.projection = nn.Sequential(
            ConvBNReLU(concatenated_channels, out_channels, kernel_size=1),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Combine and project multi-scale contextual features."""
        features = [branch(x) for branch in self.branches]

        x = torch.cat(features, dim=1)
        x = self.projection(x)

        return x

class ResNetBackbone(nn.Module):
    """Extract low-level and high-level features using a ResNet-50 backbone."""

    def __init__(self, pretrained: bool = False, output_stride: int = 16) -> None:
        super().__init__()

        if output_stride not in (8, 16):
            raise ValueError("Output stride must be either 8 or 16.")

        weights = ResNet50_Weights.DEFAULT if pretrained else None

        if output_stride == 16:
            replace_stride_with_dilation = [False, False, True]
        else:
            replace_stride_with_dilation = [False, True, True]

        backbone = resnet50(weights=weights, replace_stride_with_dilation=replace_stride_with_dilation)

        self.output_stride = output_stride
        self.low_level_channels = 256
        self.high_level_channels = 2048

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return low-level and high-level spatial feature maps."""
        x = self.stem(x)

        low_level_features = self.layer1(x)

        x = self.layer2(low_level_features)
        x = self.layer3(x)
        high_level_features = self.layer4(x)

        return low_level_features, high_level_features

class DeepLabV3PlusDecoder(nn.Module):
    """Fuse contextual and low-level features for spatial refinement."""

    def __init__(
        self,
        low_level_channels: int = 256,
        aspp_channels: int = 256,
        low_level_projection_channels: int = 48,
        decoder_channels: int = 256,
        out_channels: int = 1,
    ) -> None:
        super().__init__()

        self.low_level_projection = ConvBNReLU(low_level_channels, low_level_projection_channels, kernel_size=1)

        fusion_channels = aspp_channels + low_level_projection_channels

        self.refinement = nn.Sequential(
            ConvBNReLU(fusion_channels, decoder_channels, kernel_size=3),
            ConvBNReLU(decoder_channels, decoder_channels, kernel_size=3),
        )

        self.classifier = nn.Conv2d(decoder_channels, out_channels, kernel_size=1)

    def forward(self, aspp_features: torch.Tensor, low_level_features: torch.Tensor) -> torch.Tensor:
        """Fuse multi-scale features and produce segmentation logits."""
        low_level_features = self.low_level_projection(low_level_features)

        spatial_size = low_level_features.shape[-2:]

        aspp_features = F.interpolate(aspp_features, size=spatial_size, mode="bilinear", align_corners=False)

        x = torch.cat([aspp_features, low_level_features], dim=1)
        x = self.refinement(x)
        logits = self.classifier(x)

        return logits


class DeepLabV3Plus(nn.Module):
    """Perform semantic segmentation using a DeepLabV3+ architecture."""

    def __init__(
        self,
        out_channels: int = 1,
        pretrained: bool = False,
        output_stride: int = 16,
        aspp_channels: int = 256,
        low_level_projection_channels: int = 48,
        decoder_channels: int = 256,
    ) -> None:
        super().__init__()

        if output_stride not in (8, 16):
            raise ValueError("Output stride must be either 8 or 16.")

        channel_values = {
            "out_channels": out_channels,
            "aspp_channels": aspp_channels,
            "low_level_projection_channels": low_level_projection_channels,
            "decoder_channels": decoder_channels,
        }

        for name, value in channel_values.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        self.output_stride = output_stride

        atrous_rates = (6, 12, 18) if output_stride == 16 else (12, 24, 36)

        self.backbone = ResNetBackbone(pretrained=pretrained, output_stride=output_stride)

        self.aspp = ASPP(
            in_channels=self.backbone.high_level_channels,
            out_channels=aspp_channels,
            atrous_rates=atrous_rates,
        )

        self.decoder = DeepLabV3PlusDecoder(
            low_level_channels=self.backbone.low_level_channels,
            aspp_channels=aspp_channels,
            low_level_projection_channels=low_level_projection_channels,
            decoder_channels=decoder_channels,
            out_channels=out_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return segmentation logits at the original input resolution."""
        input_size = x.shape[-2:]

        low_level_features, high_level_features = self.backbone(x)

        contextual_features = self.aspp(high_level_features)

        logits = self.decoder(contextual_features, low_level_features)

        logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)

        return logits