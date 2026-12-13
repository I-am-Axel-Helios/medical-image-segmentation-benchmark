"""U-Net architecture for medical image segmentation"""

import torch
from torch import nn

class DoubleConv(nn.Module):
    """Apply two convolution, batch normalization and ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()

        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform input features while preserving spatial dimensions."""
        return self.double_conv(x)

class Down(nn.Module):
    """Downsample feature maps and extract higher-level features."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()

        self.down = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reduce spatial dimensions and transform input channels."""
        return self.down(x)

class Up(nn.Module):
    """Upsample and fuse decoder features with encoder skip features."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()

        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2, bias=True)
        self.conv = DoubleConv(2 * out_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Upsample decoder features and combine them with encoder features.

        Args:
            x: Decoder feature tensor.
            skip: Encoder feature tensor at the corresponding level.

        Returns:
            Fused feature tensor with increased spatial resolution.

        Raises:
            ValueError: If the upsampled and skip tensors are incompatible.
        """
        x = self.up(x)

        if x.shape != skip.shape:
            raise ValueError(f"Incompatible feature shapes: upsampled={tuple(x.shape)}, skip={tuple(skip.shape)}.")

        x = torch.cat([x, skip], dim=1)

        return self.conv(x)

class UNet(nn.Module):
    """Four-level U-Net for dense image segmentation."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()

        for name, value in (("in_channels", in_channels), ("out_channels", out_channels), ("base_channels", base_channels)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels

        self.inc = DoubleConv(in_channels, base_channels)

        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, base_channels * 16)

        self.up1 = Up(base_channels * 16, base_channels * 8)
        self.up2 = Up(base_channels * 8, base_channels * 4)
        self.up3 = Up(base_channels * 4, base_channels * 2)
        self.up4 = Up(base_channels * 2, base_channels)

        self.outc = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate pixel-wise segmentation logits.

        Args:
            x: Input tensor of shape (B, C, H, W), with spatial
                dimensions divisible by 16.

        Returns:
            Raw logits of shape (B, out_channels, H, W).

        Raises:
            ValueError: If the input shape is incompatible with the model.
        """
        if x.ndim != 4:
            raise ValueError("Expected a four-dimensional input tensor (B, C, H, W).")

        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {x.shape[1]}.")

        height, width = x.shape[-2:]

        if height < 16 or width < 16 or height % 16 != 0 or width % 16 != 0:
            raise ValueError("Input height and width must be positive multiples of 16.")

        if x.shape[0] == 0:
            raise ValueError("Input batch must not be empty.")

        if self.training and x.shape[0] * (height // 16) * (width // 16) <= 1:
            raise ValueError("Batch normalization requires more than one value per bottleneck channel during training.")

        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        return self.outc(x)
