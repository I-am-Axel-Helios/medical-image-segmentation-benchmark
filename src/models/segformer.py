import torch
import torch.nn as nn
import torch.nn.functional as F

class OverlapPatchEmbedding(nn.Module):
    """Convert spatial feature maps into overlapping patch embeddings."""

    def __init__(self, in_channels: int, embed_dim: int, kernel_size: int, stride: int):
        super().__init__()

        self.projection = nn.Conv2d(in_channels, embed_dim, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2)
        self.normalization = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """Return normalized patch tokens and their spatial dimensions."""

        x = self.projection(x)
        height, width = x.shape[-2:]

        x = x.flatten(2).transpose(1, 2)
        x = self.normalization(x)

        return x, height, width

class EfficientSelfAttention(nn.Module):
    """Apply multi-head self-attention with spatial reduction."""

    def __init__(self, embed_dim: int, num_heads: int, sr_ratio: int = 1):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.sr_ratio = sr_ratio

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key_value = nn.Linear(embed_dim, 2 * embed_dim)
        self.projection = nn.Linear(embed_dim, embed_dim)

        if sr_ratio > 1:
            self.spatial_reduction = nn.Conv2d(embed_dim, embed_dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.normalization = nn.LayerNorm(embed_dim)
        else:
            self.spatial_reduction = None
            self.normalization = None

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """Compute attention while preserving the original token count."""

        batch_size, num_tokens, channels = x.shape

        q = self.query(x)
        q = q.reshape(batch_size, num_tokens, self.num_heads, self.head_dim)
        q = q.transpose(1, 2)

        if self.spatial_reduction is not None:
            reduced = x.transpose(1, 2).reshape(batch_size, channels, height, width)
            reduced = self.spatial_reduction(reduced)
            reduced = reduced.flatten(2).transpose(1, 2)
            reduced = self.normalization(reduced)
        else:
            reduced = x

        kv = self.key_value(reduced)
        kv = kv.reshape(batch_size, -1, 2, self.num_heads, self.head_dim)
        kv = kv.permute(2, 0, 3, 1, 4)

        k, v = kv.unbind(0)

        output = F.scaled_dot_product_attention(q, k, v)
        output = output.transpose(1, 2).reshape(batch_size, num_tokens, channels)
        output = self.projection(output)

        return output

class MixFFN(nn.Module):
    """Combine channel-wise transformations with local spatial information."""

    def __init__(self, embed_dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()

        hidden_dim = int(embed_dim * mlp_ratio)

        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.depthwise_conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """Transform tokens while incorporating local spatial information."""

        batch_size = x.shape[0]

        x = self.fc1(x)

        x = x.transpose(1, 2).reshape(batch_size, -1, height, width)
        x = self.depthwise_conv(x)
        x = x.flatten(2).transpose(1, 2)

        x = self.activation(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.dropout(x)

        return x

class TransformerBlock(nn.Module):
    """Combine efficient self-attention and Mix-FFN with residual connections."""

    def __init__(self, embed_dim: int, num_heads: int, sr_ratio: int = 1, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = EfficientSelfAttention(embed_dim, num_heads, sr_ratio)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MixFFN(embed_dim, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """Refine token represetations while preserving their dimensions"""

        x = x + self.attention(self.norm1(x), height, width)
        x = x + self.mlp(self.norm2(x), height, width)

        return x

class MixTransformerStage(nn.Module):
    """Extract hierarchical features using patch embedding and Transformer blocks."""

    def __init__(self, in_channels: int, embed_dim: int, patch_size: int, stride: int, depth: int, num_heads: int, sr_ratio: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()

        self.patch_embedding = OverlapPatchEmbedding(
            in_channels=in_channels,
            embed_dim=embed_dim,
            kernel_size=patch_size,
            stride=stride,
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, sr_ratio, mlp_ratio, dropout)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convert an input feature map into a refined spatial feature map."""

        tokens, height, width = self.patch_embedding(x)

        for block in self.blocks:
            tokens = block(tokens, height, width)

        tokens = self.norm(tokens)

        batch_size, _, channels = tokens.shape
        features = tokens.transpose(1, 2).reshape(batch_size, channels, height, width)

        return features

class MixTransformerEncoder(nn.Module):
    """Extract four hierarchical feature maps using a MiT-B0 encoder."""

    def __init__(self, in_channels: int = 3, dropout: float = 0.0):
        super().__init__()

        self.stage1 = MixTransformerStage(
            in_channels=in_channels,
            embed_dim=32,
            patch_size=7,
            stride=4,
            depth=2,
            num_heads=1,
            sr_ratio=8,
            dropout=dropout,
        )

        self.stage2 = MixTransformerStage(
            in_channels=32,
            embed_dim=64,
            patch_size=3,
            stride=2,
            depth=2,
            num_heads=2,
            sr_ratio=4,
            dropout=dropout,
        )

        self.stage3 = MixTransformerStage(
            in_channels=64,
            embed_dim=160,
            patch_size=3,
            stride=2,
            depth=2,
            num_heads=5,
            sr_ratio=2,
            dropout=dropout,
        )

        self.stage4 = MixTransformerStage(
            in_channels=160,
            embed_dim=256,
            patch_size=3,
            stride=2,
            depth=2,
            num_heads=8,
            sr_ratio=1,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return muti-scale feature maps from all four encoder stages."""

        features1 = self.stage1(x)
        features2 = self.stage2(features1)
        features3 = self.stage3(features2)
        features4 = self.stage4(features3)

        return features1, features2, features3, features4

class MLPProjection(nn.Module):
    """Project spatial features into a common embedding dimension."""

    def __init__(self, in_channels: int, embed_dim: int):
        super().__init__()

        self.projection = nn.Linear(in_channels, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project each spatial location while preserving its position."""

        batch_size, _, height, width = x.shape

        tokens = x.flatten(2).transpose(1, 2)
        tokens = self.projection(tokens)

        features = tokens.transpose(1, 2).reshape(batch_size, -1, height, width)

        return features

class SegFormerDecoder(nn.Module):
    """Fuse hierarchical encoder features into segmentation logits."""

    def __init__(self, in_channels: tuple[int, ...] = (32, 64, 160, 256), embed_dim: int = 256, out_channels: int = 1, dropout: float = 0.1):
        super().__init__()

        self.projections = nn.ModuleList([MLPProjection(channels, embed_dim) for channels in in_channels])

        self.fusion = nn.Sequential(
            nn.Conv2d(len(in_channels) * embed_dim, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )

        self.dropout = nn.Dropout2d(dropout)
        self.classifier = nn.Conv2d(embed_dim, out_channels, kernel_size=1)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Project, align and fuse multi-scale encoder features."""

        if len(features) != len(self.projections):
            raise ValueError("Unexpected number of encoder feature maps.")

        target_size = features[0].shape[-2:]
        projected_features = []

        for feature, projection in zip(features, self.projections):
            projected = projection(feature)

            if projected.shape[-2:] != target_size:
                projected = F.interpolate(projected, size=target_size, mode="bilinear", align_corners=False)

            projected_features.append(projected)

        fused = torch.cat(projected_features, dim=1)
        fused = self.fusion(fused)
        fused = self.dropout(fused)

        return self.classifier(fused)

class SegFormer(nn.Module):
    """Implement SegFormer-B0 for semantic segmentation."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, embed_dim: int = 256, encoder_dropout: float = 0.0, decoder_dropout: float = 0.1):
        super().__init__()

        self.encoder = MixTransformerEncoder(in_channels=in_channels, dropout=encoder_dropout)

        self.decoder = SegFormerDecoder(
            in_channels=(32, 64, 160, 256),
            embed_dim=embed_dim,
            out_channels=out_channels,
            dropout=decoder_dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return segmentation logits at the input spatial resolution."""

        input_size = x.shape[-2:]

        features = self.encoder(x)
        logits = self.decoder(features)

        logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)

        return logits