"""Unit tests for the SegFormer segmentation architecture."""

import unittest

import torch
import torch.nn as nn

from src.models.segformer import OverlapPatchEmbedding, EfficientSelfAttention, MixFFN, TransformerBlock, MixTransformerStage, MixTransformerEncoder, MLPProjection, SegFormerDecoder, SegFormer

class TestSegFormer(unittest.TestCase):
    """Test the complete SegFormer architecture."""

    def setUp(self):
        """Create a default SegFormer model in evaluation mode."""
        self.model = SegFormer().eval()

    def test_parameter_count(self):
        """Verify the default model parameter count."""
        num_parameters = sum(p.numel() for p in self.model.parameters())

        self.assertEqual(num_parameters, 3_714_401)

    def test_output_shape(self):
        """Verify that logits preserve the input spatial dimensions."""
        configurations = [
            (1, 32, 32),
            (2, 64, 64),
            (1, 128, 128),
            (2, 256, 256),
            (1, 64, 128),
            (1, 128, 64),
            (1, 65, 97),
            (1, 129, 193),
        ]

        for batch_size, height, width in configurations:
            with self.subTest(batch_size=batch_size, height=height, width=width):
                images = torch.randn(batch_size, 3, height, width)

                with torch.inference_mode():
                    logits = self.model(images)

                self.assertEqual(logits.shape, (batch_size, 1, height, width))

    def test_finite_output(self):
        """Verify that all output logits are finite."""
        images = torch.randn(2, 3, 64, 64)

        with torch.inference_mode():
            logits = self.model(images)

        self.assertTrue(torch.isfinite(logits).all().item())

    def test_output_dtype(self):
        """Verify that FP32 inputs produce FP32 logits."""
        images = torch.randn(1, 3, 64, 64, dtype=torch.float32)

        with torch.inference_mode():
            logits = self.model(images)

        self.assertEqual(logits.dtype, torch.float32)

    def test_configurable_output_channels(self):
        """Verify support for different output channel counts."""
        for out_channels in [1, 2, 3, 5]:
            with self.subTest(out_channels=out_channels):
                model = SegFormer(out_channels=out_channels).eval()
                images = torch.randn(1, 3, 64, 64)

                with torch.inference_mode():
                    logits = model(images)

                self.assertEqual(logits.shape, (1, out_channels, 64, 64))

    def test_configurable_input_channels(self):
        """Verify support for different input channel counts."""
        for in_channels in [1, 3, 4]:
            with self.subTest(in_channels=in_channels):
                model = SegFormer(in_channels=in_channels).eval()
                images = torch.randn(1, in_channels, 64, 64)

                with torch.inference_mode():
                    logits = model(images)

                self.assertEqual(logits.shape, (1, 1, 64, 64))

    def test_configurable_decoder_dimension(self):
        """Verify support for different decoder embedding dimensions."""
        for embed_dim in [64, 128, 256]:
            with self.subTest(embed_dim=embed_dim):
                model = SegFormer(embed_dim=embed_dim).eval()
                images = torch.randn(1, 3, 64, 64)

                with torch.inference_mode():
                    logits = model(images)

                self.assertEqual(logits.shape, (1, 1, 64, 64))

    def test_raw_logits(self):
        """Verify that the model does not apply output activation."""
        with torch.no_grad():
            self.model.decoder.classifier.weight.zero_()
            self.model.decoder.classifier.bias.fill_(-2.0)

        images = torch.randn(1, 3, 64, 64)

        with torch.inference_mode():
            logits = self.model(images)

        torch.testing.assert_close(logits, torch.full_like(logits, -2.0))

    def test_deterministic_evaluation(self):
        """Verify deterministic predictions in evaluation mode."""
        images = torch.randn(1, 3, 64, 64)

        with torch.inference_mode():
            first_output = self.model(images)
            second_output = self.model(images)

        torch.testing.assert_close(first_output, second_output)

    def test_backward(self):
        """Verify gradient propagation through the complete model."""
        model = self.model.train()
        images = torch.randn(2, 3, 64, 64)
        targets = torch.rand(2, 1, 64, 64)

        logits = model(images)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)

        loss.backward()

        self.assertTrue(torch.isfinite(loss).item())

        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad, f"Missing gradient: {name}")
                self.assertTrue(torch.isfinite(parameter.grad).all().item(), f"Non-finite gradient: {name}")

    def test_optimizer_step(self):
        """Verify that an optimizer step updates model weights."""
        model = self.model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        images = torch.randn(2, 3, 64, 64)
        targets = torch.rand(2, 1, 64, 64)

        initial_weights = model.decoder.classifier.weight.detach().clone()

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)

        loss.backward()
        optimizer.step()

        updated_weights = model.decoder.classifier.weight.detach()

        self.assertFalse(torch.equal(initial_weights, updated_weights))

class TestOverlapPatchEmbedding(unittest.TestCase):
    """Test overlapping patch embedding operations."""

    def setUp(self):
        """Initialize the patch embedding module."""

        torch.manual_seed(42)

        self.module = OverlapPatchEmbedding(
            in_channels=3,
            embed_dim=32,
            kernel_size=7,
            stride=4,
        )

    def test_output_shapes(self):
        """Verify token shapes for different input resolutions."""

        configurations = [
            (2, 256, 256, 64, 64),
            (1, 128, 128, 32, 32),
            (2, 128, 192, 32, 48),
            (1, 129, 193, 33, 49),
        ]

        for batch_size, height, width, expected_height, expected_width in configurations:
            with self.subTest(batch_size=batch_size, height=height, width=width):
                x = torch.randn(batch_size, 3, height, width)

                tokens, output_height, output_width = self.module(x)

                self.assertEqual(output_height, expected_height)
                self.assertEqual(output_width, expected_width)
                self.assertEqual(tokens.shape, (batch_size, expected_height * expected_width, 32))

    def test_output_is_finite(self):
        """Verify that all output tokens are finite."""

        x = torch.randn(2, 3, 64, 64)

        tokens, _, _ = self.module(x)

        self.assertTrue(torch.isfinite(tokens).all().item())

    def test_layer_normalization(self):
        """Verify normalization across embedding dimensions."""

        x = torch.randn(2, 3, 64, 64)

        tokens, _, _ = self.module(x)

        means = tokens.mean(dim=-1)
        variances = tokens.var(dim=-1, unbiased=False)

        self.assertTrue(torch.allclose(means, torch.zeros_like(means), atol=1e-5))
        self.assertTrue(torch.allclose(variances, torch.ones_like(variances), atol=1e-3))

    def test_projection_configuration(self):
        """Verify the overlapping convolution configuration."""

        projection = self.module.projection

        self.assertEqual(projection.in_channels, 3)
        self.assertEqual(projection.out_channels, 32)
        self.assertEqual(projection.kernel_size, (7, 7))
        self.assertEqual(projection.stride, (4, 4))
        self.assertEqual(projection.padding, (3, 3))

        self.assertGreater(projection.kernel_size[0], projection.stride[0])

    def test_parameter_count(self):
        """Verify the number of trainable parameters."""

        parameter_count = sum(parameter.numel() for parameter in self.module.parameters() if parameter.requires_grad)
        self.assertEqual(parameter_count, 4800)

    def test_backward_pass(self):
        """Verify gradient propagation through the embedding module."""

        x = torch.randn(2, 3, 64, 64, requires_grad=True)

        tokens, _, _ = self.module(x)

        loss = tokens.square().mean()

        loss.backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())
        self.assertGreater(x.grad.norm().item(), 0.0)

        for name, parameter in self.module.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

class TestEfficientSelfAttention(unittest.TestCase):
    """Test efficient self-attention operations."""

    def setUp(self):
        """Initialize the attention module."""

        torch.manual_seed(42)

        self.module = EfficientSelfAttention(
            embed_dim=32,
            num_heads=1,
            sr_ratio=8,
        )

    def test_output_shapes(self):
        """Verify output shapes for different spatial configurations."""

        configurations = [
            (2, 64, 64),
            (1, 32, 32),
            (2, 32, 48),
            (1, 33, 49),
        ]

        for batch_size, height, width in configurations:
            with self.subTest(batch_size=batch_size, height=height, width=width):
                x = torch.randn(batch_size, height * width, 32)

                output = self.module(x, height, width)

                self.assertEqual(output.shape, x.shape)

    def test_output_is_finite(self):
        """Verify that attention outputs are finite."""

        x = torch.randn(2, 1024, 32)

        output = self.module(x, 32, 32)

        self.assertTrue(torch.isfinite(output).all().item())

    def test_spatial_reduction_configuration(self):
        """Verify the spatial reduction convolution."""

        reduction = self.module.spatial_reduction

        self.assertIsInstance(reduction, nn.Conv2d)
        self.assertEqual(reduction.in_channels, 32)
        self.assertEqual(reduction.out_channels, 32)
        self.assertEqual(reduction.kernel_size, (8, 8))
        self.assertEqual(reduction.stride, (8, 8))

        self.assertIsInstance(self.module.normalization, nn.LayerNorm)

    def test_spatial_reduction_output_shape(self):
        """Verify the reduced spatial dimensions."""

        x = torch.randn(2, 32, 64, 64)

        reduced = self.module.spatial_reduction(x)

        self.assertEqual(reduced.shape, (2, 32, 8, 8))

    def test_attention_without_spatial_reduction(self):
        """Verify attention when spatial reduction is disabled."""

        module = EfficientSelfAttention(
            embed_dim=32,
            num_heads=1,
            sr_ratio=1,
        )

        x = torch.randn(2, 64, 32)

        output = module(x, 8, 8)

        self.assertIsNone(module.spatial_reduction)
        self.assertIsNone(module.normalization)
        self.assertEqual(output.shape, x.shape)
        self.assertTrue(torch.isfinite(output).all().item())

    def test_multi_head_attention(self):
        """Verify attention with different numbers of heads."""

        configurations = [
            (32, 1, 8),
            (64, 2, 4),
            (160, 5, 2),
            (256, 8, 1),
        ]

        for embed_dim, num_heads, sr_ratio in configurations:
            with self.subTest(embed_dim=embed_dim, num_heads=num_heads, sr_ratio=sr_ratio):
                module = EfficientSelfAttention(embed_dim, num_heads, sr_ratio)

                x = torch.randn(2, 64, embed_dim)

                output = module(x, 8, 8)

                self.assertEqual(module.head_dim, embed_dim // num_heads)
                self.assertEqual(output.shape, x.shape)
                self.assertTrue(torch.isfinite(output).all().item())

    def test_invalid_embedding_dimension(self):
        """Reject embedding dimensions incompatible with the head count."""

        with self.assertRaisesRegex(ValueError, "embed_dim must be divisible by num_heads"):
            EfficientSelfAttention(embed_dim=32, num_heads=3)

    def test_parameter_count(self):
        """Verify the number of trainable parameters."""

        parameter_count = sum(parameter.numel() for parameter in self.module.parameters() if parameter.requires_grad)

        self.assertEqual(parameter_count, 69856)

    def test_backward_pass(self):
        """Verify gradient propagation through the attention module."""

        x = torch.randn(2, 1024, 32, requires_grad=True)

        output = self.module(x, 32, 32)

        loss = output.square().mean()

        loss.backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())
        self.assertGreater(x.grad.norm().item(), 0.0)

        for name, parameter in self.module.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())
                self.assertGreater(parameter.grad.norm().item(), 0.0)

class TestMixFFN(unittest.TestCase):
    """Test the Mix Feed-Forward Network."""

    def setUp(self):
        """Initialize a standard MixFFN module."""

        torch.manual_seed(42)

        self.embed_dim = 32
        self.hidden_dim = 128
        self.module = MixFFN(embed_dim=self.embed_dim, mlp_ratio=4.0, dropout=0.0)

    def test_first_linear_projection(self):
        """Verify the expansion of the embedding dimension."""

        self.assertIsInstance(self.module.fc1, nn.Linear)
        self.assertEqual(self.module.fc1.in_features, self.embed_dim)
        self.assertEqual(self.module.fc1.out_features, self.hidden_dim)

    def test_depthwise_convolution_configuration(self):
        """Verify the depthwise convolution configuration."""

        convolution = self.module.depthwise_conv

        self.assertIsInstance(convolution, nn.Conv2d)
        self.assertEqual(convolution.in_channels, self.hidden_dim)
        self.assertEqual(convolution.out_channels, self.hidden_dim)
        self.assertEqual(convolution.kernel_size, (3, 3))
        self.assertEqual(convolution.padding, (1, 1))
        self.assertEqual(convolution.stride, (1, 1))
        self.assertEqual(convolution.groups, self.hidden_dim)

    def test_activation_type(self):
        """Verify that the activation is GELU."""

        self.assertIsInstance(self.module.activation, nn.GELU)

    def test_second_linear_projection(self):
        """Verify the restoration of the embedding dimension."""

        self.assertIsInstance(self.module.fc2, nn.Linear)
        self.assertEqual(self.module.fc2.in_features, self.hidden_dim)
        self.assertEqual(self.module.fc2.out_features, self.embed_dim)

    def test_dropout_configuration(self):
        """Verify the configured dropout probability."""

        for probability in [0.0, 0.1, 0.5]:
            with self.subTest(probability=probability):
                module = MixFFN(embed_dim=32, dropout=probability)

                self.assertIsInstance(module.dropout, nn.Dropout)
                self.assertEqual(module.dropout.p, probability)

    def test_output_shape(self):
        """Verify output shapes for different spatial resolutions."""

        configurations = [
            (1, 8, 8),
            (2, 16, 16),
            (2, 16, 24),
            (1, 7, 11),
            (2, 64, 64),
        ]

        for batch_size, height, width in configurations:
            with self.subTest(batch_size=batch_size, height=height, width=width):
                tokens = torch.randn(batch_size, height * width, self.embed_dim)

                output = self.module(tokens, height, width)

                self.assertEqual(output.shape, tokens.shape)

    def test_output_is_finite(self):
        """Verify that the output contains only finite values."""

        tokens = torch.randn(2, 256, self.embed_dim)

        output = self.module(tokens, 16, 16)

        self.assertTrue(torch.isfinite(output).all().item())

    def test_mlp_ratio(self):
        """Verify the hidden dimension for different expansion ratios."""

        for ratio in [1.0, 2.0, 3.0, 4.0, 1.5]:
            with self.subTest(ratio=ratio):
                module = MixFFN(embed_dim=32, mlp_ratio=ratio)
                expected_hidden_dim = int(32 * ratio)

                self.assertEqual(module.fc1.out_features, expected_hidden_dim)
                self.assertEqual(module.depthwise_conv.groups, expected_hidden_dim)
                self.assertEqual(module.fc2.in_features, expected_hidden_dim)

    def test_parameter_count(self):
        """Verify the expected number of trainable parameters."""

        parameter_count = sum(parameter.numel() for parameter in self.module.parameters() if parameter.requires_grad)

        self.assertEqual(parameter_count, 9632)

    def test_evaluation_mode_is_deterministic(self):
        """Verify that dropout is disabled during evaluation."""

        module = MixFFN(embed_dim=32, dropout=0.5)
        module.eval()

        tokens = torch.randn(2, 64, 32)

        with torch.no_grad():
            first_output = module(tokens, 8, 8)
            second_output = module(tokens, 8, 8)

        self.assertTrue(torch.equal(first_output, second_output))

    def test_training_mode_dropout(self):
        """Verify that dropout introduces stochasticity during training."""

        module = MixFFN(embed_dim=32, dropout=0.5)
        module.train()

        tokens = torch.randn(2, 64, 32)

        torch.manual_seed(42)
        first_output = module(tokens, 8, 8)

        torch.manual_seed(43)
        second_output = module(tokens, 8, 8)

        self.assertFalse(torch.equal(first_output, second_output))

    def test_backward_propagation(self):
        """Verify gradient propagation through the complete module."""

        tokens = torch.randn(2, 64, self.embed_dim, requires_grad=True)

        output = self.module(tokens, 8, 8)
        loss = output.square().mean()

        loss.backward()

        self.assertIsNotNone(tokens.grad)
        self.assertTrue(torch.isfinite(tokens.grad).all().item())
        self.assertGreater(tokens.grad.abs().sum().item(), 0.0)

        for name, parameter in self.module.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())
                self.assertGreater(parameter.grad.abs().sum().item(), 0.0)

class TestTransformerBlock(unittest.TestCase):
    """Test the SegFormer Transformer block."""

    def setUp(self):
        """Initialize a standard Transformer block."""

        torch.manual_seed(42)

        self.embed_dim = 32
        self.module = TransformerBlock(embed_dim=32, num_heads=1, sr_ratio=8, mlp_ratio=4.0, dropout=0.0)

    def test_first_normalization(self):
        """Verify the first LayerNorm configuration."""

        self.assertIsInstance(self.module.norm1, nn.LayerNorm)
        self.assertEqual(self.module.norm1.normalized_shape, (self.embed_dim,))

    def test_second_normalization(self):
        """Verify the second LayerNorm configuration."""

        self.assertIsInstance(self.module.norm2, nn.LayerNorm)
        self.assertEqual(self.module.norm2.normalized_shape, (self.embed_dim,))

    def test_attention_type(self):
        """Verify the attention module type."""

        self.assertIsInstance(self.module.attention, EfficientSelfAttention)

    def test_mlp_type(self):
        """Verify the feed-forward module type."""

        self.assertIsInstance(self.module.mlp, MixFFN)

    def test_output_shape(self):
        """Verify shape preservation across spatial resolutions."""

        configurations = [
            (1, 8, 8),
            (2, 16, 16),
            (2, 16, 24),
            (1, 17, 25),
            (2, 64, 64),
        ]

        for batch_size, height, width in configurations:
            with self.subTest(batch_size=batch_size, height=height, width=width):
                tokens = torch.randn(batch_size, height * width, self.embed_dim)

                output = self.module(tokens, height, width)

                self.assertEqual(output.shape, tokens.shape)

    def test_output_is_finite(self):
        """Verify numerical stability of the output."""

        tokens = torch.randn(2, 256, self.embed_dim)

        output = self.module(tokens, 16, 16)

        self.assertTrue(torch.isfinite(output).all().item())

    def test_parameter_count(self):
        """Verify the expected number of trainable parameters."""

        parameter_count = sum(parameter.numel() for parameter in self.module.parameters() if parameter.requires_grad)

        self.assertEqual(parameter_count, 79616)

    def test_residual_connections(self):
        """Verify the identity mapping when both branches are zero."""

        with torch.no_grad():
            for parameter in self.module.attention.parameters():
                parameter.zero_()

            for parameter in self.module.mlp.parameters():
                parameter.zero_()

        tokens = torch.randn(2, 256, self.embed_dim)

        output = self.module(tokens, 16, 16)

        torch.testing.assert_close(output, tokens, rtol=0.0, atol=0.0)

    def test_forward_computation(self):
        """Verify the complete pre-normalization residual computation."""

        tokens = torch.randn(2, 256, self.embed_dim)

        self.module.eval()

        with torch.no_grad():
            intermediate = tokens + self.module.attention(self.module.norm1(tokens), 16, 16)
            expected = intermediate + self.module.mlp(self.module.norm2(intermediate), 16, 16)
            output = self.module(tokens, 16, 16)

        torch.testing.assert_close(output, expected)

    def test_evaluation_mode_is_deterministic(self):
        """Verify deterministic predictions during evaluation."""

        module = TransformerBlock(embed_dim=32, num_heads=1, sr_ratio=8, dropout=0.5)
        module.eval()

        tokens = torch.randn(2, 256, 32)

        with torch.no_grad():
            first_output = module(tokens, 16, 16)
            second_output = module(tokens, 16, 16)

        self.assertTrue(torch.equal(first_output, second_output))

    def test_backward_propagation(self):
        """Verify gradient propagation through the complete block."""

        tokens = torch.randn(2, 256, self.embed_dim, requires_grad=True)

        output = self.module(tokens, 16, 16)
        loss = output.square().mean()

        loss.backward()

        self.assertIsNotNone(tokens.grad)
        self.assertTrue(torch.isfinite(tokens.grad).all().item())
        self.assertGreater(tokens.grad.abs().sum().item(), 0.0)

        for name, parameter in self.module.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

        attention_gradient = sum(parameter.grad.abs().sum().item() for parameter in self.module.attention.parameters())
        mlp_gradient = sum(parameter.grad.abs().sum().item() for parameter in self.module.mlp.parameters())

        self.assertGreater(attention_gradient, 0.0)
        self.assertGreater(mlp_gradient, 0.0)

class TestMixTransformerStage(unittest.TestCase):
    """Test hierarchical Transformer feature extraction."""

    def setUp(self):
        torch.manual_seed(42)

        self.module = MixTransformerStage(
            in_channels=3,
            embed_dim=32,
            patch_size=7,
            stride=4,
            depth=2,
            num_heads=1,
            sr_ratio=8,
        )

        self.module.eval()

    def test_patch_embedding_type(self):
        """Verify the patch embedding module."""

        self.assertIsInstance(self.module.patch_embedding, OverlapPatchEmbedding)

    def test_patch_embedding_configuration(self):
        """Verify the patch embedding convolution."""

        projection = self.module.patch_embedding.projection

        self.assertEqual(projection.in_channels, 3)
        self.assertEqual(projection.out_channels, 32)
        self.assertEqual(projection.kernel_size, (7, 7))
        self.assertEqual(projection.stride, (4, 4))
        self.assertEqual(projection.padding, (3, 3))

    def test_transformer_blocks_type(self):
        """Verify the Transformer block container."""

        self.assertIsInstance(self.module.blocks, nn.ModuleList)

        for block in self.module.blocks:
            self.assertIsInstance(block, TransformerBlock)

    def test_configurable_depth(self):
        """Verify that the requested depth controls the block count."""

        for depth in (1, 2, 3):
            with self.subTest(depth=depth):
                module = MixTransformerStage(3, 32, 7, 4, depth, 1, 8)

                self.assertEqual(len(module.blocks), depth)

    def test_final_normalization(self):
        """Verify the final token normalization."""

        self.assertIsInstance(self.module.norm, nn.LayerNorm)
        self.assertEqual(self.module.norm.normalized_shape, (32,))

    def test_output_shapes(self):
        """Verify spatial reduction for different input resolutions."""

        cases = [
            ((2, 3, 128, 128), (2, 32, 32, 32)),
            ((1, 3, 128, 192), (1, 32, 32, 48)),
            ((1, 3, 129, 193), (1, 32, 33, 49)),
            ((2, 3, 64, 64), (2, 32, 16, 16)),
        ]

        for input_shape, expected_shape in cases:
            with self.subTest(input_shape=input_shape):
                x = torch.randn(*input_shape)

                with torch.no_grad():
                    output = self.module(x)

                self.assertEqual(tuple(output.shape), expected_shape)

    def test_parameter_count(self):
        """Verify the first-stage parameter count."""

        num_parameters = sum(p.numel() for p in self.module.parameters())

        self.assertEqual(num_parameters, 164096)

    def test_finite_output(self):
        """Verify numerical stability."""

        x = torch.randn(2, 3, 64, 64)

        with torch.no_grad():
            output = self.module(x)

        self.assertTrue(torch.isfinite(output).all().item())

    def test_output_normalization(self):
        """Verify channel-wise normalization at each spatial location."""

        x = torch.randn(2, 3, 64, 64)

        with torch.no_grad():
            output = self.module(x)

        channel_means = output.mean(dim=1)

        self.assertTrue(torch.allclose(channel_means, torch.zeros_like(channel_means), atol=1e-5))

    def test_backward(self):
        """Verify gradient propagation through the complete stage."""

        self.module.train()

        x = torch.randn(2, 3, 64, 64, requires_grad=True)
        output = self.module(x)
        target = torch.randn_like(output)
        loss = nn.functional.mse_loss(output, target)

        loss.backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())

        for name, parameter in self.module.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

class TestMixTransformerEncoder(unittest.TestCase):
    """Test the hierarchical MiT-B0 encoder."""

    def setUp(self):
        torch.manual_seed(42)

        self.module = MixTransformerEncoder()
        self.module.eval()

    def test_stage_types(self):
        """Verify that all encoder stages are correctly instantiated."""

        stages = (
            self.module.stage1,
            self.module.stage2,
            self.module.stage3,
            self.module.stage4,
        )

        for index, stage in enumerate(stages):
            with self.subTest(stage=index + 1):
                self.assertIsInstance(stage, MixTransformerStage)

    def test_stage_configurations(self):
        """Verify the MiT-B0 hierarchical configuration."""

        cases = [
            (self.module.stage1, 3, 32, 7, 4, 1, 8),
            (self.module.stage2, 32, 64, 3, 2, 2, 4),
            (self.module.stage3, 64, 160, 3, 2, 5, 2),
            (self.module.stage4, 160, 256, 3, 2, 8, 1),
        ]

        for stage, in_channels, embed_dim, kernel, stride, heads, sr_ratio in cases:
            with self.subTest(embed_dim=embed_dim):
                projection = stage.patch_embedding.projection

                self.assertEqual(projection.in_channels, in_channels)
                self.assertEqual(projection.out_channels, embed_dim)
                self.assertEqual(projection.kernel_size, (kernel, kernel))
                self.assertEqual(projection.stride, (stride, stride))
                self.assertEqual(len(stage.blocks), 2)

                for block in stage.blocks:
                    self.assertEqual(block.attention.num_heads, heads)
                    self.assertEqual(block.attention.sr_ratio, sr_ratio)

    def test_number_of_feature_maps(self):
        """Verify that the encoder returns four feature maps."""

        x = torch.randn(1, 3, 64, 64)

        with torch.no_grad():
            features = self.module(x)

        self.assertIsInstance(features, tuple)
        self.assertEqual(len(features), 4)

    def test_output_shapes(self):
        """Verify the hierarchical feature map dimensions."""

        cases = [
            (
                (1, 3, 256, 256),
                [(1, 32, 64, 64), (1, 64, 32, 32), (1, 160, 16, 16), (1, 256, 8, 8)],
            ),
            (
                (1, 3, 128, 192),
                [(1, 32, 32, 48), (1, 64, 16, 24), (1, 160, 8, 12), (1, 256, 4, 6)],
            ),
            (
                (1, 3, 129, 193),
                [(1, 32, 33, 49), (1, 64, 17, 25), (1, 160, 9, 13), (1, 256, 5, 7)],
            ),
        ]

        for input_shape, expected_shapes in cases:
            with self.subTest(input_shape=input_shape):
                x = torch.randn(*input_shape)

                with torch.no_grad():
                    features = self.module(x)

                self.assertEqual([tuple(feature.shape) for feature in features], expected_shapes)

    def test_custom_input_channels(self):
        """Verify support for grayscale input images."""

        module = MixTransformerEncoder(in_channels=1)
        module.eval()

        x = torch.randn(1, 1, 64, 64)

        with torch.no_grad():
            features = module(x)

        self.assertEqual(tuple(features[0].shape), (1, 32, 16, 16))
        self.assertEqual(tuple(features[-1].shape), (1, 256, 2, 2))

    def test_parameter_count(self):
        """Verify the MiT-B0 encoder parameter count."""

        num_parameters = sum(p.numel() for p in self.module.parameters())

        self.assertEqual(num_parameters, 3319392)

    def test_finite_features(self):
        """Verify numerical stability at every encoder stage."""

        x = torch.randn(2, 3, 64, 64)

        with torch.no_grad():
            features = self.module(x)

        for index, feature in enumerate(features):
            with self.subTest(stage=index + 1):
                self.assertTrue(torch.isfinite(feature).all().item())

    def test_backward(self):
        """Verify gradient propagation through all encoder stages."""

        self.module.train()

        x = torch.randn(2, 3, 64, 64, requires_grad=True)
        features = self.module(x)
        loss = sum(nn.functional.mse_loss(feature, torch.randn_like(feature)) for feature in features)

        loss.backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())

        for name, parameter in self.module.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

class TestMLPProjection(unittest.TestCase):
    """Test spatially independent feature projection."""

    def setUp(self):
        torch.manual_seed(42)

        self.module = MLPProjection(in_channels=32, embed_dim=256)

    def test_projection_type(self):
        """Verify the linear projection module."""

        self.assertIsInstance(self.module.projection, nn.Linear)

    def test_projection_configuration(self):
        """Verify input and output embedding dimensions."""

        self.assertEqual(self.module.projection.in_features, 32)
        self.assertEqual(self.module.projection.out_features, 256)

    def test_output_shapes(self):
        """Verify spatial dimension preservation."""

        cases = [
            ((2, 32, 16, 16), (2, 256, 16, 16)),
            ((1, 32, 8, 12), (1, 256, 8, 12)),
            ((1, 32, 7, 9), (1, 256, 7, 9)),
            ((1, 32, 1, 1), (1, 256, 1, 1)),
        ]

        for input_shape, expected_shape in cases:
            with self.subTest(input_shape=input_shape):
                x = torch.randn(*input_shape)
                output = self.module(x)

                self.assertEqual(tuple(output.shape), expected_shape)

    def test_parameter_count(self):
        """Verify the linear projection parameter count."""

        num_parameters = sum(p.numel() for p in self.module.parameters())

        self.assertEqual(num_parameters, 8448)

    def test_spatial_position_preservation(self):
        """Verify independent projection at each spatial location."""

        x = torch.randn(1, 32, 4, 5)
        output = self.module(x)

        for row, column in ((0, 0), (1, 2), (3, 4)):
            with self.subTest(row=row, column=column):
                expected = self.module.projection(x[:, :, row, column])

                self.assertTrue(torch.allclose(output[:, :, row, column], expected, atol=1e-6))

    def test_finite_output(self):
        """Verify numerical stability."""

        x = torch.randn(2, 32, 8, 8)
        output = self.module(x)

        self.assertTrue(torch.isfinite(output).all().item())

    def test_backward(self):
        """Verify input and parameter gradients."""

        x = torch.randn(2, 32, 8, 8, requires_grad=True)
        output = self.module(x)

        output.square().mean().backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())

        for parameter in self.module.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())

class TestSegFormerDecoder(unittest.TestCase):
    """Test multi-scale feature fusion and segmentation prediction."""

    def setUp(self):
        torch.manual_seed(42)

        self.module = SegFormerDecoder()
        self.module.eval()

    def create_features(self, batch_size=2):
        """Create synthetic hierarchical encoder features."""

        return [
            torch.randn(batch_size, 32, 16, 16),
            torch.randn(batch_size, 64, 8, 8),
            torch.randn(batch_size, 160, 4, 4),
            torch.randn(batch_size, 256, 2, 2),
        ]

    def test_projection_count(self):
        """Verify that each encoder stage has a projection."""

        self.assertIsInstance(self.module.projections, nn.ModuleList)
        self.assertEqual(len(self.module.projections), 4)

    def test_projection_configurations(self):
        """Verify projection dimensions for every encoder stage."""

        for projection, channels in zip(self.module.projections, (32, 64, 160, 256)):
            with self.subTest(channels=channels):
                self.assertIsInstance(projection, MLPProjection)
                self.assertEqual(projection.projection.in_features, channels)
                self.assertEqual(projection.projection.out_features, 256)

    def test_fusion_configuration(self):
        """Verify the feature fusion layers."""

        convolution = self.module.fusion[0]

        self.assertIsInstance(convolution, nn.Conv2d)
        self.assertEqual(convolution.in_channels, 1024)
        self.assertEqual(convolution.out_channels, 256)
        self.assertEqual(convolution.kernel_size, (1, 1))
        self.assertIsNone(convolution.bias)

        self.assertIsInstance(self.module.fusion[1], nn.BatchNorm2d)
        self.assertIsInstance(self.module.fusion[2], nn.ReLU)

    def test_dropout_configuration(self):
        """Verify configurable decoder dropout."""

        for probability in (0.0, 0.1, 0.3):
            with self.subTest(probability=probability):
                module = SegFormerDecoder(dropout=probability)

                self.assertIsInstance(module.dropout, nn.Dropout2d)
                self.assertEqual(module.dropout.p, probability)

    def test_classifier_configuration(self):
        """Verify binary segmentation output configuration."""

        classifier = self.module.classifier

        self.assertIsInstance(classifier, nn.Conv2d)
        self.assertEqual(classifier.in_channels, 256)
        self.assertEqual(classifier.out_channels, 1)
        self.assertEqual(classifier.kernel_size, (1, 1))

    def test_output_shape(self):
        """Verify the decoder output resolution."""

        features = self.create_features()

        with torch.no_grad():
            output = self.module(features)

        self.assertEqual(tuple(output.shape), (2, 1, 16, 16))

    def test_rectangular_features(self):
        """Verify alignment of rectangular feature maps."""

        features = [
            torch.randn(1, 32, 17, 25),
            torch.randn(1, 64, 9, 13),
            torch.randn(1, 160, 5, 7),
            torch.randn(1, 256, 3, 4),
        ]

        with torch.no_grad():
            output = self.module(features)

        self.assertEqual(tuple(output.shape), (1, 1, 17, 25))

    def test_custom_configuration(self):
        """Verify configurable embedding and output dimensions."""

        module = SegFormerDecoder(embed_dim=64, out_channels=3)
        module.eval()

        with torch.no_grad():
            output = module(self.create_features())

        self.assertEqual(tuple(output.shape), (2, 3, 16, 16))
        self.assertEqual(module.fusion[0].in_channels, 256)
        self.assertEqual(module.fusion[0].out_channels, 64)

    def test_invalid_feature_count(self):
        """Verify rejection of an unexpected number of feature maps."""

        features = self.create_features()

        for invalid_features in ([], features[:3], features + [features[-1]]):
            with self.subTest(num_features=len(invalid_features)):
                with self.assertRaisesRegex(ValueError, "Unexpected number of encoder feature maps"):
                    self.module(invalid_features)

    def test_parameter_count(self):
        """Verify the default decoder parameter count."""

        num_parameters = sum(p.numel() for p in self.module.parameters())

        self.assertEqual(num_parameters, 395009)

    def test_finite_output(self):
        """Verify numerical stability."""

        with torch.no_grad():
            output = self.module(self.create_features())

        self.assertTrue(torch.isfinite(output).all().item())

    def test_raw_logits(self):
        """Verify that the classifier output is not probability-constrained."""

        with torch.no_grad():
            self.module.classifier.weight.zero_()

            for bias in (-2.0, 2.0):
                with self.subTest(bias=bias):
                    self.module.classifier.bias.fill_(bias)
                    output = self.module(self.create_features())

                    self.assertTrue(torch.allclose(output, torch.full_like(output, bias)))

    def test_backward(self):
        """Verify gradient propagation through all decoder branches."""

        self.module.train()

        features = [feature.requires_grad_() for feature in self.create_features()]
        output = self.module(features)
        loss = nn.functional.mse_loss(output, torch.randn_like(output))

        loss.backward()

        for index, feature in enumerate(features):
            with self.subTest(feature=index):
                self.assertIsNotNone(feature.grad)
                self.assertTrue(torch.isfinite(feature.grad).all().item())
                self.assertGreater(feature.grad.abs().sum().item(), 0.0)

        for name, parameter in self.module.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

class TestSegFormer(unittest.TestCase):
    """Test the complete SegFormer segmentation architecture."""

    def setUp(self):
        torch.manual_seed(42)

        self.module = SegFormer()
        self.module.eval()

    def test_encoder_type(self):
        """Verify the encoder architecture."""

        self.assertIsInstance(self.module.encoder, MixTransformerEncoder)

    def test_decoder_type(self):
        """Verify the decoder architecture."""

        self.assertIsInstance(self.module.decoder, SegFormerDecoder)

    def test_default_configuration(self):
        """Verify the default binary segmentation configuration."""

        self.assertEqual(self.module.encoder.stage1.patch_embedding.projection.in_channels, 3)
        self.assertEqual(self.module.decoder.classifier.in_channels, 256)
        self.assertEqual(self.module.decoder.classifier.out_channels, 1)

    def test_output_shapes(self):
        """Verify restoration of the original input resolution."""

        cases = [
            ((1, 3, 256, 256), (1, 1, 256, 256)),
            ((2, 3, 64, 64), (2, 1, 64, 64)),
            ((1, 3, 128, 192), (1, 1, 128, 192)),
            ((1, 3, 129, 193), (1, 1, 129, 193)),
        ]

        for input_shape, expected_shape in cases:
            with self.subTest(input_shape=input_shape):
                x = torch.randn(*input_shape)

                with torch.no_grad():
                    output = self.module(x)

                self.assertEqual(tuple(output.shape), expected_shape)

    def test_custom_input_channels(self):
        """Verify support for grayscale images."""

        module = SegFormer(in_channels=1)
        module.eval()

        x = torch.randn(1, 1, 64, 64)

        with torch.no_grad():
            output = module(x)

        self.assertEqual(tuple(output.shape), (1, 1, 64, 64))

    def test_custom_output_channels(self):
        """Verify support for multiple segmentation classes."""

        module = SegFormer(out_channels=4)
        module.eval()

        x = torch.randn(1, 3, 64, 64)

        with torch.no_grad():
            output = module(x)

        self.assertEqual(tuple(output.shape), (1, 4, 64, 64))

    def test_custom_decoder_embedding(self):
        """Verify configurable decoder embedding dimensions."""

        module = SegFormer(embed_dim=64)
        module.eval()

        self.assertEqual(module.decoder.classifier.in_channels, 64)

        with torch.no_grad():
            output = module(torch.randn(1, 3, 64, 64))

        self.assertEqual(tuple(output.shape), (1, 1, 64, 64))

    def test_dropout_configuration(self):
        """Verify encoder and decoder dropout configuration."""

        module = SegFormer(encoder_dropout=0.2, decoder_dropout=0.3)

        stages = (
            module.encoder.stage1,
            module.encoder.stage2,
            module.encoder.stage3,
            module.encoder.stage4,
        )

        for stage in stages:
            for block in stage.blocks:
                self.assertEqual(block.mlp.dropout.p, 0.2)

        self.assertEqual(module.decoder.dropout.p, 0.3)

    def test_parameter_count(self):
        """Verify the complete SegFormer-B0 parameter count."""

        num_parameters = sum(p.numel() for p in self.module.parameters())

        self.assertEqual(num_parameters, 3714401)

    def test_finite_output(self):
        """Verify numerical stability."""

        x = torch.randn(2, 3, 64, 64)

        with torch.no_grad():
            output = self.module(x)

        self.assertTrue(torch.isfinite(output).all().item())

    def test_raw_logits(self):
        """Verify that the complete model returns unconstrained logits."""

        x = torch.randn(1, 3, 64, 64)

        with torch.no_grad():
            self.module.decoder.classifier.weight.zero_()

            for bias in (-2.0, 2.0):
                with self.subTest(bias=bias):
                    self.module.decoder.classifier.bias.fill_(bias)
                    output = self.module(x)

                    self.assertTrue(torch.allclose(output, torch.full_like(output, bias)))

    def test_deterministic_evaluation(self):
        """Verify deterministic predictions in evaluation mode."""

        x = torch.randn(1, 3, 64, 64)

        with torch.no_grad():
            output_a = self.module(x)
            output_b = self.module(x)

        self.assertTrue(torch.allclose(output_a, output_b, atol=1e-6))

    def test_backward(self):
        """Verify end-to-end gradient propagation."""

        self.module.train()

        x = torch.randn(2, 3, 64, 64, requires_grad=True)
        target = torch.randint(0, 2, (2, 1, 64, 64)).float()

        output = self.module(x)
        loss = nn.functional.binary_cross_entropy_with_logits(output, target)

        self.assertTrue(torch.isfinite(loss).item())

        loss.backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())

        for name, parameter in self.module.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_optimizer_step(self):
        """Verify that training updates encoder and decoder parameters."""

        self.module.train()

        optimizer = torch.optim.AdamW(self.module.parameters(), lr=1e-3)

        encoder_weight = self.module.encoder.stage1.patch_embedding.projection.weight
        decoder_weight = self.module.decoder.classifier.weight

        encoder_before = encoder_weight.detach().clone()
        decoder_before = decoder_weight.detach().clone()

        x = torch.randn(2, 3, 64, 64)
        target = torch.randint(0, 2, (2, 1, 64, 64)).float()

        optimizer.zero_grad()

        output = self.module(x)
        loss = nn.functional.binary_cross_entropy_with_logits(output, target)

        loss.backward()
        optimizer.step()

        self.assertFalse(torch.equal(encoder_before, encoder_weight.detach()))
        self.assertFalse(torch.equal(decoder_before, decoder_weight.detach()))

    def test_bce_dice_loss_compatibility(self):
        """Verify compatibility with the project segmentation loss."""

        from src.training.losses import BCEDiceLoss

        self.module.train()

        criterion = BCEDiceLoss(alpha=0.5)

        x = torch.randn(2, 3, 64, 64)
        target = torch.randint(0, 2, (2, 1, 64, 64)).float()

        logits = self.module(x)
        loss = criterion(logits, target)

        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())

        loss.backward()

        for name, parameter in self.module.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

if __name__ == "__main__":
    unittest.main()