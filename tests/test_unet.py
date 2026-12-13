"""Unit tests for the U-Net architecture."""

import unittest
import tempfile
from pathlib import Path

import torch
from torch import nn

from src.models.unet import DoubleConv, Down, Up, UNet


class TestDoubleConv(unittest.TestCase):
    """Test the DoubleConv building block."""

    def setUp(self) -> None:
        """Initialize a reproducible convolution block."""
        torch.manual_seed(42)
        self.model = DoubleConv(3, 32)

    def test_module_structure(self) -> None:
        """Check the sequence of convolutional layers."""
        expected_types = (
            nn.Conv2d,
            nn.BatchNorm2d,
            nn.ReLU,
            nn.Conv2d,
            nn.BatchNorm2d,
            nn.ReLU,
        )

        actual_types = tuple(type(layer) for layer in self.model.double_conv)

        self.assertEqual(actual_types, expected_types)

    def test_convolution_configuration(self) -> None:
        """Check kernel size, stride, padding and bias."""
        for layer in self.model.double_conv:
            if isinstance(layer, nn.Conv2d):
                self.assertEqual(layer.kernel_size, (3, 3))
                self.assertEqual(layer.stride, (1, 1))
                self.assertEqual(layer.padding, (1, 1))
                self.assertIsNone(layer.bias)

    def test_channel_configuration(self) -> None:
        """Check input and output channel counts."""
        first_conv = self.model.double_conv[0]
        second_conv = self.model.double_conv[3]

        self.assertEqual(first_conv.in_channels, 3)
        self.assertEqual(first_conv.out_channels, 32)
        self.assertEqual(second_conv.in_channels, 32)
        self.assertEqual(second_conv.out_channels, 32)

    def test_output_shape(self) -> None:
        """Check the output tensor shape."""
        x = torch.randn(2, 3, 32, 32)

        with torch.inference_mode():
            output = self.model(x)

        self.assertEqual(output.shape, (2, 32, 32, 32))

    def test_rectangular_input(self) -> None:
        """Check spatial preservation for rectangular inputs."""
        x = torch.randn(2, 3, 31, 47)

        with torch.inference_mode():
            output = self.model(x)

        self.assertEqual(output.shape, (2, 32, 31, 47))

    def test_multiple_configurations(self) -> None:
        """Check different channel and spatial configurations."""
        configurations = [
            (1, 1, 16, 16),
            (3, 8, 17, 19),
            (8, 16, 32, 48),
            (16, 4, 24, 32),
        ]

        for in_channels, out_channels, height, width in configurations:
            with self.subTest(in_channels=in_channels, out_channels=out_channels, height=height, width=width):
                model = DoubleConv(in_channels, out_channels)
                x = torch.randn(2, in_channels, height, width)

                with torch.inference_mode():
                    output = model(x)

                self.assertEqual(output.shape, (2, out_channels, height, width))

    def test_trainable_parameter_count(self) -> None:
        """Check the theoretical number of trainable parameters."""
        actual = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        expected = 9 * 3 * 32 + 9 * 32**2 + 4 * 32

        self.assertEqual(actual, expected)
        self.assertEqual(actual, 10208)

    def test_finite_output(self) -> None:
        """Check that output activations are finite."""
        x = torch.randn(2, 3, 32, 32)

        with torch.inference_mode():
            output = self.model(x)

        self.assertTrue(torch.isfinite(output).all().item())

    def test_non_negative_output(self) -> None:
        """Check that the final ReLU produces non-negative values."""
        x = torch.randn(2, 3, 32, 32)

        with torch.inference_mode():
            output = self.model(x)

        self.assertTrue((output >= 0).all().item())

    def test_backward_pass(self) -> None:
        """Check gradient propagation through the block."""
        x = torch.randn(2, 3, 16, 16, requires_grad=True)
        output = self.model(x)
        loss = output.square().mean()

        loss.backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())
        self.assertGreater(x.grad.abs().sum().item(), 0.0)

        for name, parameter in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

class TestDown(unittest.TestCase):
    """Test the encoder downsampling block."""

    def setUp(self) -> None:
        """Initialize a reproducible downsampling block."""
        torch.manual_seed(42)
        self.model = Down(32, 64)

    def test_module_structure(self) -> None:
        """Check the pooling and convolution sequence."""
        self.assertEqual(len(self.model.down), 2)
        self.assertIsInstance(self.model.down[0], nn.MaxPool2d)
        self.assertIsInstance(self.model.down[1], DoubleConv)

    def test_pooling_configuration(self) -> None:
        """Check the max pooling configuration."""
        pool = self.model.down[0]

        self.assertEqual(pool.kernel_size, 2)
        self.assertEqual(pool.stride, 2)
        self.assertEqual(pool.padding, 0)
        self.assertFalse(pool.ceil_mode)

    def test_output_shape(self) -> None:
        """Check spatial reduction and channel expansion."""
        x = torch.randn(2, 32, 32, 32)

        with torch.inference_mode():
            output = self.model(x)

        self.assertEqual(output.shape, (2, 64, 16, 16))

    def test_odd_spatial_dimensions(self) -> None:
        """Check floor rounding for odd spatial dimensions."""
        x = torch.randn(2, 32, 31, 47)

        with torch.inference_mode():
            output = self.model(x)

        self.assertEqual(output.shape, (2, 64, 15, 23))

    def test_multiple_configurations(self) -> None:
        """Check different channel and spatial configurations."""
        configurations = [
            (8, 16, 32, 48),
            (16, 32, 31, 47),
            (32, 16, 24, 32),
            (4, 4, 16, 16),
        ]

        for in_channels, out_channels, height, width in configurations:
            with self.subTest(in_channels=in_channels, out_channels=out_channels, height=height, width=width):
                model = Down(in_channels, out_channels)
                x = torch.randn(2, in_channels, height, width)

                with torch.inference_mode():
                    output = model(x)

                self.assertEqual(output.shape, (2, out_channels, height // 2, width // 2))

    def test_trainable_parameter_count(self) -> None:
        """Check the theoretical number of trainable parameters."""
        actual = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        self.assertEqual(actual, 55552)

    def test_pooling_has_no_parameters(self) -> None:
        """Check that max pooling has no trainable parameters."""
        actual = sum(p.numel() for p in self.model.down[0].parameters())

        self.assertEqual(actual, 0)

    def test_finite_output(self) -> None:
        """Check that output activations are finite."""
        x = torch.randn(2, 32, 32, 32)

        with torch.inference_mode():
            output = self.model(x)

        self.assertTrue(torch.isfinite(output).all().item())

    def test_non_negative_output(self) -> None:
        """Check that the final ReLU produces non-negative values."""
        x = torch.randn(2, 32, 32, 32)

        with torch.inference_mode():
            output = self.model(x)

        self.assertTrue((output >= 0).all().item())

    def test_backward_pass(self) -> None:
        """Check gradient propagation through the encoder block."""
        x = torch.randn(2, 32, 16, 16, requires_grad=True)
        output = self.model(x)
        loss = output.square().mean()

        loss.backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())
        self.assertGreater(x.grad.abs().sum().item(), 0.0)

        for name, parameter in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

class TestUp(unittest.TestCase):
    """Test the decoder upsampling and feature fusion block."""

    def setUp(self) -> None:
        """Initialize a reproducible upsampling block."""
        torch.manual_seed(42)
        self.model = Up(64, 32)

    def test_module_structure(self) -> None:
        """Check the upsampling and convolution modules."""
        self.assertIsInstance(self.model.up, nn.ConvTranspose2d)
        self.assertIsInstance(self.model.conv, DoubleConv)

    def test_transposed_convolution_configuration(self) -> None:
        """Check the transposed convolution configuration."""
        layer = self.model.up

        self.assertEqual(layer.in_channels, 64)
        self.assertEqual(layer.out_channels, 32)
        self.assertEqual(layer.kernel_size, (2, 2))
        self.assertEqual(layer.stride, (2, 2))
        self.assertEqual(layer.padding, (0, 0))
        self.assertIsNotNone(layer.bias)

    def test_fusion_channel_configuration(self) -> None:
        """Check channel counts after feature concatenation."""
        first_conv = self.model.conv.double_conv[0]

        self.assertEqual(first_conv.in_channels, 64)
        self.assertEqual(first_conv.out_channels, 32)

    def test_output_shape(self) -> None:
        """Check spatial expansion and channel reduction."""
        x = torch.randn(2, 64, 16, 16)
        skip = torch.randn(2, 32, 32, 32)

        with torch.inference_mode():
            output = self.model(x, skip)

        self.assertEqual(output.shape, (2, 32, 32, 32))

    def test_rectangular_input(self) -> None:
        """Check upsampling for rectangular feature maps."""
        x = torch.randn(2, 64, 8, 12)
        skip = torch.randn(2, 32, 16, 24)

        with torch.inference_mode():
            output = self.model(x, skip)

        self.assertEqual(output.shape, (2, 32, 16, 24))

    def test_multiple_configurations(self) -> None:
        """Check different channel and spatial configurations."""
        configurations = [
            (16, 8, 8, 8),
            (32, 16, 8, 12),
            (64, 32, 16, 16),
            (32, 8, 7, 9),
        ]

        for in_channels, out_channels, height, width in configurations:
            with self.subTest(in_channels=in_channels, out_channels=out_channels, height=height, width=width):
                model = Up(in_channels, out_channels)
                x = torch.randn(2, in_channels, height, width)
                skip = torch.randn(2, out_channels, 2 * height, 2 * width)

                with torch.inference_mode():
                    output = model(x, skip)

                self.assertEqual(output.shape, (2, out_channels, 2 * height, 2 * width))

    def test_trainable_parameter_count(self) -> None:
        """Check the theoretical number of trainable parameters."""
        actual = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        expected = 4 * 64 * 32 + 32 + 9 * 64 * 32 + 9 * 32**2 + 4 * 32

        self.assertEqual(actual, expected)
        self.assertEqual(actual, 36000)

    def test_finite_output(self) -> None:
        """Check that output activations are finite."""
        x = torch.randn(2, 64, 8, 8)
        skip = torch.randn(2, 32, 16, 16)

        with torch.inference_mode():
            output = self.model(x, skip)

        self.assertTrue(torch.isfinite(output).all().item())

    def test_non_negative_output(self) -> None:
        """Check that the final ReLU produces non-negative values."""
        x = torch.randn(2, 64, 8, 8)
        skip = torch.randn(2, 32, 16, 16)

        with torch.inference_mode():
            output = self.model(x, skip)

        self.assertTrue((output >= 0).all().item())

    def test_incompatible_batch_size(self) -> None:
        """Check rejection of incompatible batch sizes."""
        x = torch.randn(2, 64, 8, 8)
        skip = torch.randn(3, 32, 16, 16)

        with self.assertRaisesRegex(ValueError, "Incompatible feature shapes"):
            self.model(x, skip)

    def test_incompatible_channels(self) -> None:
        """Check rejection of incompatible skip channels."""
        x = torch.randn(2, 64, 8, 8)
        skip = torch.randn(2, 16, 16, 16)

        with self.assertRaisesRegex(ValueError, "Incompatible feature shapes"):
            self.model(x, skip)

    def test_incompatible_height(self) -> None:
        """Check rejection of incompatible feature heights."""
        x = torch.randn(2, 64, 8, 8)
        skip = torch.randn(2, 32, 17, 16)

        with self.assertRaisesRegex(ValueError, "Incompatible feature shapes"):
            self.model(x, skip)

    def test_incompatible_width(self) -> None:
        """Check rejection of incompatible feature widths."""
        x = torch.randn(2, 64, 8, 8)
        skip = torch.randn(2, 32, 16, 17)

        with self.assertRaisesRegex(ValueError, "Incompatible feature shapes"):
            self.model(x, skip)

    def test_skip_connection_influences_output(self) -> None:
        """Check that skip features contribute to the output."""
        self.model.eval()

        x = torch.randn(2, 64, 8, 8)
        skip = torch.randn(2, 32, 16, 16)

        with torch.inference_mode():
            output_with_skip = self.model(x, skip)
            output_without_skip = self.model(x, torch.zeros_like(skip))

        self.assertFalse(torch.allclose(output_with_skip, output_without_skip))

    def test_backward_pass(self) -> None:
        """Check gradient propagation through both feature branches."""
        x = torch.randn(2, 64, 8, 8, requires_grad=True)
        skip = torch.randn(2, 32, 16, 16, requires_grad=True)

        output = self.model(x, skip)
        loss = output.square().mean()

        loss.backward()

        for name, tensor in (("decoder", x), ("skip", skip)):
            with self.subTest(branch=name):
                self.assertIsNotNone(tensor.grad)
                self.assertTrue(torch.isfinite(tensor.grad).all().item())
                self.assertGreater(tensor.grad.abs().sum().item(), 0.0)

        for name, parameter in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

class TestUNet(unittest.TestCase):
    """Test the complete U-Net segmentation architecture."""

    def setUp(self) -> None:
        """Initialize a lightweight reproducible U-Net."""
        torch.manual_seed(42)
        self.model = UNet(base_channels=8)
        self.model.eval()

    def test_default_configuration(self) -> None:
        """Check the default model hyperparameters."""
        model = UNet()

        self.assertEqual(model.in_channels, 3)
        self.assertEqual(model.out_channels, 1)
        self.assertEqual(model.base_channels, 32)

    def test_module_structure(self) -> None:
        """Check the encoder, decoder and segmentation head."""
        self.assertIsInstance(self.model.inc, DoubleConv)

        for index in range(1, 5):
            with self.subTest(level=index):
                self.assertIsInstance(getattr(self.model, f"down{index}"), Down)
                self.assertIsInstance(getattr(self.model, f"up{index}"), Up)

        self.assertIsInstance(self.model.outc, nn.Conv2d)

    def test_encoder_channel_progression(self) -> None:
        """Check channel expansion throughout the encoder."""
        expected_channels = [8, 16, 32, 64, 128]
        blocks = [
            self.model.inc,
            self.model.down1.down[1],
            self.model.down2.down[1],
            self.model.down3.down[1],
            self.model.down4.down[1],
        ]

        for block, expected in zip(blocks, expected_channels):
            with self.subTest(channels=expected):
                self.assertEqual(block.double_conv[3].out_channels, expected)

    def test_decoder_channel_progression(self) -> None:
        """Check channel reduction throughout the decoder."""
        expected_channels = [64, 32, 16, 8]

        for index, expected in enumerate(expected_channels, start=1):
            with self.subTest(level=index):
                block = getattr(self.model, f"up{index}")

                self.assertEqual(block.up.out_channels, expected)
                self.assertEqual(block.conv.double_conv[3].out_channels, expected)

    def test_output_head_configuration(self) -> None:
        """Check the final pixel-wise convolution."""
        head = self.model.outc

        self.assertEqual(head.in_channels, 8)
        self.assertEqual(head.out_channels, 1)
        self.assertEqual(head.kernel_size, (1, 1))
        self.assertEqual(head.stride, (1, 1))
        self.assertEqual(head.padding, (0, 0))

    def test_output_shape(self) -> None:
        """Check spatial preservation for binary segmentation."""
        x = torch.randn(2, 3, 64, 64)

        with torch.inference_mode():
            output = self.model(x)

        self.assertEqual(output.shape, (2, 1, 64, 64))

    def test_rectangular_input(self) -> None:
        """Check segmentation of rectangular images."""
        x = torch.randn(2, 3, 32, 48)

        with torch.inference_mode():
            output = self.model(x)

        self.assertEqual(output.shape, (2, 1, 32, 48))

    def test_multiple_spatial_resolutions(self) -> None:
        """Check different valid spatial resolutions."""
        resolutions = [
            (16, 16),
            (32, 32),
            (48, 64),
            (64, 96),
            (128, 128),
        ]

        for height, width in resolutions:
            with self.subTest(height=height, width=width):
                x = torch.randn(1, 3, height, width)

                with torch.inference_mode():
                    output = self.model(x)

                self.assertEqual(output.shape, (1, 1, height, width))

    def test_multiple_batch_sizes(self) -> None:
        """Check different valid batch sizes."""
        for batch_size in (1, 2, 4):
            with self.subTest(batch_size=batch_size):
                x = torch.randn(batch_size, 3, 32, 32)

                with torch.inference_mode():
                    output = self.model(x)

                self.assertEqual(output.shape, (batch_size, 1, 32, 32))

    def test_configurable_input_channels(self) -> None:
        """Check support for different input modalities."""
        for channels in (1, 3, 4):
            with self.subTest(in_channels=channels):
                model = UNet(in_channels=channels, base_channels=8)
                model.eval()

                x = torch.randn(2, channels, 32, 32)

                with torch.inference_mode():
                    output = model(x)

                self.assertEqual(output.shape, (2, 1, 32, 32))

    def test_configurable_output_channels(self) -> None:
        """Check support for different output channel counts."""
        for channels in (1, 2, 4):
            with self.subTest(out_channels=channels):
                model = UNet(out_channels=channels, base_channels=8)
                model.eval()

                x = torch.randn(2, 3, 32, 32)

                with torch.inference_mode():
                    output = model(x)

                self.assertEqual(output.shape, (2, channels, 32, 32))

    def test_configurable_base_channels(self) -> None:
        """Check support for different model widths."""
        for channels in (4, 8, 16, 32):
            with self.subTest(base_channels=channels):
                model = UNet(base_channels=channels)
                model.eval()

                x = torch.randn(1, 3, 32, 32)

                with torch.inference_mode():
                    output = model(x)

                self.assertEqual(output.shape, (1, 1, 32, 32))

    def test_default_parameter_count(self) -> None:
        """Check the reference model parameter count."""
        model = UNet()
        actual = sum(p.numel() for p in model.parameters() if p.requires_grad)

        self.assertEqual(actual, 7763041)

    def test_parameter_count_formula(self) -> None:
        """Check the theoretical parameter count for different widths."""
        for channels in (4, 8, 16, 32):
            with self.subTest(base_channels=channels):
                model = UNet(base_channels=channels)

                encoder = 9 * 3 * channels + 9 * channels**2 + 4 * channels

                for level in range(1, 5):
                    cin = channels * 2**(level - 1)
                    cout = channels * 2**level

                    encoder += 9 * cin * cout + 9 * cout**2 + 4 * cout

                decoder = sum(35 * (channels * 2**level)**2 + 5 * channels * 2**level for level in range(4))
                head = channels + 1
                expected = encoder + decoder + head

                actual = sum(p.numel() for p in model.parameters() if p.requires_grad)

                self.assertEqual(actual, expected)

    def test_finite_output(self) -> None:
        """Check numerical stability of the forward pass."""
        x = torch.randn(2, 3, 64, 64)

        with torch.inference_mode():
            output = self.model(x)

        self.assertTrue(torch.isfinite(output).all().item())

    def test_raw_logits(self) -> None:
        """Check that the output head applies no activation."""
        x = torch.randn(1, 3, 32, 32)

        with torch.no_grad():
            self.model.outc.weight.zero_()

            for bias in (-2.0, 2.0):
                with self.subTest(bias=bias):
                    self.model.outc.bias.fill_(bias)
                    output = self.model(x)
                    expected = torch.full_like(output, bias)

                    torch.testing.assert_close(output, expected)

    def test_invalid_hyperparameters(self) -> None:
        """Check rejection of invalid constructor arguments."""
        for name in ("in_channels", "out_channels", "base_channels"):
            for value in (0, -1, 1.5, True, None, "8"):
                with self.subTest(argument=name, value=value):
                    with self.assertRaisesRegex(ValueError, f"{name} must be a positive integer"):
                        UNet(**{name: value})

    def test_invalid_input_rank(self) -> None:
        """Check rejection of tensors outside the NCHW format."""
        shapes = [
            (3, 32, 32),
            (32, 32),
            (1, 3, 32, 32, 1),
        ]

        for shape in shapes:
            with self.subTest(shape=shape):
                x = torch.randn(*shape)

                with self.assertRaisesRegex(ValueError, "four-dimensional"):
                    self.model(x)

    def test_invalid_input_channels(self) -> None:
        """Check rejection of unexpected input channel counts."""
        x = torch.randn(2, 1, 32, 32)

        with self.assertRaisesRegex(ValueError, "Expected 3 input channels"):
            self.model(x)

    def test_invalid_spatial_dimensions(self) -> None:
        """Check rejection of incompatible spatial resolutions."""
        resolutions = [
            (31, 32),
            (32, 31),
            (8, 32),
            (32, 8),
            (0, 32),
            (32, 0),
        ]

        for height, width in resolutions:
            with self.subTest(height=height, width=width):
                x = torch.randn(1, 3, height, width)

                with self.assertRaisesRegex(ValueError, "positive multiples of 16"):
                    self.model(x)

    def test_empty_batch(self) -> None:
        """Check rejection of an empty input batch."""
        x = torch.empty(0, 3, 32, 32)

        with self.assertRaisesRegex(ValueError, "batch must not be empty"):
            self.model(x)

    def test_invalid_training_bottleneck(self) -> None:
        """Check the batch normalization training constraint."""
        self.model.train()
        x = torch.randn(1, 3, 16, 16)

        with self.assertRaisesRegex(ValueError, "Batch normalization requires"):
            self.model(x)

    def test_minimum_resolution_in_eval_mode(self) -> None:
        """Check inference at the minimum supported resolution."""
        x = torch.randn(1, 3, 16, 16)

        with torch.inference_mode():
            output = self.model(x)

        self.assertEqual(output.shape, (1, 1, 16, 16))

    def test_minimum_resolution_in_train_mode(self) -> None:
        """Check training mode with sufficient bottleneck values."""
        self.model.train()
        x = torch.randn(2, 3, 16, 16)

        with torch.no_grad():
            output = self.model(x)

        self.assertEqual(output.shape, (2, 1, 16, 16))
        self.assertTrue(torch.isfinite(output).all().item())

class TestUNetTraining(unittest.TestCase):
    """Test U-Net training, serialization and reference resolution."""

    def setUp(self) -> None:
        """Initialize a reproducible lightweight model."""
        torch.manual_seed(42)
        self.model = UNet(base_channels=8)

    def test_backward_pass(self) -> None:
        """Check gradient propagation through the complete network."""
        self.model.train()

        x = torch.randn(2, 3, 32, 32, requires_grad=True)
        target = torch.randint(0, 2, (2, 1, 32, 32)).float()
        criterion = nn.BCEWithLogitsLoss()

        logits = self.model(x)
        loss = criterion(logits, target)

        loss.backward()

        self.assertTrue(torch.isfinite(loss).item())
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())
        self.assertGreater(x.grad.abs().sum().item(), 0.0)

        for name, parameter in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_gradient_flow_across_network(self) -> None:
        """Check non-zero gradients in major architectural components."""
        self.model.train()

        x = torch.randn(2, 3, 32, 32)
        target = torch.randint(0, 2, (2, 1, 32, 32)).float()
        criterion = nn.BCEWithLogitsLoss()

        loss = criterion(self.model(x), target)
        loss.backward()

        blocks = {
            "initial": self.model.inc,
            "encoder": self.model.down1,
            "bottleneck": self.model.down4,
            "decoder": self.model.up1,
            "final_decoder": self.model.up4,
            "head": self.model.outc,
        }

        for name, block in blocks.items():
            with self.subTest(block=name):
                gradient_sum = sum(p.grad.abs().sum().item() for p in block.parameters() if p.grad is not None)

                self.assertGreater(gradient_sum, 0.0)

    def test_optimizer_updates_parameters(self) -> None:
        """Check that an optimization step updates model weights."""
        self.model.train()

        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        criterion = nn.BCEWithLogitsLoss()

        x = torch.randn(2, 3, 32, 32)
        target = torch.randint(0, 2, (2, 1, 32, 32)).float()

        initial_parameters = {name: p.detach().clone() for name, p in self.model.named_parameters()}

        optimizer.zero_grad(set_to_none=True)

        logits = self.model(x)
        loss = criterion(logits, target)

        loss.backward()
        optimizer.step()

        updated_parameters = sum(not torch.equal(p.detach(), initial_parameters[name]) for name, p in self.model.named_parameters())

        self.assertGreater(updated_parameters, 0)

        for name, parameter in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertTrue(torch.isfinite(parameter).all().item())

    def test_repeated_training_steps(self) -> None:
        """Check numerical stability over several optimization steps."""
        self.model.train()

        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        criterion = nn.BCEWithLogitsLoss()

        x = torch.randn(2, 3, 32, 32)
        target = torch.randint(0, 2, (2, 1, 32, 32)).float()

        for step in range(3):
            with self.subTest(step=step):
                optimizer.zero_grad(set_to_none=True)

                logits = self.model(x)
                loss = criterion(logits, target)

                self.assertTrue(torch.isfinite(logits).all().item())
                self.assertTrue(torch.isfinite(loss).item())

                loss.backward()
                optimizer.step()

    def test_state_dict_round_trip(self) -> None:
        """Check that model state can be saved and restored."""
        self.model.train()

        with torch.no_grad():
            self.model(torch.randn(2, 3, 32, 32))

        self.model.eval()

        x = torch.randn(2, 3, 32, 32)

        with torch.inference_mode():
            expected = self.model(x)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "unet_state.pt"

            torch.save(self.model.state_dict(), checkpoint_path)

            self.assertTrue(checkpoint_path.is_file())

            restored_model = UNet(base_channels=8)
            state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

            restored_model.load_state_dict(state_dict)
            restored_model.eval()

            with torch.inference_mode():
                actual = restored_model(x)

            torch.testing.assert_close(actual, expected)

    def test_eval_mode_reproducibility(self) -> None:
        """Check repeated inference on identical inputs."""
        self.model.eval()

        x = torch.randn(2, 3, 32, 32)

        with torch.inference_mode():
            first_output = self.model(x)
            second_output = self.model(x)

        torch.testing.assert_close(first_output, second_output)

    def test_reference_resolution(self) -> None:
        """Check inference at the target resolution of 256 by 256."""
        model = UNet()
        model.eval()

        x = torch.randn(1, 3, 256, 256)

        with torch.inference_mode():
            output = model(x)

        self.assertEqual(output.shape, (1, 1, 256, 256))
        self.assertTrue(torch.isfinite(output).all().item())

if __name__ == "__main__":
    unittest.main()