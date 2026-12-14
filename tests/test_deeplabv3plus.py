
import unittest

import torch

from torch import nn

from src.models.deeplabv3plus import (
    ConvBNReLU,
    ASPPPooling,
    ASPP,
    ResNetBackbone,
    DeepLabV3PlusDecoder,
    DeepLabV3Plus,
)

from src.training.losses import BCEDiceLoss


class TestConvBNReLU(unittest.TestCase):
    """Test convolution, normalization, and activation blocks."""

    def setUp(self) -> None:
        torch.manual_seed(42)

        self.block = ConvBNReLU(64, 128)
        self.inputs = torch.randn(2, 64, 16, 16)

    # ---------------------------------------------------------
    # Architecture
    # ---------------------------------------------------------

    def test_is_sequential(self) -> None:
        self.assertIsInstance(self.block, nn.Sequential)

    def test_number_of_layers(self) -> None:
        self.assertEqual(len(self.block), 3)

    def test_convolution_layer(self) -> None:
        self.assertIsInstance(self.block[0], nn.Conv2d)

    def test_batch_normalization_layer(self) -> None:
        self.assertIsInstance(self.block[1], nn.BatchNorm2d)

    def test_activation_layer(self) -> None:
        self.assertIsInstance(self.block[2], nn.ReLU)

    def test_input_channels(self) -> None:
        self.assertEqual(self.block[0].in_channels, 64)

    def test_output_channels(self) -> None:
        self.assertEqual(self.block[0].out_channels, 128)

    def test_convolution_has_no_bias(self) -> None:
        self.assertIsNone(self.block[0].bias)

    def test_batch_normalization_channels(self) -> None:
        self.assertEqual(self.block[1].num_features, 128)

    def test_relu_is_inplace(self) -> None:
        self.assertTrue(self.block[2].inplace)

    # ---------------------------------------------------------
    # Output properties
    # ---------------------------------------------------------

    def test_output_shape(self) -> None:
        outputs = self.block(self.inputs)

        self.assertEqual(outputs.shape, (2, 128, 16, 16))

    def test_output_dtype(self) -> None:
        outputs = self.block(self.inputs)

        self.assertEqual(outputs.dtype, torch.float32)

    def test_output_values_are_finite(self) -> None:
        outputs = self.block(self.inputs)

        self.assertTrue(torch.isfinite(outputs).all().item())

    def test_output_values_are_non_negative(self) -> None:
        outputs = self.block(self.inputs)

        self.assertTrue((outputs >= 0).all().item())

    def test_rectangular_input(self) -> None:
        inputs = torch.randn(2, 64, 16, 24)
        outputs = self.block(inputs)

        self.assertEqual(outputs.shape, (2, 128, 16, 24))

    def test_odd_spatial_dimensions(self) -> None:
        inputs = torch.randn(2, 64, 15, 17)
        outputs = self.block(inputs)

        self.assertEqual(outputs.shape, (2, 128, 15, 17))

    # ---------------------------------------------------------
    # Kernel size, stride, and dilation
    # ---------------------------------------------------------

    def test_default_kernel_size(self) -> None:
        self.assertEqual(self.block[0].kernel_size, (3, 3))

    def test_default_stride(self) -> None:
        self.assertEqual(self.block[0].stride, (1, 1))

    def test_default_dilation(self) -> None:
        self.assertEqual(self.block[0].dilation, (1, 1))

    def test_default_padding(self) -> None:
        self.assertEqual(self.block[0].padding, (1, 1))

    def test_pointwise_convolution(self) -> None:
        block = ConvBNReLU(64, 128, kernel_size=1)
        outputs = block(self.inputs)

        self.assertEqual(block[0].kernel_size, (1, 1))
        self.assertEqual(block[0].padding, (0, 0))
        self.assertEqual(outputs.shape, (2, 128, 16, 16))

    def test_stride_two(self) -> None:
        block = ConvBNReLU(64, 128, stride=2)
        outputs = block(self.inputs)

        self.assertEqual(outputs.shape, (2, 128, 8, 8))

    def test_atrous_dilation_rates(self) -> None:
        for rate in (1, 6, 12, 18, 24, 36):
            with self.subTest(dilation=rate):
                block = ConvBNReLU(64, 128, dilation=rate)

                self.assertEqual(block[0].dilation, (rate, rate))

    def test_padding_matches_dilation(self) -> None:
        for rate in (1, 6, 12, 18, 24, 36):
            with self.subTest(dilation=rate):
                block = ConvBNReLU(64, 128, dilation=rate)

                self.assertEqual(block[0].padding, (rate, rate))

    def test_dilation_preserves_spatial_dimensions(self) -> None:
        for rate in (1, 6, 12, 18, 24, 36):
            with self.subTest(dilation=rate):
                block = ConvBNReLU(64, 128, dilation=rate)
                outputs = block(self.inputs)

                self.assertEqual(outputs.shape, (2, 128, 16, 16))

    def test_kernel_size_five_with_dilation(self) -> None:
        block = ConvBNReLU(64, 128, kernel_size=5, dilation=3)
        outputs = block(self.inputs)

        self.assertEqual(block[0].padding, (6, 6))
        self.assertEqual(outputs.shape, (2, 128, 16, 16))

    # ---------------------------------------------------------
    # Parameter count
    # ---------------------------------------------------------

    def test_parameter_count(self) -> None:
        expected = 64 * 128 * 3 * 3 + 2 * 128
        actual = sum(parameter.numel() for parameter in self.block.parameters())

        self.assertEqual(actual, expected)
        self.assertEqual(actual, 73984)

    def test_dilation_does_not_change_parameter_count(self) -> None:
        expected = sum(parameter.numel() for parameter in self.block.parameters())

        for rate in (6, 12, 18, 24, 36):
            with self.subTest(dilation=rate):
                block = ConvBNReLU(64, 128, dilation=rate)
                actual = sum(parameter.numel() for parameter in block.parameters())

                self.assertEqual(actual, expected)

    def test_pointwise_parameter_count(self) -> None:
        block = ConvBNReLU(64, 128, kernel_size=1)

        expected = 64 * 128 + 2 * 128
        actual = sum(parameter.numel() for parameter in block.parameters())

        self.assertEqual(actual, expected)

    # ---------------------------------------------------------
    # Gradient propagation
    # ---------------------------------------------------------

    def test_all_parameter_gradients_are_available(self) -> None:
        outputs = self.block(self.inputs)
        outputs.mean().backward()

        for name, parameter in self.block.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)

    def test_all_parameter_gradients_are_finite(self) -> None:
        outputs = self.block(self.inputs)
        outputs.mean().backward()

        for name, parameter in self.block.named_parameters():
            with self.subTest(parameter=name):
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_convolution_has_nonzero_gradients(self) -> None:
        outputs = self.block(self.inputs)
        outputs.mean().backward()

        self.assertTrue((self.block[0].weight.grad != 0).any().item())

    def test_input_gradient_propagation(self) -> None:
        inputs = self.inputs.clone().requires_grad_(True)

        outputs = self.block(inputs)
        outputs.mean().backward()

        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all().item())
        self.assertTrue((inputs.grad != 0).any().item())

    # ---------------------------------------------------------
    # Inference
    # ---------------------------------------------------------

    def test_single_image_in_evaluation_mode(self) -> None:
        self.block.eval()

        with torch.inference_mode():
            outputs = self.block(self.inputs[:1])

        self.assertEqual(outputs.shape, (1, 128, 16, 16))

    def test_deterministic_evaluation(self) -> None:
        self.block.eval()

        with torch.inference_mode():
            first = self.block(self.inputs)
            second = self.block(self.inputs)

        torch.testing.assert_close(first, second)



class TestASPPPooling(unittest.TestCase):
    """Test global contextual feature extraction."""

    def setUp(self) -> None:
        torch.manual_seed(42)

        self.block = ASPPPooling(64, 32)
        self.inputs = torch.randn(2, 64, 8, 8)

    # ---------------------------------------------------------
    # Architecture
    # ---------------------------------------------------------

    def test_is_module(self) -> None:
        self.assertIsInstance(self.block, nn.Module)

    def test_pooling_layer_type(self) -> None:
        self.assertIsInstance(self.block.pool, nn.AdaptiveAvgPool2d)

    def test_pooling_output_size(self) -> None:
        self.assertEqual(self.block.pool.output_size, 1)

    def test_projection_type(self) -> None:
        self.assertIsInstance(self.block.projection, ConvBNReLU)

    def test_projection_input_channels(self) -> None:
        self.assertEqual(self.block.projection[0].in_channels, 64)

    def test_projection_output_channels(self) -> None:
        self.assertEqual(self.block.projection[0].out_channels, 32)

    def test_projection_kernel_size(self) -> None:
        self.assertEqual(self.block.projection[0].kernel_size, (1, 1))

    # ---------------------------------------------------------
    # Global average pooling
    # ---------------------------------------------------------

    def test_pooling_output_shape(self) -> None:
        pooled = self.block.pool(self.inputs)

        self.assertEqual(pooled.shape, (2, 64, 1, 1))

    def test_pooling_computes_spatial_mean(self) -> None:
        expected = self.inputs.mean(dim=(2, 3), keepdim=True)
        actual = self.block.pool(self.inputs)

        torch.testing.assert_close(actual, expected)

    def test_pooling_is_spatially_invariant(self) -> None:
        permuted = self.inputs.flip(dims=(2, 3))

        first = self.block.pool(self.inputs)
        second = self.block.pool(permuted)

        torch.testing.assert_close(first, second)

    # ---------------------------------------------------------
    # Output properties
    # ---------------------------------------------------------

    def test_output_shape(self) -> None:
        outputs = self.block(self.inputs)

        self.assertEqual(outputs.shape, (2, 32, 8, 8))

    def test_rectangular_input(self) -> None:
        inputs = torch.randn(2, 64, 8, 12)
        outputs = self.block(inputs)

        self.assertEqual(outputs.shape, (2, 32, 8, 12))

    def test_odd_spatial_dimensions(self) -> None:
        inputs = torch.randn(2, 64, 7, 11)
        outputs = self.block(inputs)

        self.assertEqual(outputs.shape, (2, 32, 7, 11))

    def test_output_dtype(self) -> None:
        outputs = self.block(self.inputs)

        self.assertEqual(outputs.dtype, torch.float32)

    def test_output_values_are_finite(self) -> None:
        outputs = self.block(self.inputs)

        self.assertTrue(torch.isfinite(outputs).all().item())

    def test_output_values_are_non_negative(self) -> None:
        outputs = self.block(self.inputs)

        self.assertTrue((outputs >= 0).all().item())

    def test_output_is_spatially_constant(self) -> None:
        outputs = self.block(self.inputs)

        expected = outputs[:, :, :1, :1].expand_as(outputs)

        torch.testing.assert_close(outputs, expected)

    # ---------------------------------------------------------
    # Parameter count
    # ---------------------------------------------------------

    def test_parameter_count(self) -> None:
        expected = 64 * 32 + 2 * 32
        actual = sum(parameter.numel() for parameter in self.block.parameters())

        self.assertEqual(actual, expected)

    def test_default_architecture_parameter_count(self) -> None:
        block = ASPPPooling(2048, 256)

        actual = sum(parameter.numel() for parameter in block.parameters())

        self.assertEqual(actual, 524800)

    # ---------------------------------------------------------
    # Gradient propagation
    # ---------------------------------------------------------

    def test_all_parameter_gradients_are_available(self) -> None:
        outputs = self.block(self.inputs)
        outputs.mean().backward()

        for parameter in self.block.parameters():
            self.assertIsNotNone(parameter.grad)

    def test_all_parameter_gradients_are_finite(self) -> None:
        outputs = self.block(self.inputs)
        outputs.mean().backward()

        for parameter in self.block.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_projection_has_nonzero_gradients(self) -> None:
        outputs = self.block(self.inputs)
        outputs.mean().backward()

        self.assertTrue((self.block.projection[0].weight.grad != 0).any().item())

    def test_input_gradient_propagation(self) -> None:
        inputs = self.inputs.clone().requires_grad_(True)

        outputs = self.block(inputs)
        outputs.mean().backward()

        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all().item())
        self.assertTrue((inputs.grad != 0).any().item())

    # ---------------------------------------------------------
    # Inference
    # ---------------------------------------------------------

    def test_single_image_in_evaluation_mode(self) -> None:
        self.block.eval()

        with torch.inference_mode():
            outputs = self.block(self.inputs[:1])

        self.assertEqual(outputs.shape, (1, 32, 8, 8))

    def test_deterministic_evaluation(self) -> None:
        self.block.eval()

        with torch.inference_mode():
            first = self.block(self.inputs)
            second = self.block(self.inputs)

        torch.testing.assert_close(first, second)



class TestASPP(unittest.TestCase):
    """Test multi-scale atrous spatial pyramid pooling."""

    def setUp(self) -> None:
        torch.manual_seed(42)

        self.block = ASPP(64, 32)
        self.inputs = torch.randn(2, 64, 8, 8)

    # ---------------------------------------------------------
    # Architecture
    # ---------------------------------------------------------

    def test_is_module(self) -> None:
        self.assertIsInstance(self.block, nn.Module)

    def test_branches_are_module_list(self) -> None:
        self.assertIsInstance(self.block.branches, nn.ModuleList)

    def test_default_number_of_branches(self) -> None:
        self.assertEqual(len(self.block.branches), 5)

    def test_first_branch_is_pointwise_convolution(self) -> None:
        self.assertIsInstance(self.block.branches[0], ConvBNReLU)
        self.assertEqual(self.block.branches[0][0].kernel_size, (1, 1))

    def test_atrous_branches_use_three_by_three_kernels(self) -> None:
        for branch in self.block.branches[1:4]:
            self.assertEqual(branch[0].kernel_size, (3, 3))

    def test_default_atrous_rates(self) -> None:
        actual = tuple(branch[0].dilation[0] for branch in self.block.branches[1:4])

        self.assertEqual(actual, (6, 12, 18))

    def test_custom_atrous_rates(self) -> None:
        block = ASPP(64, 32, atrous_rates=(2, 4, 8))

        actual = tuple(branch[0].dilation[0] for branch in block.branches[1:4])

        self.assertEqual(actual, (2, 4, 8))

    def test_output_stride_eight_atrous_rates(self) -> None:
        block = ASPP(64, 32, atrous_rates=(12, 24, 36))

        actual = tuple(branch[0].dilation[0] for branch in block.branches[1:4])

        self.assertEqual(actual, (12, 24, 36))

    def test_custom_number_of_atrous_branches(self) -> None:
        block = ASPP(64, 32, atrous_rates=(2, 4))

        self.assertEqual(len(block.branches), 4)

    def test_last_branch_is_global_pooling(self) -> None:
        self.assertIsInstance(self.block.branches[-1], ASPPPooling)

    def test_projection_type(self) -> None:
        self.assertIsInstance(self.block.projection, nn.Sequential)
        self.assertIsInstance(self.block.projection[0], ConvBNReLU)

    def test_projection_input_channels(self) -> None:
        self.assertEqual(self.block.projection[0][0].in_channels, 160)

    def test_projection_output_channels(self) -> None:
        self.assertEqual(self.block.projection[0][0].out_channels, 32)

    def test_projection_kernel_size(self) -> None:
        self.assertEqual(self.block.projection[0][0].kernel_size, (1, 1))

    def test_projection_adapts_to_branch_count(self) -> None:
        block = ASPP(64, 32, atrous_rates=(2, 4))

        self.assertEqual(block.projection[0][0].in_channels, 128)

    def test_dropout_layer_type(self) -> None:
        self.assertIsInstance(self.block.projection[1], nn.Dropout)

    def test_default_dropout_probability(self) -> None:
        self.assertEqual(self.block.projection[1].p, 0.1)

    def test_custom_dropout_probability(self) -> None:
        block = ASPP(64, 32, dropout=0.25)

        self.assertEqual(block.projection[1].p, 0.25)

    # ---------------------------------------------------------
    # Branch outputs and concatenation
    # ---------------------------------------------------------

    def test_all_branch_output_shapes(self) -> None:
        for index, branch in enumerate(self.block.branches):
            with self.subTest(branch=index):
                outputs = branch(self.inputs)

                self.assertEqual(outputs.shape, (2, 32, 8, 8))

    def test_all_branch_outputs_are_finite(self) -> None:
        for index, branch in enumerate(self.block.branches):
            with self.subTest(branch=index):
                outputs = branch(self.inputs)

                self.assertTrue(torch.isfinite(outputs).all().item())

    def test_concatenated_feature_shape(self) -> None:
        features = [branch(self.inputs) for branch in self.block.branches]
        concatenated = torch.cat(features, dim=1)

        self.assertEqual(concatenated.shape, (2, 160, 8, 8))

    def test_forward_matches_explicit_branch_fusion(self) -> None:
        self.block.eval()

        with torch.inference_mode():
            features = [branch(self.inputs) for branch in self.block.branches]
            concatenated = torch.cat(features, dim=1)
            expected = self.block.projection(concatenated)
            actual = self.block(self.inputs)

        torch.testing.assert_close(actual, expected)

    # ---------------------------------------------------------
    # Output properties
    # ---------------------------------------------------------

    def test_output_shape(self) -> None:
        outputs = self.block(self.inputs)

        self.assertEqual(outputs.shape, (2, 32, 8, 8))

    def test_rectangular_input(self) -> None:
        inputs = torch.randn(2, 64, 8, 12)
        outputs = self.block(inputs)

        self.assertEqual(outputs.shape, (2, 32, 8, 12))

    def test_odd_spatial_dimensions(self) -> None:
        inputs = torch.randn(2, 64, 7, 11)
        outputs = self.block(inputs)

        self.assertEqual(outputs.shape, (2, 32, 7, 11))

    def test_custom_output_channels(self) -> None:
        block = ASPP(64, 48)
        outputs = block(self.inputs)

        self.assertEqual(outputs.shape, (2, 48, 8, 8))

    def test_output_dtype(self) -> None:
        outputs = self.block(self.inputs)

        self.assertEqual(outputs.dtype, torch.float32)

    def test_output_values_are_finite(self) -> None:
        outputs = self.block(self.inputs)

        self.assertTrue(torch.isfinite(outputs).all().item())

    def test_output_values_are_non_negative(self) -> None:
        outputs = self.block(self.inputs)

        self.assertTrue((outputs >= 0).all().item())

    # ---------------------------------------------------------
    # Parameter count
    # ---------------------------------------------------------

    def test_parameter_count(self) -> None:
        pointwise_parameters = 64 * 32 + 2 * 32
        atrous_parameters = 3 * (64 * 32 * 9 + 2 * 32)
        pooling_parameters = 64 * 32 + 2 * 32
        projection_parameters = 160 * 32 + 2 * 32

        expected = pointwise_parameters + atrous_parameters + pooling_parameters + projection_parameters
        actual = sum(parameter.numel() for parameter in self.block.parameters())

        self.assertEqual(actual, expected)

    def test_default_architecture_parameter_count(self) -> None:
        block = ASPP(2048, 256)

        actual = sum(parameter.numel() for parameter in block.parameters())

        self.assertEqual(actual, 15535104)

    def test_atrous_rates_do_not_change_parameter_count(self) -> None:
        block = ASPP(64, 32, atrous_rates=(12, 24, 36))

        expected = sum(parameter.numel() for parameter in self.block.parameters())
        actual = sum(parameter.numel() for parameter in block.parameters())

        self.assertEqual(actual, expected)

    # ---------------------------------------------------------
    # Gradient propagation
    # ---------------------------------------------------------

    def test_all_parameter_gradients_are_available(self) -> None:
        outputs = self.block(self.inputs)
        outputs.mean().backward()

        for name, parameter in self.block.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)

    def test_all_parameter_gradients_are_finite(self) -> None:
        outputs = self.block(self.inputs)
        outputs.mean().backward()

        for name, parameter in self.block.named_parameters():
            with self.subTest(parameter=name):
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_all_branches_have_nonzero_gradients(self) -> None:
        outputs = self.block(self.inputs)
        outputs.mean().backward()

        for index, branch in enumerate(self.block.branches):
            with self.subTest(branch=index):
                has_gradient = any(parameter.grad is not None and (parameter.grad != 0).any().item() for parameter in branch.parameters())

                self.assertTrue(has_gradient)

    def test_projection_has_nonzero_gradients(self) -> None:
        outputs = self.block(self.inputs)
        outputs.mean().backward()

        self.assertTrue((self.block.projection[0][0].weight.grad != 0).any().item())

    def test_input_gradient_propagation(self) -> None:
        inputs = self.inputs.clone().requires_grad_(True)

        outputs = self.block(inputs)
        outputs.mean().backward()

        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all().item())
        self.assertTrue((inputs.grad != 0).any().item())

    # ---------------------------------------------------------
    # Dropout and inference
    # ---------------------------------------------------------

    def test_dropout_enabled_in_training_mode(self) -> None:
        self.block.train()

        self.assertTrue(self.block.projection[1].training)

    def test_dropout_disabled_in_evaluation_mode(self) -> None:
        self.block.eval()

        self.assertFalse(self.block.projection[1].training)

    def test_single_image_in_evaluation_mode(self) -> None:
        self.block.eval()

        with torch.inference_mode():
            outputs = self.block(self.inputs[:1])

        self.assertEqual(outputs.shape, (1, 32, 8, 8))

    def test_deterministic_evaluation(self) -> None:
        self.block.eval()

        with torch.inference_mode():
            first = self.block(self.inputs)
            second = self.block(self.inputs)

        torch.testing.assert_close(first, second)



class TestResNetBackbone(unittest.TestCase):
    """Test ResNet-50 feature extraction for DeepLabV3+."""

    def setUp(self) -> None:
        torch.manual_seed(42)

        self.backbone = ResNetBackbone(pretrained=False, output_stride=16)
        self.inputs = torch.randn(2, 3, 64, 64)

    # ---------------------------------------------------------
    # Architecture
    # ---------------------------------------------------------

    def test_is_module(self) -> None:
        self.assertIsInstance(self.backbone, nn.Module)

    def test_default_output_stride(self) -> None:
        self.assertEqual(self.backbone.output_stride, 16)

    def test_low_level_channels(self) -> None:
        self.assertEqual(self.backbone.low_level_channels, 256)

    def test_high_level_channels(self) -> None:
        self.assertEqual(self.backbone.high_level_channels, 2048)

    def test_stem_is_module(self) -> None:
        self.assertIsInstance(self.backbone.stem, nn.Module)

    def test_residual_layers_are_available(self) -> None:
        for name in ("layer1", "layer2", "layer3", "layer4"):
            with self.subTest(layer=name):
                self.assertIsInstance(getattr(self.backbone, name), nn.Module)

    def test_resnet50_block_distribution(self) -> None:
        actual = tuple(len(getattr(self.backbone, f"layer{index}")) for index in range(1, 5))

        self.assertEqual(actual, (3, 4, 6, 3))

    def test_invalid_output_stride(self) -> None:
        with self.assertRaises(ValueError):
            ResNetBackbone(pretrained=False, output_stride=32)

    # ---------------------------------------------------------
    # Output structure
    # ---------------------------------------------------------

    def test_output_is_tuple(self) -> None:
        outputs = self.backbone(self.inputs)

        self.assertIsInstance(outputs, tuple)
        self.assertEqual(len(outputs), 2)

    def test_low_level_output_shape(self) -> None:
        low_level, _ = self.backbone(self.inputs)

        self.assertEqual(low_level.shape, (2, 256, 16, 16))

    def test_high_level_output_shape(self) -> None:
        _, high_level = self.backbone(self.inputs)

        self.assertEqual(high_level.shape, (2, 2048, 4, 4))

    def test_rectangular_input(self) -> None:
        inputs = torch.randn(2, 3, 64, 96)

        low_level, high_level = self.backbone(inputs)

        self.assertEqual(low_level.shape, (2, 256, 16, 24))
        self.assertEqual(high_level.shape, (2, 2048, 4, 6))

    def test_odd_spatial_dimensions(self) -> None:
        inputs = torch.randn(2, 3, 65, 97)

        low_level, high_level = self.backbone(inputs)

        self.assertEqual(low_level.shape, (2, 256, 17, 25))
        self.assertEqual(high_level.shape, (2, 2048, 5, 7))

    def test_output_dtype(self) -> None:
        low_level, high_level = self.backbone(self.inputs)

        self.assertEqual(low_level.dtype, torch.float32)
        self.assertEqual(high_level.dtype, torch.float32)

    def test_output_values_are_finite(self) -> None:
        low_level, high_level = self.backbone(self.inputs)

        self.assertTrue(torch.isfinite(low_level).all().item())
        self.assertTrue(torch.isfinite(high_level).all().item())

    def test_output_values_are_non_negative(self) -> None:
        low_level, high_level = self.backbone(self.inputs)

        self.assertTrue((low_level >= 0).all().item())
        self.assertTrue((high_level >= 0).all().item())

    # ---------------------------------------------------------
    # Output stride
    # ---------------------------------------------------------

    def test_output_stride_eight_configuration(self) -> None:
        backbone = ResNetBackbone(pretrained=False, output_stride=8)

        self.assertEqual(backbone.output_stride, 8)

    def test_output_stride_eight_shapes(self) -> None:
        backbone = ResNetBackbone(pretrained=False, output_stride=8)

        low_level, high_level = backbone(self.inputs)

        self.assertEqual(low_level.shape, (2, 256, 16, 16))
        self.assertEqual(high_level.shape, (2, 2048, 8, 8))

    def test_output_stride_eight_rectangular_input(self) -> None:
        backbone = ResNetBackbone(pretrained=False, output_stride=8)
        inputs = torch.randn(2, 3, 64, 96)

        low_level, high_level = backbone(inputs)

        self.assertEqual(low_level.shape, (2, 256, 16, 24))
        self.assertEqual(high_level.shape, (2, 2048, 8, 12))

    def test_output_stride_does_not_change_low_level_shape(self) -> None:
        backbone = ResNetBackbone(pretrained=False, output_stride=8)

        low_level_16, _ = self.backbone(self.inputs)
        low_level_8, _ = backbone(self.inputs)

        self.assertEqual(low_level_16.shape, low_level_8.shape)

    def test_output_stride_eight_doubles_high_level_resolution(self) -> None:
        backbone = ResNetBackbone(pretrained=False, output_stride=8)

        _, high_level_16 = self.backbone(self.inputs)
        _, high_level_8 = backbone(self.inputs)

        self.assertEqual(high_level_8.shape[-2], 2 * high_level_16.shape[-2])
        self.assertEqual(high_level_8.shape[-1], 2 * high_level_16.shape[-1])

    # ---------------------------------------------------------
    # Parameter count
    # ---------------------------------------------------------

    def test_parameter_count(self) -> None:
        actual = sum(parameter.numel() for parameter in self.backbone.parameters())

        self.assertEqual(actual, 23508032)

    def test_all_parameters_are_trainable(self) -> None:
        self.assertTrue(all(parameter.requires_grad for parameter in self.backbone.parameters()))

    def test_output_stride_does_not_change_parameter_count(self) -> None:
        backbone = ResNetBackbone(pretrained=False, output_stride=8)

        count_16 = sum(parameter.numel() for parameter in self.backbone.parameters())
        count_8 = sum(parameter.numel() for parameter in backbone.parameters())

        self.assertEqual(count_16, count_8)

    # ---------------------------------------------------------
    # Gradient propagation
    # ---------------------------------------------------------

    def test_all_parameter_gradients_are_available(self) -> None:
        low_level, high_level = self.backbone(self.inputs)

        loss = low_level.mean() + high_level.mean()
        loss.backward()

        for name, parameter in self.backbone.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)

    def test_all_parameter_gradients_are_finite(self) -> None:
        low_level, high_level = self.backbone(self.inputs)

        loss = low_level.mean() + high_level.mean()
        loss.backward()

        for name, parameter in self.backbone.named_parameters():
            with self.subTest(parameter=name):
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_all_backbone_stages_have_nonzero_gradients(self) -> None:
        low_level, high_level = self.backbone(self.inputs)

        loss = low_level.mean() + high_level.mean()
        loss.backward()

        for name in ("stem", "layer1", "layer2", "layer3", "layer4"):
            with self.subTest(stage=name):
                stage = getattr(self.backbone, name)
                has_gradient = any(parameter.grad is not None and (parameter.grad != 0).any().item() for parameter in stage.parameters())

                self.assertTrue(has_gradient)

    def test_input_gradient_propagation(self) -> None:
        inputs = self.inputs.clone().requires_grad_(True)

        low_level, high_level = self.backbone(inputs)

        loss = low_level.mean() + high_level.mean()
        loss.backward()

        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all().item())
        self.assertTrue((inputs.grad != 0).any().item())

    # ---------------------------------------------------------
    # Inference
    # ---------------------------------------------------------

    def test_single_image_in_evaluation_mode(self) -> None:
        self.backbone.eval()

        with torch.inference_mode():
            low_level, high_level = self.backbone(self.inputs[:1])

        self.assertEqual(low_level.shape, (1, 256, 16, 16))
        self.assertEqual(high_level.shape, (1, 2048, 4, 4))

    def test_deterministic_evaluation(self) -> None:
        self.backbone.eval()

        with torch.inference_mode():
            low_first, high_first = self.backbone(self.inputs)
            low_second, high_second = self.backbone(self.inputs)

        torch.testing.assert_close(low_first, low_second)
        torch.testing.assert_close(high_first, high_second)


class TestDeepLabV3PlusDecoder(unittest.TestCase):
    """Test spatial refinement and segmentation prediction."""

    def setUp(self) -> None:
        torch.manual_seed(42)

        self.decoder = DeepLabV3PlusDecoder(
            low_level_channels=64,
            aspp_channels=32,
            low_level_projection_channels=16,
            decoder_channels=32,
            out_channels=1,
        )

        self.aspp_features = torch.randn(2, 32, 4, 4)
        self.low_level_features = torch.randn(2, 64, 16, 16)

    # ---------------------------------------------------------
    # Architecture
    # ---------------------------------------------------------

    def test_is_module(self) -> None:
        self.assertIsInstance(self.decoder, nn.Module)

    def test_low_level_projection_type(self) -> None:
        self.assertIsInstance(self.decoder.low_level_projection, ConvBNReLU)

    def test_low_level_projection_input_channels(self) -> None:
        self.assertEqual(self.decoder.low_level_projection[0].in_channels, 64)

    def test_low_level_projection_output_channels(self) -> None:
        self.assertEqual(self.decoder.low_level_projection[0].out_channels, 16)

    def test_low_level_projection_kernel_size(self) -> None:
        self.assertEqual(self.decoder.low_level_projection[0].kernel_size, (1, 1))

    def test_refinement_type(self) -> None:
        self.assertIsInstance(self.decoder.refinement, nn.Sequential)

    def test_refinement_block_count(self) -> None:
        self.assertEqual(len(self.decoder.refinement), 2)

    def test_refinement_block_types(self) -> None:
        for block in self.decoder.refinement:
            self.assertIsInstance(block, ConvBNReLU)

    def test_first_refinement_input_channels(self) -> None:
        self.assertEqual(self.decoder.refinement[0][0].in_channels, 48)

    def test_first_refinement_output_channels(self) -> None:
        self.assertEqual(self.decoder.refinement[0][0].out_channels, 32)

    def test_second_refinement_input_channels(self) -> None:
        self.assertEqual(self.decoder.refinement[1][0].in_channels, 32)

    def test_second_refinement_output_channels(self) -> None:
        self.assertEqual(self.decoder.refinement[1][0].out_channels, 32)

    def test_refinement_kernel_sizes(self) -> None:
        for block in self.decoder.refinement:
            self.assertEqual(block[0].kernel_size, (3, 3))

    def test_classifier_type(self) -> None:
        self.assertIsInstance(self.decoder.classifier, nn.Conv2d)

    def test_classifier_input_channels(self) -> None:
        self.assertEqual(self.decoder.classifier.in_channels, 32)

    def test_classifier_output_channels(self) -> None:
        self.assertEqual(self.decoder.classifier.out_channels, 1)

    def test_classifier_kernel_size(self) -> None:
        self.assertEqual(self.decoder.classifier.kernel_size, (1, 1))

    # ---------------------------------------------------------
    # Spatial refinement
    # ---------------------------------------------------------

    def test_projected_low_level_shape(self) -> None:
        projected = self.decoder.low_level_projection(self.low_level_features)

        self.assertEqual(projected.shape, (2, 16, 16, 16))

    def test_forward_matches_explicit_feature_fusion(self) -> None:
        self.decoder.eval()

        with torch.inference_mode():
            projected = self.decoder.low_level_projection(self.low_level_features)

            upsampled = torch.nn.functional.interpolate(
                self.aspp_features,
                size=projected.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            fused = torch.cat((upsampled, projected), dim=1)
            refined = self.decoder.refinement(fused)
            expected = self.decoder.classifier(refined)

            actual = self.decoder(self.aspp_features, self.low_level_features)

        torch.testing.assert_close(actual, expected)

    # ---------------------------------------------------------
    # Output properties
    # ---------------------------------------------------------

    def test_output_shape(self) -> None:
        outputs = self.decoder(self.aspp_features, self.low_level_features)

        self.assertEqual(outputs.shape, (2, 1, 16, 16))

    def test_rectangular_features(self) -> None:
        aspp_features = torch.randn(2, 32, 4, 6)
        low_level_features = torch.randn(2, 64, 16, 24)

        outputs = self.decoder(aspp_features, low_level_features)

        self.assertEqual(outputs.shape, (2, 1, 16, 24))

    def test_odd_spatial_dimensions(self) -> None:
        aspp_features = torch.randn(2, 32, 5, 7)
        low_level_features = torch.randn(2, 64, 17, 25)

        outputs = self.decoder(aspp_features, low_level_features)

        self.assertEqual(outputs.shape, (2, 1, 17, 25))

    def test_same_spatial_dimensions(self) -> None:
        aspp_features = torch.randn(2, 32, 16, 16)

        outputs = self.decoder(aspp_features, self.low_level_features)

        self.assertEqual(outputs.shape, (2, 1, 16, 16))

    def test_output_dtype(self) -> None:
        outputs = self.decoder(self.aspp_features, self.low_level_features)

        self.assertEqual(outputs.dtype, torch.float32)

    def test_output_values_are_finite(self) -> None:
        outputs = self.decoder(self.aspp_features, self.low_level_features)

        self.assertTrue(torch.isfinite(outputs).all().item())

    def test_custom_output_channels(self) -> None:
        decoder = DeepLabV3PlusDecoder(
            low_level_channels=64,
            aspp_channels=32,
            low_level_projection_channels=16,
            decoder_channels=32,
            out_channels=3,
        )

        outputs = decoder(self.aspp_features, self.low_level_features)

        self.assertEqual(outputs.shape, (2, 3, 16, 16))

    def test_output_contains_unbounded_logits(self) -> None:
        with torch.no_grad():
            self.decoder.classifier.weight.zero_()
            self.decoder.classifier.bias.fill_(-2.0)

        outputs = self.decoder(self.aspp_features, self.low_level_features)

        torch.testing.assert_close(outputs, torch.full_like(outputs, -2.0))

        with torch.no_grad():
            self.decoder.classifier.bias.fill_(2.0)

        outputs = self.decoder(self.aspp_features, self.low_level_features)

        torch.testing.assert_close(outputs, torch.full_like(outputs, 2.0))

    # ---------------------------------------------------------
    # Parameter count
    # ---------------------------------------------------------

    def test_parameter_count(self) -> None:
        projection_parameters = 64 * 16 + 2 * 16
        first_refinement_parameters = 48 * 32 * 9 + 2 * 32
        second_refinement_parameters = 32 * 32 * 9 + 2 * 32
        classifier_parameters = 32 + 1

        expected = projection_parameters + first_refinement_parameters + second_refinement_parameters + classifier_parameters
        actual = sum(parameter.numel() for parameter in self.decoder.parameters())

        self.assertEqual(actual, expected)

    def test_default_architecture_parameter_count(self) -> None:
        decoder = DeepLabV3PlusDecoder()

        actual = sum(parameter.numel() for parameter in decoder.parameters())

        self.assertEqual(actual, 1303905)

    # ---------------------------------------------------------
    # Gradient propagation
    # ---------------------------------------------------------

    def test_all_parameter_gradients_are_available(self) -> None:
        outputs = self.decoder(self.aspp_features, self.low_level_features)
        outputs.square().mean().backward()

        for name, parameter in self.decoder.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)

    def test_all_parameter_gradients_are_finite(self) -> None:
        outputs = self.decoder(self.aspp_features, self.low_level_features)
        outputs.square().mean().backward()

        for name, parameter in self.decoder.named_parameters():
            with self.subTest(parameter=name):
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_all_decoder_stages_have_nonzero_gradients(self) -> None:
        outputs = self.decoder(self.aspp_features, self.low_level_features)
        outputs.square().mean().backward()

        for name in ("low_level_projection", "refinement", "classifier"):
            with self.subTest(stage=name):
                stage = getattr(self.decoder, name)
                has_gradient = any(parameter.grad is not None and (parameter.grad != 0).any().item() for parameter in stage.parameters())

                self.assertTrue(has_gradient)

    def test_aspp_gradient_propagation(self) -> None:
        aspp_features = self.aspp_features.clone().requires_grad_(True)

        outputs = self.decoder(aspp_features, self.low_level_features)
        outputs.square().mean().backward()

        self.assertIsNotNone(aspp_features.grad)
        self.assertTrue(torch.isfinite(aspp_features.grad).all().item())
        self.assertTrue((aspp_features.grad != 0).any().item())

    def test_low_level_gradient_propagation(self) -> None:
        low_level_features = self.low_level_features.clone().requires_grad_(True)

        outputs = self.decoder(self.aspp_features, low_level_features)
        outputs.square().mean().backward()

        self.assertIsNotNone(low_level_features.grad)
        self.assertTrue(torch.isfinite(low_level_features.grad).all().item())
        self.assertTrue((low_level_features.grad != 0).any().item())

    # ---------------------------------------------------------
    # Inference
    # ---------------------------------------------------------

    def test_single_image_in_evaluation_mode(self) -> None:
        self.decoder.eval()

        with torch.inference_mode():
            outputs = self.decoder(self.aspp_features[:1], self.low_level_features[:1])

        self.assertEqual(outputs.shape, (1, 1, 16, 16))

    def test_deterministic_evaluation(self) -> None:
        self.decoder.eval()

        with torch.inference_mode():
            first = self.decoder(self.aspp_features, self.low_level_features)
            second = self.decoder(self.aspp_features, self.low_level_features)

        torch.testing.assert_close(first, second)


class TestDeepLabV3Plus(unittest.TestCase):
    """Test the complete DeepLabV3+ segmentation architecture."""

    def setUp(self) -> None:
        torch.manual_seed(42)

        self.model = DeepLabV3Plus(pretrained=False)
        self.images = torch.randn(2, 3, 64, 64)

    # ---------------------------------------------------------
    # Architecture
    # ---------------------------------------------------------

    def test_is_module(self) -> None:
        self.assertIsInstance(self.model, nn.Module)

    def test_backbone_type(self) -> None:
        self.assertIsInstance(self.model.backbone, ResNetBackbone)

    def test_aspp_type(self) -> None:
        self.assertIsInstance(self.model.aspp, ASPP)

    def test_decoder_type(self) -> None:
        self.assertIsInstance(self.model.decoder, DeepLabV3PlusDecoder)

    def test_total_parameter_count(self) -> None:
        actual = sum(parameter.numel() for parameter in self.model.parameters())

        self.assertEqual(actual, 40347041)

    def test_all_parameters_are_trainable(self) -> None:
        self.assertTrue(all(parameter.requires_grad for parameter in self.model.parameters()))

    def test_component_parameter_counts(self) -> None:
        expected_counts = {
            "backbone": 23508032,
            "aspp": 15535104,
            "decoder": 1303905,
        }

        for name, expected in expected_counts.items():
            with self.subTest(component=name):
                component = getattr(self.model, name)
                actual = sum(parameter.numel() for parameter in component.parameters())

                self.assertEqual(actual, expected)

    # ---------------------------------------------------------
    # Output structure
    # ---------------------------------------------------------

    def test_output_is_tensor(self) -> None:
        outputs = self.model(self.images)

        self.assertIsInstance(outputs, torch.Tensor)

    def test_output_shape(self) -> None:
        outputs = self.model(self.images)

        self.assertEqual(outputs.shape, (2, 1, 64, 64))

    def test_output_dtype(self) -> None:
        outputs = self.model(self.images)

        self.assertEqual(outputs.dtype, torch.float32)

    def test_output_values_are_finite(self) -> None:
        outputs = self.model(self.images)

        self.assertTrue(torch.isfinite(outputs).all().item())

    def test_rectangular_input(self) -> None:
        images = torch.randn(2, 3, 64, 96)

        outputs = self.model(images)

        self.assertEqual(outputs.shape, (2, 1, 64, 96))

    def test_odd_spatial_dimensions(self) -> None:
        images = torch.randn(2, 3, 65, 97)

        outputs = self.model(images)

        self.assertEqual(outputs.shape, (2, 1, 65, 97))

    def test_standard_image_resolution(self) -> None:
        self.model.eval()

        images = torch.randn(1, 3, 256, 256)

        with torch.inference_mode():
            outputs = self.model(images)

        self.assertEqual(outputs.shape, (1, 1, 256, 256))

    def test_output_stride_eight(self) -> None:
        model = DeepLabV3Plus(pretrained=False, output_stride=8)

        outputs = model(self.images)

        self.assertEqual(outputs.shape, (2, 1, 64, 64))

    def test_custom_output_channels(self) -> None:
        model = DeepLabV3Plus(pretrained=False, out_channels=3)

        outputs = model(self.images)

        self.assertEqual(outputs.shape, (2, 3, 64, 64))

    # ---------------------------------------------------------
    # Component integration
    # ---------------------------------------------------------

    def test_forward_matches_explicit_pipeline(self) -> None:
        self.model.eval()

        with torch.inference_mode():
            low_level, high_level = self.model.backbone(self.images)
            aspp_features = self.model.aspp(high_level)
            decoder_logits = self.model.decoder(aspp_features, low_level)

            expected = torch.nn.functional.interpolate(
                decoder_logits,
                size=self.images.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            actual = self.model(self.images)

        torch.testing.assert_close(actual, expected)

    def test_negative_logits_are_preserved(self) -> None:
        with torch.no_grad():
            self.model.decoder.classifier.weight.zero_()
            self.model.decoder.classifier.bias.fill_(-2.0)

        outputs = self.model(self.images)

        torch.testing.assert_close(outputs, torch.full_like(outputs, -2.0))

    def test_positive_logits_are_not_bounded(self) -> None:
        with torch.no_grad():
            self.model.decoder.classifier.weight.zero_()
            self.model.decoder.classifier.bias.fill_(3.0)

        outputs = self.model(self.images)

        torch.testing.assert_close(outputs, torch.full_like(outputs, 3.0))

    # ---------------------------------------------------------
    # Loss compatibility
    # ---------------------------------------------------------

    def test_bce_dice_loss_compatibility(self) -> None:
        criterion = BCEDiceLoss()
        targets = torch.randint(0, 2, (2, 1, 64, 64)).float()

        outputs = self.model(self.images)
        loss = criterion(outputs, targets)

        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreaterEqual(loss.item(), 0.0)

    def test_empty_target_loss_is_finite(self) -> None:
        criterion = BCEDiceLoss()
        targets = torch.zeros(2, 1, 64, 64)

        outputs = self.model(self.images)
        loss = criterion(outputs, targets)

        self.assertTrue(torch.isfinite(loss).item())

    def test_full_target_loss_is_finite(self) -> None:
        criterion = BCEDiceLoss()
        targets = torch.ones(2, 1, 64, 64)

        outputs = self.model(self.images)
        loss = criterion(outputs, targets)

        self.assertTrue(torch.isfinite(loss).item())

    # ---------------------------------------------------------
    # Gradient propagation
    # ---------------------------------------------------------

    def test_all_parameter_gradients_are_available(self) -> None:
        outputs = self.model(self.images)
        outputs.square().mean().backward()

        for name, parameter in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)

    def test_all_parameter_gradients_are_finite(self) -> None:
        outputs = self.model(self.images)
        outputs.square().mean().backward()

        for name, parameter in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_all_components_have_nonzero_gradients(self) -> None:
        outputs = self.model(self.images)
        outputs.square().mean().backward()

        for name in ("backbone", "aspp", "decoder"):
            with self.subTest(component=name):
                component = getattr(self.model, name)
                has_gradient = any(parameter.grad is not None and (parameter.grad != 0).any().item() for parameter in component.parameters())

                self.assertTrue(has_gradient)

    def test_input_gradient_propagation(self) -> None:
        images = self.images.clone().requires_grad_(True)

        outputs = self.model(images)
        outputs.square().mean().backward()

        self.assertIsNotNone(images.grad)
        self.assertTrue(torch.isfinite(images.grad).all().item())
        self.assertTrue((images.grad != 0).any().item())

    # ---------------------------------------------------------
    # Optimization
    # ---------------------------------------------------------

    def test_optimizer_updates_all_components(self) -> None:
        criterion = BCEDiceLoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001)
        targets = torch.randint(0, 2, (2, 1, 64, 64)).float()

        components = {
            "backbone": self.model.backbone,
            "aspp": self.model.aspp,
            "decoder": self.model.decoder,
        }

        parameters = {
            name: next(component.parameters())
            for name, component in components.items()
        }

        before = {
            name: parameter.detach().clone()
            for name, parameter in parameters.items()
        }

        optimizer.zero_grad(set_to_none=True)

        outputs = self.model(self.images)
        loss = criterion(outputs, targets)

        loss.backward()
        optimizer.step()

        for name, parameter in parameters.items():
            with self.subTest(component=name):
                self.assertFalse(torch.equal(before[name], parameter.detach()))
                self.assertTrue(torch.isfinite(parameter).all().item())

    # ---------------------------------------------------------
    # Inference
    # ---------------------------------------------------------

    def test_single_image_in_evaluation_mode(self) -> None:
        self.model.eval()

        with torch.inference_mode():
            outputs = self.model(self.images[:1])

        self.assertEqual(outputs.shape, (1, 1, 64, 64))

    def test_deterministic_evaluation(self) -> None:
        self.model.eval()

        with torch.inference_mode():
            first = self.model(self.images)
            second = self.model(self.images)

        torch.testing.assert_close(first, second)

    def test_inference_does_not_require_gradients(self) -> None:
        self.model.eval()

        with torch.inference_mode():
            outputs = self.model(self.images)

        self.assertFalse(outputs.requires_grad)

    def test_probability_range(self) -> None:
        self.model.eval()

        with torch.inference_mode():
            logits = self.model(self.images)
            probabilities = torch.sigmoid(logits)

        self.assertTrue((probabilities >= 0).all().item())
        self.assertTrue((probabilities <= 1).all().item())

    # ---------------------------------------------------------
    # Serialization
    # ---------------------------------------------------------

    def test_state_dict_round_trip(self) -> None:
        restored_model = DeepLabV3Plus(pretrained=False)
        restored_model.load_state_dict(self.model.state_dict())

        self.model.eval()
        restored_model.eval()

        with torch.inference_mode():
            expected = self.model(self.images)
            actual = restored_model(self.images)

        torch.testing.assert_close(actual, expected)

