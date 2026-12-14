import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from torch import nn

from src.models.unet import UNet
from src.evaluation.inference import (
    load_trained_model, predict_probabilities,
    predict_masks, evaluate_model
)


class ConstantLogitModel(nn.Module):
    """Return constant logits while recording inference conditions."""

    def __init__(self, logit: float = 0.0) -> None:
        super().__init__()

        self.logit = nn.Parameter(torch.tensor(logit, dtype=torch.float32))
        self.forward_calls = 0
        self.last_training_mode = None
        self.last_grad_enabled = None
        self.last_inference_mode = None
        self.last_input_dtype = None
        self.last_input_device = None

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Generate constant logits matching the input spatial dimensions."""
        self.forward_calls += 1
        self.last_training_mode = self.training
        self.last_grad_enabled = torch.is_grad_enabled()
        self.last_inference_mode = torch.is_inference_mode_enabled()
        self.last_input_dtype = images.dtype
        self.last_input_device = images.device

        shape = (images.shape[0], 1, images.shape[2], images.shape[3])

        return self.logit.expand(shape)


class IdentityLogitModel(nn.Module):
    """Use the first image channel as spatially controlled logits."""

    def __init__(self) -> None:
        super().__init__()

        self.offset = nn.Parameter(torch.tensor(0.0))
        self.forward_calls = 0

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return the first image channel as logits."""
        self.forward_calls += 1

        return images[:, :1] + self.offset


class InvalidShapeModel(nn.Module):
    """Return logits with an intentionally invalid shape."""

    def __init__(self, output_shape: tuple[int, ...]) -> None:
        super().__init__()

        self.anchor = nn.Parameter(torch.tensor(0.0))
        self.output_shape = output_shape

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Generate logits with the configured invalid dimensions."""
        return torch.zeros(self.output_shape, device=images.device) + self.anchor


class TestPredictProbabilities(unittest.TestCase):
    """Test probability prediction from binary segmentation logits."""

    def setUp(self) -> None:
        self.images = torch.zeros((2, 3, 8, 8))
        self.model = ConstantLogitModel(logit=0.0)

    # ---------------------------------------------------------
    # Output structure and numerical properties
    # ---------------------------------------------------------

    def test_output_is_tensor(self) -> None:
        probabilities = predict_probabilities(self.model, self.images)

        self.assertIsInstance(probabilities, torch.Tensor)

    def test_output_shape(self) -> None:
        probabilities = predict_probabilities(self.model, self.images)

        self.assertEqual(probabilities.shape, (2, 1, 8, 8))

    def test_output_dtype(self) -> None:
        probabilities = predict_probabilities(self.model, self.images)

        self.assertEqual(probabilities.dtype, torch.float32)

    def test_output_device(self) -> None:
        probabilities = predict_probabilities(self.model, self.images)

        self.assertEqual(probabilities.device, torch.device("cpu"))

    def test_probabilities_are_finite(self) -> None:
        probabilities = predict_probabilities(self.model, self.images)

        self.assertTrue(torch.isfinite(probabilities).all().item())

    def test_probabilities_are_bounded(self) -> None:
        probabilities = predict_probabilities(self.model, self.images)

        self.assertTrue((probabilities >= 0.0).all().item())
        self.assertTrue((probabilities <= 1.0).all().item())

    # ---------------------------------------------------------
    # Sigmoid conversion
    # ---------------------------------------------------------

    def test_zero_logits_produce_half_probability(self) -> None:
        probabilities = predict_probabilities(self.model, self.images)

        torch.testing.assert_close(probabilities, torch.full_like(probabilities, 0.5))

    def test_positive_logits_produce_high_probabilities(self) -> None:
        model = ConstantLogitModel(logit=2.0)
        probabilities = predict_probabilities(model, self.images)

        self.assertTrue((probabilities > 0.5).all().item())

    def test_negative_logits_produce_low_probabilities(self) -> None:
        model = ConstantLogitModel(logit=-2.0)
        probabilities = predict_probabilities(model, self.images)

        self.assertTrue((probabilities < 0.5).all().item())

    def test_known_sigmoid_value(self) -> None:
        model = ConstantLogitModel(logit=2.0)
        probabilities = predict_probabilities(model, self.images)
        expected = 1.0 / (1.0 + np.exp(-2.0))

        torch.testing.assert_close(probabilities, torch.full_like(probabilities, expected))

    def test_sigmoid_is_applied_exactly_once(self) -> None:
        probabilities = predict_probabilities(self.model, self.images)

        torch.testing.assert_close(probabilities, torch.full_like(probabilities, 0.5))

    def test_large_positive_logits(self) -> None:
        model = ConstantLogitModel(logit=100.0)
        probabilities = predict_probabilities(model, self.images)

        torch.testing.assert_close(probabilities, torch.ones_like(probabilities))

    def test_large_negative_logits(self) -> None:
        model = ConstantLogitModel(logit=-100.0)
        probabilities = predict_probabilities(model, self.images)

        torch.testing.assert_close(probabilities, torch.zeros_like(probabilities))

    def test_spatial_probability_values(self) -> None:
        model = IdentityLogitModel()
        images = torch.zeros((1, 3, 2, 2))
        images[0, 0] = torch.tensor([[-2.0, 0.0], [1.0, 2.0]])

        probabilities = predict_probabilities(model, images)
        expected = torch.sigmoid(images[:, :1])

        torch.testing.assert_close(probabilities, expected)

    # ---------------------------------------------------------
    # Inference execution conditions
    # ---------------------------------------------------------

    def test_model_is_switched_to_evaluation_mode(self) -> None:
        self.model.train()

        predict_probabilities(self.model, self.images)

        self.assertFalse(self.model.training)

    def test_forward_runs_in_evaluation_mode(self) -> None:
        self.model.train()

        predict_probabilities(self.model, self.images)

        self.assertFalse(self.model.last_training_mode)

    def test_gradients_are_disabled_during_forward(self) -> None:
        with torch.enable_grad():
            predict_probabilities(self.model, self.images)

        self.assertFalse(self.model.last_grad_enabled)

    def test_inference_mode_is_enabled(self) -> None:
        predict_probabilities(self.model, self.images)

        self.assertTrue(self.model.last_inference_mode)

    def test_output_does_not_require_gradients(self) -> None:
        probabilities = predict_probabilities(self.model, self.images)

        self.assertFalse(probabilities.requires_grad)

    def test_output_has_no_gradient_function(self) -> None:
        probabilities = predict_probabilities(self.model, self.images)

        self.assertIsNone(probabilities.grad_fn)

    def test_model_parameters_are_not_modified(self) -> None:
        original_parameter = self.model.logit.detach().clone()

        predict_probabilities(self.model, self.images)

        torch.testing.assert_close(self.model.logit, original_parameter)

    def test_model_parameter_gradients_remain_empty(self) -> None:
        predict_probabilities(self.model, self.images)

        self.assertIsNone(self.model.logit.grad)

    def test_forward_is_called_once(self) -> None:
        predict_probabilities(self.model, self.images)

        self.assertEqual(self.model.forward_calls, 1)

    def test_repeated_predictions_are_identical(self) -> None:
        first = predict_probabilities(self.model, self.images)
        second = predict_probabilities(self.model, self.images)

        torch.testing.assert_close(first, second)

    # ---------------------------------------------------------
    # Input conversion and supported dimensions
    # ---------------------------------------------------------

    def test_float64_input_is_converted_to_float32(self) -> None:
        images = self.images.to(torch.float64)

        predict_probabilities(self.model, images)

        self.assertEqual(self.model.last_input_dtype, torch.float32)

    def test_uint8_input_is_converted_to_float32(self) -> None:
        images = self.images.to(torch.uint8)

        predict_probabilities(self.model, images)

        self.assertEqual(self.model.last_input_dtype, torch.float32)

    def test_input_is_moved_to_model_device(self) -> None:
        predict_probabilities(self.model, self.images)

        self.assertEqual(self.model.last_input_device, self.model.logit.device)

    def test_input_tensor_is_not_modified(self) -> None:
        original_images = self.images.clone()

        predict_probabilities(self.model, self.images)

        torch.testing.assert_close(self.images, original_images)

    def test_single_image_batch(self) -> None:
        images = torch.zeros((1, 3, 8, 8))
        probabilities = predict_probabilities(self.model, images)

        self.assertEqual(probabilities.shape, (1, 1, 8, 8))

    def test_larger_batch(self) -> None:
        images = torch.zeros((5, 3, 8, 8))
        probabilities = predict_probabilities(self.model, images)

        self.assertEqual(probabilities.shape, (5, 1, 8, 8))

    def test_rectangular_images(self) -> None:
        images = torch.zeros((2, 3, 8, 16))
        probabilities = predict_probabilities(self.model, images)

        self.assertEqual(probabilities.shape, (2, 1, 8, 16))

    # ---------------------------------------------------------
    # Invalid inputs
    # ---------------------------------------------------------

    def test_two_dimensional_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            predict_probabilities(self.model, torch.zeros((8, 8)))

    def test_three_dimensional_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            predict_probabilities(self.model, torch.zeros((3, 8, 8)))

    def test_five_dimensional_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            predict_probabilities(self.model, torch.zeros((1, 2, 3, 8, 8)))

    def test_empty_batch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            predict_probabilities(self.model, torch.zeros((0, 3, 8, 8)))

    # ---------------------------------------------------------
    # Invalid model outputs
    # ---------------------------------------------------------

    def test_invalid_output_batch_size_is_rejected(self) -> None:
        model = InvalidShapeModel((1, 1, 8, 8))

        with self.assertRaises(ValueError):
            predict_probabilities(model, self.images)

    def test_invalid_output_channel_count_is_rejected(self) -> None:
        model = InvalidShapeModel((2, 2, 8, 8))

        with self.assertRaises(ValueError):
            predict_probabilities(model, self.images)

    def test_invalid_output_height_is_rejected(self) -> None:
        model = InvalidShapeModel((2, 1, 4, 8))

        with self.assertRaises(ValueError):
            predict_probabilities(model, self.images)

    def test_invalid_output_width_is_rejected(self) -> None:
        model = InvalidShapeModel((2, 1, 8, 4))

        with self.assertRaises(ValueError):
            predict_probabilities(model, self.images)

    def test_three_dimensional_output_is_rejected(self) -> None:
        model = InvalidShapeModel((2, 8, 8))

        with self.assertRaises(ValueError):
            predict_probabilities(model, self.images)

    def test_nan_logits_are_rejected(self) -> None:
        model = ConstantLogitModel(logit=float("nan"))

        with self.assertRaises(RuntimeError):
            predict_probabilities(model, self.images)

    def test_positive_infinite_logits_are_rejected(self) -> None:
        model = ConstantLogitModel(logit=float("inf"))

        with self.assertRaises(RuntimeError):
            predict_probabilities(model, self.images)

    def test_negative_infinite_logits_are_rejected(self) -> None:
        model = ConstantLogitModel(logit=float("-inf"))

        with self.assertRaises(RuntimeError):
            predict_probabilities(model, self.images)


class TestPredictMasks(unittest.TestCase):
    """Test binary mask generation from segmentation probabilities."""

    def setUp(self) -> None:
        self.probabilities = torch.tensor([
            [
                [
                    [0.0, 0.25, 0.49],
                    [0.5, 0.51, 0.75],
                    [0.9, 0.99, 1.0],
                ]
            ]
        ], dtype=torch.float32)

    # ---------------------------------------------------------
    # Output structure and properties
    # ---------------------------------------------------------

    def test_output_is_tensor(self) -> None:
        masks = predict_masks(self.probabilities)

        self.assertIsInstance(masks, torch.Tensor)

    def test_output_shape_matches_input(self) -> None:
        masks = predict_masks(self.probabilities)

        self.assertEqual(masks.shape, self.probabilities.shape)

    def test_output_dtype_is_uint8(self) -> None:
        masks = predict_masks(self.probabilities)

        self.assertEqual(masks.dtype, torch.uint8)

    def test_output_contains_only_binary_values(self) -> None:
        masks = predict_masks(self.probabilities)

        self.assertTrue(((masks == 0) | (masks == 1)).all().item())

    def test_output_device_matches_input(self) -> None:
        masks = predict_masks(self.probabilities)

        self.assertEqual(masks.device, self.probabilities.device)

    def test_output_does_not_require_gradients(self) -> None:
        probabilities = self.probabilities.clone().requires_grad_(True)
        masks = predict_masks(probabilities)

        self.assertFalse(masks.requires_grad)

    def test_input_probabilities_are_not_modified(self) -> None:
        original = self.probabilities.clone()

        predict_masks(self.probabilities)

        torch.testing.assert_close(self.probabilities, original)

    # ---------------------------------------------------------
    # Thresholding behavior
    # ---------------------------------------------------------

    def test_default_threshold_is_half(self) -> None:
        default_masks = predict_masks(self.probabilities)
        explicit_masks = predict_masks(self.probabilities, threshold=0.5)

        torch.testing.assert_close(default_masks, explicit_masks)

    def test_known_binary_mask(self) -> None:
        masks = predict_masks(self.probabilities, threshold=0.5)

        expected = torch.tensor([
            [
                [
                    [0, 0, 0],
                    [1, 1, 1],
                    [1, 1, 1],
                ]
            ]
        ], dtype=torch.uint8)

        torch.testing.assert_close(masks, expected)

    def test_probability_below_threshold_is_negative(self) -> None:
        probabilities = torch.full((1, 1, 2, 2), 0.49)
        masks = predict_masks(probabilities, threshold=0.5)

        self.assertEqual(masks.sum().item(), 0)

    def test_probability_equal_to_threshold_is_positive(self) -> None:
        probabilities = torch.full((1, 1, 2, 2), 0.5)
        masks = predict_masks(probabilities, threshold=0.5)

        self.assertEqual(masks.sum().item(), 4)

    def test_probability_above_threshold_is_positive(self) -> None:
        probabilities = torch.full((1, 1, 2, 2), 0.51)
        masks = predict_masks(probabilities, threshold=0.5)

        self.assertEqual(masks.sum().item(), 4)

    def test_low_threshold(self) -> None:
        masks = predict_masks(self.probabilities, threshold=0.25)

        self.assertEqual(masks.sum().item(), 8)

    def test_high_threshold(self) -> None:
        masks = predict_masks(self.probabilities, threshold=0.75)

        self.assertEqual(masks.sum().item(), 4)

    def test_zero_threshold_produces_full_mask(self) -> None:
        masks = predict_masks(self.probabilities, threshold=0.0)

        torch.testing.assert_close(masks, torch.ones_like(masks))

    def test_unit_threshold_selects_only_unit_probabilities(self) -> None:
        masks = predict_masks(self.probabilities, threshold=1.0)

        self.assertEqual(masks.sum().item(), 1)

    def test_zero_probabilities_produce_empty_mask(self) -> None:
        probabilities = torch.zeros((1, 1, 4, 4))
        masks = predict_masks(probabilities, threshold=0.5)

        self.assertEqual(masks.sum().item(), 0)

    def test_unit_probabilities_produce_full_mask(self) -> None:
        probabilities = torch.ones((1, 1, 4, 4))
        masks = predict_masks(probabilities, threshold=0.5)

        self.assertEqual(masks.sum().item(), 16)

    def test_half_probabilities_produce_full_mask_at_half_threshold(self) -> None:
        probabilities = torch.full((1, 1, 4, 4), 0.5)
        masks = predict_masks(probabilities, threshold=0.5)

        self.assertEqual(masks.sum().item(), 16)

    # ---------------------------------------------------------
    # Prediction consistency
    # ---------------------------------------------------------

    def test_repeated_predictions_are_identical(self) -> None:
        first = predict_masks(self.probabilities)
        second = predict_masks(self.probabilities)

        torch.testing.assert_close(first, second)

    def test_increasing_threshold_cannot_increase_positive_area(self) -> None:
        thresholds = [0.0, 0.25, 0.5, 0.75, 1.0]
        positive_areas = []

        for threshold in thresholds:
            masks = predict_masks(self.probabilities, threshold)
            positive_areas.append(masks.sum().item())

        self.assertEqual(positive_areas, sorted(positive_areas, reverse=True))

    def test_high_threshold_mask_is_subset_of_low_threshold_mask(self) -> None:
        low_mask = predict_masks(self.probabilities, threshold=0.25)
        high_mask = predict_masks(self.probabilities, threshold=0.75)

        self.assertTrue((high_mask <= low_mask).all().item())

    def test_batch_predictions_are_independent(self) -> None:
        first = torch.full((1, 1, 4, 4), 0.2)
        second = torch.full((1, 1, 4, 4), 0.8)
        probabilities = torch.cat((first, second), dim=0)

        masks = predict_masks(probabilities)

        self.assertEqual(masks[0].sum().item(), 0)
        self.assertEqual(masks[1].sum().item(), 16)

    def test_rectangular_probability_maps(self) -> None:
        probabilities = torch.full((2, 1, 4, 8), 0.75)
        masks = predict_masks(probabilities)

        self.assertEqual(masks.shape, (2, 1, 4, 8))
        self.assertEqual(masks.sum().item(), 64)

    # ---------------------------------------------------------
    # Invalid thresholds
    # ---------------------------------------------------------

    def test_negative_threshold_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            predict_masks(self.probabilities, threshold=-0.1)

    def test_threshold_above_one_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            predict_masks(self.probabilities, threshold=1.1)

    def test_nan_threshold_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            predict_masks(self.probabilities, threshold=float("nan"))

    def test_positive_infinite_threshold_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            predict_masks(self.probabilities, threshold=float("inf"))

    def test_negative_infinite_threshold_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            predict_masks(self.probabilities, threshold=float("-inf"))

    # ---------------------------------------------------------
    # Invalid probability maps
    # ---------------------------------------------------------

    def test_two_dimensional_probabilities_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            predict_masks(torch.zeros((4, 4)))

    def test_three_dimensional_probabilities_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            predict_masks(torch.zeros((1, 4, 4)))

    def test_five_dimensional_probabilities_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            predict_masks(torch.zeros((1, 1, 2, 4, 4)))

    def test_multiple_probability_channels_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            predict_masks(torch.zeros((2, 3, 4, 4)))

    def test_empty_batch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            predict_masks(torch.zeros((0, 1, 4, 4)))

    def test_empty_spatial_dimension_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            predict_masks(torch.zeros((1, 1, 0, 4)))

    def test_negative_probability_is_rejected(self) -> None:
        probabilities = self.probabilities.clone()
        probabilities[0, 0, 0, 0] = -0.01

        with self.assertRaises(ValueError):
            predict_masks(probabilities)

    def test_probability_above_one_is_rejected(self) -> None:
        probabilities = self.probabilities.clone()
        probabilities[0, 0, 0, 0] = 1.01

        with self.assertRaises(ValueError):
            predict_masks(probabilities)

    def test_nan_probability_is_rejected(self) -> None:
        probabilities = self.probabilities.clone()
        probabilities[0, 0, 0, 0] = float("nan")

        with self.assertRaises(ValueError):
            predict_masks(probabilities)

    def test_positive_infinite_probability_is_rejected(self) -> None:
        probabilities = self.probabilities.clone()
        probabilities[0, 0, 0, 0] = float("inf")

        with self.assertRaises(ValueError):
            predict_masks(probabilities)

    def test_negative_infinite_probability_is_rejected(self) -> None:
        probabilities = self.probabilities.clone()
        probabilities[0, 0, 0, 0] = float("-inf")

        with self.assertRaises(ValueError):
            predict_masks(probabilities)

class TestLoadTrainedModel(unittest.TestCase):
    """Test model reconstruction and checkpoint restoration."""

    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.root_dir = Path(self.temp_dir.name)
        self.checkpoint_path = self.root_dir / "best.pt"

        self.config = {
            "model": {
                "name": "unet",
                "in_channels": 3,
                "out_channels": 1,
                "base_channels": 4,
            },
            "data": {
                "image_size": [32, 32],
            },
            "training": {
                "threshold": 0.5,
            },
        }

        self.model = UNet(in_channels=3, out_channels=1, base_channels=4)
        self.model.eval()

        self.checkpoint = {
            "config": self.config,
            "model_state_dict": self.model.state_dict(),
            "epoch": 10,
        }

        torch.save(self.checkpoint, self.checkpoint_path)

    # ---------------------------------------------------------
    # Checkpoint loading and return structure
    # ---------------------------------------------------------

    def test_checkpoint_can_be_loaded(self) -> None:
        model, config = load_trained_model(self.checkpoint_path)

        self.assertIsNotNone(model)
        self.assertIsNotNone(config)

    def test_returned_model_is_nn_module(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path)

        self.assertIsInstance(model, nn.Module)

    def test_returned_model_is_unet(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path)

        self.assertIsInstance(model, UNet)

    def test_returned_config_is_dictionary(self) -> None:
        _, config = load_trained_model(self.checkpoint_path)

        self.assertIsInstance(config, dict)

    def test_returned_config_matches_saved_config(self) -> None:
        _, config = load_trained_model(self.checkpoint_path)

        self.assertEqual(config, self.config)

    def test_path_object_is_supported(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path)

        self.assertIsInstance(model, UNet)

    def test_string_path_is_supported(self) -> None:
        model, _ = load_trained_model(str(self.checkpoint_path))

        self.assertIsInstance(model, UNet)

    # ---------------------------------------------------------
    # Model architecture
    # ---------------------------------------------------------

    def test_parameter_count_matches_original_model(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path)

        original_count = sum(parameter.numel() for parameter in self.model.parameters())
        restored_count = sum(parameter.numel() for parameter in model.parameters())

        self.assertEqual(original_count, restored_count)

    def test_state_dict_keys_match_original_model(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path)

        self.assertEqual(set(model.state_dict()), set(self.model.state_dict()))

    def test_parameter_shapes_match_original_model(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path)

        original_parameters = dict(self.model.named_parameters())
        restored_parameters = dict(model.named_parameters())

        for name, parameter in original_parameters.items():
            with self.subTest(parameter=name):
                self.assertEqual(parameter.shape, restored_parameters[name].shape)

    def test_restored_model_produces_expected_output_shape(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path)
        images = torch.zeros((2, 3, 32, 32))

        with torch.inference_mode():
            logits = model(images)

        self.assertEqual(logits.shape, (2, 1, 32, 32))

    def test_nondefault_architecture_is_restored(self) -> None:
        config = {
            "model": {
                "name": "unet",
                "in_channels": 1,
                "out_channels": 1,
                "base_channels": 8,
            },
        }

        original_model = UNet(in_channels=1, out_channels=1, base_channels=8)

        checkpoint = {
            "config": config,
            "model_state_dict": original_model.state_dict(),
        }

        torch.save(checkpoint, self.checkpoint_path)

        restored_model, restored_config = load_trained_model(self.checkpoint_path)

        images = torch.zeros((1, 1, 32, 32))

        with torch.inference_mode():
            logits = restored_model(images)

        self.assertEqual(restored_config, config)
        self.assertEqual(logits.shape, (1, 1, 32, 32))

    # ---------------------------------------------------------
    # Parameter and buffer restoration
    # ---------------------------------------------------------

    def test_all_parameter_values_are_restored(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path)

        original_parameters = dict(self.model.named_parameters())
        restored_parameters = dict(model.named_parameters())

        for name, parameter in original_parameters.items():
            with self.subTest(parameter=name):
                torch.testing.assert_close(parameter, restored_parameters[name], rtol=0.0, atol=0.0)

    def test_all_buffer_values_are_restored(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path)

        original_buffers = dict(self.model.named_buffers())
        restored_buffers = dict(model.named_buffers())

        self.assertEqual(set(original_buffers), set(restored_buffers))

        for name, buffer in original_buffers.items():
            with self.subTest(buffer=name):
                torch.testing.assert_close(buffer, restored_buffers[name], rtol=0.0, atol=0.0)

    def test_modified_parameters_are_restored(self) -> None:
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.fill_(0.125)

        self.checkpoint["model_state_dict"] = self.model.state_dict()

        torch.save(self.checkpoint, self.checkpoint_path)

        model, _ = load_trained_model(self.checkpoint_path)

        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                torch.testing.assert_close(parameter, torch.full_like(parameter, 0.125))

    def test_batchnorm_running_mean_is_restored(self) -> None:
        with torch.no_grad():
            for module in self.model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.running_mean.fill_(0.75)

        self.checkpoint["model_state_dict"] = self.model.state_dict()

        torch.save(self.checkpoint, self.checkpoint_path)

        model, _ = load_trained_model(self.checkpoint_path)

        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                torch.testing.assert_close(module.running_mean, torch.full_like(module.running_mean, 0.75))

    def test_batchnorm_running_variance_is_restored(self) -> None:
        with torch.no_grad():
            for module in self.model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.running_var.fill_(2.5)

        self.checkpoint["model_state_dict"] = self.model.state_dict()

        torch.save(self.checkpoint, self.checkpoint_path)

        model, _ = load_trained_model(self.checkpoint_path)

        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                torch.testing.assert_close(module.running_var, torch.full_like(module.running_var, 2.5))

    def test_batchnorm_batch_counter_is_restored(self) -> None:
        with torch.no_grad():
            for module in self.model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.num_batches_tracked.fill_(25)

        self.checkpoint["model_state_dict"] = self.model.state_dict()

        torch.save(self.checkpoint, self.checkpoint_path)

        model, _ = load_trained_model(self.checkpoint_path)

        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                self.assertEqual(module.num_batches_tracked.item(), 25)

    # ---------------------------------------------------------
    # Device placement and evaluation mode
    # ---------------------------------------------------------

    def test_default_device_is_cpu(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path)

        for parameter in model.parameters():
            self.assertEqual(parameter.device.type, "cpu")

    def test_explicit_cpu_string_is_supported(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path, device="cpu")

        self.assertEqual(next(model.parameters()).device.type, "cpu")

    def test_torch_device_object_is_supported(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path, device=torch.device("cpu"))

        self.assertEqual(next(model.parameters()).device.type, "cpu")

    def test_all_buffers_are_on_requested_device(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path, device="cpu")

        for buffer in model.buffers():
            self.assertEqual(buffer.device.type, "cpu")

    def test_model_is_in_evaluation_mode(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path)

        self.assertFalse(model.training)

    def test_all_submodules_are_in_evaluation_mode(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path)

        for module in model.modules():
            self.assertFalse(module.training)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available.")
    def test_model_can_be_loaded_on_cuda(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path, device="cuda")

        for parameter in model.parameters():
            self.assertEqual(parameter.device.type, "cuda")

        for buffer in model.buffers():
            self.assertEqual(buffer.device.type, "cuda")

    # ---------------------------------------------------------
    # Prediction reproducibility
    # ---------------------------------------------------------

    def test_restored_logits_match_original_logits(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path)

        generator = torch.Generator().manual_seed(42)
        images = torch.rand((2, 3, 32, 32), generator=generator)

        with torch.inference_mode():
            original_logits = self.model(images)
            restored_logits = model(images)

        torch.testing.assert_close(original_logits, restored_logits)

    def test_restored_probabilities_match_original_probabilities(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path)

        generator = torch.Generator().manual_seed(42)
        images = torch.rand((1, 3, 32, 32), generator=generator)

        original_probabilities = predict_probabilities(self.model, images)
        restored_probabilities = predict_probabilities(model, images)

        torch.testing.assert_close(original_probabilities, restored_probabilities)

    def test_restored_masks_match_original_masks(self) -> None:
        model, _ = load_trained_model(self.checkpoint_path)

        generator = torch.Generator().manual_seed(42)
        images = torch.rand((1, 3, 32, 32), generator=generator)

        original_masks = predict_masks(predict_probabilities(self.model, images))
        restored_masks = predict_masks(predict_probabilities(model, images))

        torch.testing.assert_close(original_masks, restored_masks)

    def test_repeated_loading_produces_independent_models(self) -> None:
        first_model, _ = load_trained_model(self.checkpoint_path)
        second_model, _ = load_trained_model(self.checkpoint_path)

        self.assertIsNot(first_model, second_model)

        first_parameter = next(first_model.parameters())
        second_parameter = next(second_model.parameters())

        self.assertNotEqual(first_parameter.data_ptr(), second_parameter.data_ptr())

    # ---------------------------------------------------------
    # Invalid checkpoints
    # ---------------------------------------------------------

    def test_missing_checkpoint_is_rejected(self) -> None:
        missing_path = self.root_dir / "missing.pt"

        with self.assertRaises(FileNotFoundError):
            load_trained_model(missing_path)

    def test_unsupported_architecture_is_rejected(self) -> None:
        self.config["model"]["name"] = "unknown_model"

        torch.save(self.checkpoint, self.checkpoint_path)

        with self.assertRaises(ValueError):
            load_trained_model(self.checkpoint_path)

    def test_missing_config_is_rejected(self) -> None:
        del self.checkpoint["config"]

        torch.save(self.checkpoint, self.checkpoint_path)

        with self.assertRaises(KeyError):
            load_trained_model(self.checkpoint_path)

    def test_missing_model_config_is_rejected(self) -> None:
        del self.config["model"]

        torch.save(self.checkpoint, self.checkpoint_path)

        with self.assertRaises(KeyError):
            load_trained_model(self.checkpoint_path)

    def test_missing_model_state_dict_is_rejected(self) -> None:
        del self.checkpoint["model_state_dict"]

        torch.save(self.checkpoint, self.checkpoint_path)

        with self.assertRaises(KeyError):
            load_trained_model(self.checkpoint_path)

    def test_missing_state_dict_parameter_is_rejected(self) -> None:
        state_dict = self.checkpoint["model_state_dict"]
        parameter_name = next(iter(dict(self.model.named_parameters())))

        del state_dict[parameter_name]

        torch.save(self.checkpoint, self.checkpoint_path)

        with self.assertRaises(RuntimeError):
            load_trained_model(self.checkpoint_path)

    def test_unexpected_state_dict_parameter_is_rejected(self) -> None:
        self.checkpoint["model_state_dict"]["unexpected.weight"] = torch.zeros(1)

        torch.save(self.checkpoint, self.checkpoint_path)

        with self.assertRaises(RuntimeError):
            load_trained_model(self.checkpoint_path)

    def test_incompatible_parameter_shape_is_rejected(self) -> None:
        state_dict = self.checkpoint["model_state_dict"]
        parameter_name = next(iter(dict(self.model.named_parameters())))

        state_dict[parameter_name] = torch.zeros((1,))

        torch.save(self.checkpoint, self.checkpoint_path)

        with self.assertRaises(RuntimeError):
            load_trained_model(self.checkpoint_path)

    def test_incompatible_architecture_config_is_rejected(self) -> None:
        self.config["model"]["base_channels"] = 8

        torch.save(self.checkpoint, self.checkpoint_path)

        with self.assertRaises(RuntimeError):
            load_trained_model(self.checkpoint_path)

class TestEvaluateModel(unittest.TestCase):
    """Test complete dataset evaluation and metric aggregation."""

    def setUp(self) -> None:
        self.target = torch.tensor(
            [[[1, 1], [0, 0]]],
            dtype=torch.float32,
        )

        self.perfect_logits = torch.tensor(
            [[10.0, 10.0], [-10.0, -10.0]],
        )

        self.partial_logits = torch.tensor(
            [[10.0, -10.0], [-10.0, -10.0]],
        )

        self.inverse_logits = torch.tensor(
            [[-10.0, -10.0], [10.0, 10.0]],
        )

        self.model = IdentityLogitModel()

        self.dataset = [
            self.make_sample("image_001", self.perfect_logits),
            self.make_sample("image_002", self.partial_logits),
            self.make_sample("image_003", self.inverse_logits),
        ]

    def make_sample(
        self,
        image_id: str,
        logits: torch.Tensor,
        target: torch.Tensor | None = None,
    ) -> dict:
        """Create a synthetic segmentation sample with controlled logits."""
        if target is None:
            target = self.target

        image = torch.zeros((3, *logits.shape), dtype=torch.float32)
        image[0] = logits

        return {
            "image_id": image_id,
            "image": image,
            "mask": target.clone(),
        }

    def evaluate(
        self,
        model: nn.Module | None = None,
        dataset: list | None = None,
        threshold: float = 0.5,
        warmup_iterations: int = 0,
    ) -> tuple[pd.DataFrame, dict]:
        """Evaluate synthetic samples using configurable parameters."""
        if model is None:
            model = self.model

        if dataset is None:
            dataset = self.dataset

        return evaluate_model(
            model=model,
            dataset=dataset,
            threshold=threshold,
            warmup_iterations=warmup_iterations,
        )

    # ---------------------------------------------------------
    # Output structure
    # ---------------------------------------------------------

    def test_returns_tuple(self) -> None:
        output = self.evaluate()

        self.assertIsInstance(output, tuple)
        self.assertEqual(len(output), 2)

    def test_per_image_results_are_dataframe(self) -> None:
        results, _ = self.evaluate()

        self.assertIsInstance(results, pd.DataFrame)

    def test_summary_is_dictionary(self) -> None:
        _, summary = self.evaluate()

        self.assertIsInstance(summary, dict)

    def test_all_images_are_evaluated(self) -> None:
        results, _ = self.evaluate()

        self.assertEqual(len(results), len(self.dataset))

    def test_summary_image_count(self) -> None:
        _, summary = self.evaluate()

        self.assertEqual(summary["num_images"], 3)

    def test_image_ids_are_preserved(self) -> None:
        results, _ = self.evaluate()

        self.assertEqual(
            results["image_id"].tolist(),
            ["image_001", "image_002", "image_003"],
        )

    def test_image_ids_are_unique(self) -> None:
        results, _ = self.evaluate()

        self.assertTrue(results["image_id"].is_unique)

    def test_required_columns_are_present(self) -> None:
        results, _ = self.evaluate()

        required_columns = {
            "image_id",
            "height",
            "width",
            "target_positive_ratio",
            "prediction_positive_ratio",
            "tp",
            "tn",
            "fp",
            "fn",
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "balanced_accuracy",
            "dice",
            "iou",
            "inference_time_ms",
        }

        self.assertTrue(required_columns.issubset(results.columns))

    def test_image_dimensions_are_correct(self) -> None:
        results, _ = self.evaluate()

        self.assertTrue((results["height"] == 2).all())
        self.assertTrue((results["width"] == 2).all())

    def test_single_image_dataset(self) -> None:
        results, summary = self.evaluate(dataset=self.dataset[:1])

        self.assertEqual(len(results), 1)
        self.assertEqual(summary["num_images"], 1)

    def test_no_missing_values(self) -> None:
        results, _ = self.evaluate()

        self.assertFalse(results.isna().any().any())

    def test_numerical_values_are_finite(self) -> None:
        results, _ = self.evaluate()

        numerical_values = results.select_dtypes(include=[np.number])

        self.assertTrue(np.isfinite(numerical_values.to_numpy()).all())

    # ---------------------------------------------------------
    # Confusion counts
    # ---------------------------------------------------------

    def test_perfect_prediction_counts(self) -> None:
        results, _ = self.evaluate()

        row = results.iloc[0]

        self.assertEqual(row["tp"], 2)
        self.assertEqual(row["tn"], 2)
        self.assertEqual(row["fp"], 0)
        self.assertEqual(row["fn"], 0)

    def test_partial_prediction_counts(self) -> None:
        results, _ = self.evaluate()

        row = results.iloc[1]

        self.assertEqual(row["tp"], 1)
        self.assertEqual(row["tn"], 2)
        self.assertEqual(row["fp"], 0)
        self.assertEqual(row["fn"], 1)

    def test_inverse_prediction_counts(self) -> None:
        results, _ = self.evaluate()

        row = results.iloc[2]

        self.assertEqual(row["tp"], 0)
        self.assertEqual(row["tn"], 0)
        self.assertEqual(row["fp"], 2)
        self.assertEqual(row["fn"], 2)

    def test_all_pixels_are_counted(self) -> None:
        results, _ = self.evaluate()

        pixel_counts = results[["tp", "tn", "fp", "fn"]].sum(axis=1)
        expected_counts = results["height"] * results["width"]

        np.testing.assert_array_equal(pixel_counts, expected_counts)

    # ---------------------------------------------------------
    # Individual segmentation metrics
    # ---------------------------------------------------------

    def test_perfect_prediction_metrics(self) -> None:
        results, _ = self.evaluate()

        row = results.iloc[0]

        for metric in [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "balanced_accuracy",
            "dice",
            "iou",
        ]:
            with self.subTest(metric=metric):
                self.assertAlmostEqual(row[metric], 1.0)

    def test_partial_prediction_dice(self) -> None:
        results, _ = self.evaluate()

        self.assertAlmostEqual(results.iloc[1]["dice"], 2.0 / 3.0)

    def test_partial_prediction_iou(self) -> None:
        results, _ = self.evaluate()

        self.assertAlmostEqual(results.iloc[1]["iou"], 0.5)

    def test_partial_prediction_precision(self) -> None:
        results, _ = self.evaluate()

        self.assertAlmostEqual(results.iloc[1]["precision"], 1.0)

    def test_partial_prediction_recall(self) -> None:
        results, _ = self.evaluate()

        self.assertAlmostEqual(results.iloc[1]["recall"], 0.5)

    def test_partial_prediction_accuracy(self) -> None:
        results, _ = self.evaluate()

        self.assertAlmostEqual(results.iloc[1]["accuracy"], 0.75)

    def test_partial_prediction_balanced_accuracy(self) -> None:
        results, _ = self.evaluate()

        self.assertAlmostEqual(results.iloc[1]["balanced_accuracy"], 0.75)

    def test_inverse_prediction_metrics(self) -> None:
        results, _ = self.evaluate()

        row = results.iloc[2]

        for metric in [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "balanced_accuracy",
            "dice",
            "iou",
        ]:
            with self.subTest(metric=metric):
                self.assertAlmostEqual(row[metric], 0.0)

    def test_metrics_are_bounded(self) -> None:
        results, _ = self.evaluate()

        metric_columns = [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "balanced_accuracy",
            "dice",
            "iou",
        ]

        metrics = results[metric_columns]

        self.assertTrue((metrics >= 0.0).all().all())
        self.assertTrue((metrics <= 1.0).all().all())

    # ---------------------------------------------------------
    # Positive pixel ratios
    # ---------------------------------------------------------

    def test_target_positive_ratios(self) -> None:
        results, _ = self.evaluate()

        np.testing.assert_allclose(
            results["target_positive_ratio"],
            [0.5, 0.5, 0.5],
        )

    def test_prediction_positive_ratios(self) -> None:
        results, _ = self.evaluate()

        np.testing.assert_allclose(
            results["prediction_positive_ratio"],
            [0.5, 0.25, 0.5],
        )

    # ---------------------------------------------------------
    # Aggregated segmentation metrics
    # ---------------------------------------------------------

    def test_macro_dice(self) -> None:
        _, summary = self.evaluate()

        expected = (1.0 + 2.0 / 3.0 + 0.0) / 3.0

        self.assertAlmostEqual(summary["macro_dice"], expected)

    def test_macro_iou(self) -> None:
        _, summary = self.evaluate()

        self.assertAlmostEqual(summary["macro_iou"], 0.5)

    def test_macro_precision(self) -> None:
        _, summary = self.evaluate()

        self.assertAlmostEqual(summary["macro_precision"], 2.0 / 3.0)

    def test_macro_recall(self) -> None:
        _, summary = self.evaluate()

        self.assertAlmostEqual(summary["macro_recall"], 0.5)

    def test_macro_accuracy(self) -> None:
        _, summary = self.evaluate()

        expected = (1.0 + 0.75 + 0.0) / 3.0

        self.assertAlmostEqual(summary["macro_accuracy"], expected)

    def test_micro_dice(self) -> None:
        _, summary = self.evaluate()

        expected = 6.0 / 11.0

        self.assertAlmostEqual(summary["micro_dice"], expected)

    def test_micro_iou(self) -> None:
        _, summary = self.evaluate()

        self.assertAlmostEqual(summary["micro_iou"], 3.0 / 8.0)

    def test_micro_dice_iou_relationship(self) -> None:
        _, summary = self.evaluate()

        dice = summary["micro_dice"]
        expected_iou = dice / (2.0 - dice)

        self.assertAlmostEqual(summary["micro_iou"], expected_iou)

    def test_macro_dice_matches_individual_mean(self) -> None:
        results, summary = self.evaluate()

        self.assertAlmostEqual(summary["macro_dice"], results["dice"].mean())

    # ---------------------------------------------------------
    # Threshold handling
    # ---------------------------------------------------------

    def test_threshold_changes_predictions(self) -> None:
        model = ConstantLogitModel(logit=0.0)

        low_results, _ = self.evaluate(model=model, threshold=0.4)
        high_results, _ = self.evaluate(model=model, threshold=0.6)

        self.assertTrue((low_results["prediction_positive_ratio"] == 1.0).all())
        self.assertTrue((high_results["prediction_positive_ratio"] == 0.0).all())

    def test_threshold_zero(self) -> None:
        results, _ = self.evaluate(threshold=0.0)

        self.assertTrue((results["prediction_positive_ratio"] == 1.0).all())

    def test_threshold_one(self) -> None:
        results, _ = self.evaluate(threshold=1.0)

        self.assertTrue((results["prediction_positive_ratio"] == 0.0).all())

    # ---------------------------------------------------------
    # Warmup and inference conditions
    # ---------------------------------------------------------

    def test_no_warmup_forward_calls(self) -> None:
        self.evaluate(warmup_iterations=0)

        self.assertEqual(self.model.forward_calls, 3)

    def test_warmup_forward_calls(self) -> None:
        self.evaluate(warmup_iterations=5)

        self.assertEqual(self.model.forward_calls, 8)

    def test_warmup_does_not_add_result_rows(self) -> None:
        results, summary = self.evaluate(warmup_iterations=5)

        self.assertEqual(len(results), 3)
        self.assertEqual(summary["num_images"], 3)

    def test_warmup_does_not_change_metrics(self) -> None:
        results_without, _ = self.evaluate(warmup_iterations=0)
        results_with, _ = self.evaluate(warmup_iterations=3)

        results_without = results_without.drop(columns=["inference_time_ms"])
        results_with = results_with.drop(columns=["inference_time_ms"])

        pd.testing.assert_frame_equal(results_without, results_with)

    def test_model_is_in_evaluation_mode(self) -> None:
        model = ConstantLogitModel()
        model.train()

        self.evaluate(model=model)

        self.assertFalse(model.training)
        self.assertFalse(model.last_training_mode)

    def test_gradients_are_disabled(self) -> None:
        model = ConstantLogitModel()

        self.evaluate(model=model)

        self.assertFalse(model.last_grad_enabled)

    def test_inference_mode_is_enabled(self) -> None:
        model = ConstantLogitModel()

        self.evaluate(model=model)

        self.assertTrue(model.last_inference_mode)

    def test_model_parameters_remain_unchanged(self) -> None:
        initial_parameters = [
            parameter.detach().clone()
            for parameter in self.model.parameters()
        ]

        self.evaluate()

        for initial, current in zip(initial_parameters, self.model.parameters()):
            torch.testing.assert_close(initial, current.detach())

    def test_model_parameters_have_no_gradients(self) -> None:
        self.evaluate()

        for parameter in self.model.parameters():
            self.assertIsNone(parameter.grad)

    # ---------------------------------------------------------
    # Inference timing
    # ---------------------------------------------------------

    def test_inference_times_are_nonnegative(self) -> None:
        results, _ = self.evaluate()

        self.assertTrue((results["inference_time_ms"] >= 0.0).all())

    def test_inference_times_are_finite(self) -> None:
        results, _ = self.evaluate()

        self.assertTrue(np.isfinite(results["inference_time_ms"]).all())

    def test_mean_inference_time(self) -> None:
        results, summary = self.evaluate()

        self.assertAlmostEqual(
            summary["mean_inference_time_ms"],
            results["inference_time_ms"].mean(),
        )

    def test_median_inference_time(self) -> None:
        results, summary = self.evaluate()

        self.assertAlmostEqual(
            summary["median_inference_time_ms"],
            results["inference_time_ms"].median(),
        )

    def test_inference_time_conversion_to_milliseconds(self) -> None:
        with patch(
            "src.evaluation.inference.perf_counter",
            side_effect=[0.0, 0.01, 1.0, 1.02, 2.0, 2.03],
        ):
            results, summary = self.evaluate(warmup_iterations=3)

        np.testing.assert_allclose(
            results["inference_time_ms"],
            [10.0, 20.0, 30.0],
        )

        self.assertAlmostEqual(summary["mean_inference_time_ms"], 20.0)
        self.assertAlmostEqual(summary["median_inference_time_ms"], 20.0)

    # ---------------------------------------------------------
    # Invalid evaluation parameters
    # ---------------------------------------------------------

    def test_empty_dataset_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.evaluate(dataset=[])

    def test_negative_threshold_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.evaluate(threshold=-0.1)

    def test_threshold_above_one_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.evaluate(threshold=1.1)

    def test_nan_threshold_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.evaluate(threshold=float("nan"))

    def test_infinite_threshold_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.evaluate(threshold=float("inf"))

    def test_negative_warmup_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.evaluate(warmup_iterations=-1)

    def test_fractional_warmup_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.evaluate(warmup_iterations=1.5)

    def test_string_warmup_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.evaluate(warmup_iterations="3")

    def test_none_warmup_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.evaluate(warmup_iterations=None)