
"""Unit tests for binary segmentation loss functions."""

import math
import unittest

import torch
from torch import nn

from src.training.losses import SoftDiceLoss, BCEDiceLoss


class TestSoftDiceLoss(unittest.TestCase):
    """Validate the numerical and structural properties of soft Dice loss."""

    def setUp(self) -> None:
        """Create deterministic binary segmentation tensors."""
        self.probabilities = torch.tensor([[[[0.9, 0.2], [0.4, 0.1]]]])
        self.target = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
        self.logits = torch.logit(self.probabilities)
        self.criterion = SoftDiceLoss()

    def test_default_epsilon(self) -> None:
        self.assertEqual(self.criterion.epsilon, 1e-6)

    def test_custom_epsilon(self) -> None:
        criterion = SoftDiceLoss(epsilon=1e-4)
        self.assertEqual(criterion.epsilon, 1e-4)

    def test_invalid_epsilon(self) -> None:
        for epsilon in [0, -1, float("inf"), float("-inf"), float("nan"), True, "invalid", None]:
            with self.subTest(epsilon=epsilon):
                with self.assertRaises(ValueError):
                    SoftDiceLoss(epsilon=epsilon)

    def test_scalar_output(self) -> None:
        loss = self.criterion(self.logits, self.target)
        self.assertEqual(loss.ndim, 0)

    def test_manual_calculation(self) -> None:
        epsilon = self.criterion.epsilon
        expected = 1.0 - (2.0 * 1.3 + epsilon) / (1.6 + 2.0 + epsilon)
        actual = self.criterion(self.logits, self.target)
        self.assertAlmostEqual(actual.item(), expected, places=6)

    def test_custom_epsilon_calculation(self) -> None:
        epsilon = 0.1
        criterion = SoftDiceLoss(epsilon=epsilon)
        expected = 1.0 - (2.0 * 1.3 + epsilon) / (1.6 + 2.0 + epsilon)
        self.assertAlmostEqual(criterion(self.logits, self.target).item(), expected, places=6)

    def test_perfect_prediction(self) -> None:
        logits = torch.where(self.target == 1, 100.0, -100.0)
        loss = self.criterion(logits, self.target)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_completely_wrong_prediction(self) -> None:
        logits = torch.where(self.target == 1, -100.0, 100.0)
        loss = self.criterion(logits, self.target)
        self.assertAlmostEqual(loss.item(), 1.0, places=6)

    def test_empty_target_and_empty_prediction(self) -> None:
        target = torch.zeros_like(self.target)
        logits = torch.full_like(target, -100.0)
        loss = self.criterion(logits, target)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_empty_target_and_full_prediction(self) -> None:
        target = torch.zeros_like(self.target)
        logits = torch.full_like(target, 100.0)
        loss = self.criterion(logits, target)
        self.assertAlmostEqual(loss.item(), 1.0, places=6)

    def test_full_target_and_empty_prediction(self) -> None:
        target = torch.ones_like(self.target)
        logits = torch.full_like(target, -100.0)
        loss = self.criterion(logits, target)
        self.assertAlmostEqual(loss.item(), 1.0, places=6)

    def test_full_target_and_full_prediction(self) -> None:
        target = torch.ones_like(self.target)
        logits = torch.full_like(target, 100.0)
        loss = self.criterion(logits, target)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_zero_logits(self) -> None:
        logits = torch.zeros_like(self.target)
        epsilon = self.criterion.epsilon
        expected = 1.0 - (2.0 + epsilon) / (4.0 + epsilon)
        self.assertAlmostEqual(self.criterion(logits, self.target).item(), expected, places=6)

    def test_loss_range(self) -> None:
        generator = torch.Generator().manual_seed(42)
        logits = torch.randn(4, 1, 16, 16, generator=generator)
        target = torch.randint(0, 2, logits.shape, generator=generator).float()
        loss = self.criterion(logits, target)
        self.assertGreaterEqual(loss.item(), 0.0)
        self.assertLessEqual(loss.item(), 1.0)

    def test_better_prediction_has_lower_loss(self) -> None:
        good_logits = torch.where(self.target == 1, 3.0, -3.0)
        bad_logits = torch.where(self.target == 1, -3.0, 3.0)
        good_loss = self.criterion(good_logits, self.target)
        bad_loss = self.criterion(bad_logits, self.target)
        self.assertLess(good_loss.item(), bad_loss.item())

    def test_image_wise_batch_reduction(self) -> None:
        probabilities = torch.tensor([
            [[[0.9, 0.1], [0.1, 0.1]]],
            [[[0.6, 0.6], [0.6, 0.6]]]
        ])

        target = torch.tensor([
            [[[1.0, 0.0], [0.0, 0.0]]],
            [[[1.0, 1.0], [1.0, 1.0]]]
        ])

        logits = torch.logit(probabilities)
        first_loss = self.criterion(logits[0:1], target[0:1])
        second_loss = self.criterion(logits[1:2], target[1:2])
        expected = (first_loss + second_loss) / 2.0
        actual = self.criterion(logits, target)

        torch.testing.assert_close(actual, expected)

    def test_image_wise_dice_differs_from_global_dice(self) -> None:
        probabilities = torch.tensor([
            [[[0.9, 0.1], [0.1, 0.1]]],
            [[[0.6, 0.6], [0.6, 0.6]]]
        ])

        target = torch.tensor([
            [[[1.0, 0.0], [0.0, 0.0]]],
            [[[1.0, 1.0], [1.0, 1.0]]]
        ])

        epsilon = self.criterion.epsilon
        intersection = (probabilities * target).sum()
        global_dice = (2.0 * intersection + epsilon) / (probabilities.sum() + target.sum() + epsilon)
        global_loss = 1.0 - global_dice
        image_wise_loss = self.criterion(torch.logit(probabilities), target)

        self.assertGreater(abs(global_loss.item() - image_wise_loss.item()), 1e-4)

    def test_batch_duplication_invariance(self) -> None:
        logits = self.logits.repeat(4, 1, 1, 1)
        target = self.target.repeat(4, 1, 1, 1)
        expected = self.criterion(self.logits, self.target)
        actual = self.criterion(logits, target)
        torch.testing.assert_close(actual, expected)

    def test_rectangular_images(self) -> None:
        logits = torch.zeros(2, 1, 16, 32)
        target = torch.ones_like(logits)
        loss = self.criterion(logits, target)
        self.assertTrue(torch.isfinite(loss).item())

    def test_non_contiguous_inputs(self) -> None:
        logits = self.logits.transpose(2, 3)
        target = self.target.transpose(2, 3)
        expected = self.criterion(self.logits, self.target)
        actual = self.criterion(logits, target)
        torch.testing.assert_close(actual, expected)

    def test_backward(self) -> None:
        logits = self.logits.clone().requires_grad_(True)
        loss = self.criterion(logits, self.target)
        loss.backward()

        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all().item())
        self.assertGreater(logits.grad.abs().sum().item(), 0.0)

    def test_gradient_signs(self) -> None:
        logits = self.logits.clone().requires_grad_(True)
        self.criterion(logits, self.target).backward()

        positive_gradients = logits.grad[self.target == 1]
        negative_gradients = logits.grad[self.target == 0]

        self.assertTrue((positive_gradients < 0).all().item())
        self.assertTrue((negative_gradients > 0).all().item())

    def test_gradient_check(self) -> None:
        logits = self.logits.double().requires_grad_(True)
        target = self.target.double()
        self.assertTrue(torch.autograd.gradcheck(self.criterion, (logits, target)))

    def test_extreme_logits(self) -> None:
        logits = torch.tensor([[[[-1000.0, 1000.0], [1000.0, -1000.0]]]], requires_grad=True)
        loss = self.criterion(logits, self.target)
        loss.backward()

        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_float64_precision(self) -> None:
        loss = self.criterion(self.logits.double(), self.target.double())
        self.assertEqual(loss.dtype, torch.float64)

    def test_low_precision_inputs(self) -> None:
        for dtype in [torch.float16, torch.bfloat16]:
            with self.subTest(dtype=dtype):
                logits = self.logits.to(dtype).requires_grad_(True)
                target = self.target.to(dtype)
                loss = self.criterion(logits, target)
                loss.backward()

                self.assertEqual(loss.dtype, torch.float32)
                self.assertTrue(torch.isfinite(loss).item())
                self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_large_float16_image(self) -> None:
        logits = torch.full((1, 1, 256, 256), 10.0, dtype=torch.float16, requires_grad=True)
        target = torch.ones_like(logits)
        loss = self.criterion(logits, target)
        loss.backward()

        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.isfinite(logits.grad).all().item())
        self.assertLess(loss.item(), 1e-3)

    def test_mixed_input_dtypes(self) -> None:
        loss = self.criterion(self.logits.half(), self.target.float())
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss).item())

    def test_non_tensor_inputs(self) -> None:
        with self.assertRaises(TypeError):
            self.criterion([1, 2], self.target)

        with self.assertRaises(TypeError):
            self.criterion(self.logits, [0, 1])

    def test_invalid_dimensions(self) -> None:
        for shape in [(4,), (2, 2), (1, 2, 2), (1, 1, 1, 2, 2)]:
            with self.subTest(shape=shape):
                logits = torch.zeros(shape)
                target = torch.zeros_like(logits)

                with self.assertRaises(ValueError):
                    self.criterion(logits, target)

    def test_mismatched_shapes(self) -> None:
        with self.assertRaises(ValueError):
            self.criterion(self.logits, torch.zeros(1, 1, 4, 4))

    def test_invalid_channel_count(self) -> None:
        logits = torch.zeros(2, 3, 8, 8)
        target = torch.zeros_like(logits)

        with self.assertRaises(ValueError):
            self.criterion(logits, target)

    def test_empty_tensors(self) -> None:
        for shape in [(0, 1, 8, 8), (1, 1, 0, 8), (1, 1, 8, 0)]:
            with self.subTest(shape=shape):
                logits = torch.zeros(shape)
                target = torch.zeros_like(logits)

                with self.assertRaises(ValueError):
                    self.criterion(logits, target)

    def test_integer_inputs(self) -> None:
        with self.assertRaises(TypeError):
            self.criterion(self.logits.long(), self.target)

        with self.assertRaises(TypeError):
            self.criterion(self.logits, self.target.long())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_device_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            self.criterion(self.logits.cuda(), self.target)


class TestBCEDiceLoss(unittest.TestCase):
    """Validate the weighted combination of BCE and soft Dice losses."""

    def setUp(self) -> None:
        """Create deterministic inputs and reference loss functions."""
        self.probabilities = torch.tensor([[[[0.9, 0.2], [0.4, 0.1]]]])
        self.target = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
        self.logits = torch.logit(self.probabilities)
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss()
        self.criterion = BCEDiceLoss()

    def test_default_alpha(self) -> None:
        self.assertEqual(self.criterion.alpha, 0.5)

    def test_invalid_alpha(self) -> None:
        for alpha in [-0.1, 1.1, float("inf"), float("-inf"), float("nan"), True, "invalid", None]:
            with self.subTest(alpha=alpha):
                with self.assertRaises(ValueError):
                    BCEDiceLoss(alpha=alpha)

    def test_invalid_epsilon(self) -> None:
        with self.assertRaises(ValueError):
            BCEDiceLoss(epsilon=0.0)

    def test_scalar_output(self) -> None:
        loss = self.criterion(self.logits, self.target)
        self.assertEqual(loss.ndim, 0)

    def test_manual_calculation(self) -> None:
        expected_bce = -(math.log(0.9) + math.log(0.8) + math.log(0.4) + math.log(0.9)) / 4.0
        expected_dice = 1.0 - (2.0 * 1.3 + 1e-6) / (1.6 + 2.0 + 1e-6)
        expected = 0.5 * expected_bce + 0.5 * expected_dice

        self.assertAlmostEqual(self.criterion(self.logits, self.target).item(), expected, places=6)

    def test_alpha_zero(self) -> None:
        actual = BCEDiceLoss(alpha=0.0)(self.logits, self.target)
        expected = self.dice(self.logits, self.target)
        torch.testing.assert_close(actual, expected)

    def test_alpha_one(self) -> None:
        actual = BCEDiceLoss(alpha=1.0)(self.logits, self.target)
        expected = self.bce(self.logits, self.target)
        torch.testing.assert_close(actual, expected)

    def test_custom_alpha(self) -> None:
        bce_loss = self.bce(self.logits, self.target)
        dice_loss = self.dice(self.logits, self.target)

        for alpha in [0.1, 0.25, 0.5, 0.75, 0.9]:
            with self.subTest(alpha=alpha):
                expected = alpha * bce_loss + (1.0 - alpha) * dice_loss
                actual = BCEDiceLoss(alpha=alpha)(self.logits, self.target)
                torch.testing.assert_close(actual, expected)

    def test_custom_epsilon(self) -> None:
        criterion = BCEDiceLoss(alpha=0.5, epsilon=0.1)
        expected = 0.5 * self.bce(self.logits, self.target) + 0.5 * SoftDiceLoss(epsilon=0.1)(self.logits, self.target)
        torch.testing.assert_close(criterion(self.logits, self.target), expected)

    def test_perfect_prediction(self) -> None:
        logits = torch.where(self.target == 1, 100.0, -100.0)
        loss = self.criterion(logits, self.target)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_better_prediction_has_lower_loss(self) -> None:
        good_logits = torch.where(self.target == 1, 3.0, -3.0)
        bad_logits = torch.where(self.target == 1, -3.0, 3.0)
        self.assertLess(self.criterion(good_logits, self.target).item(), self.criterion(bad_logits, self.target).item())

    def test_non_negative_loss(self) -> None:
        loss = self.criterion(self.logits, self.target)
        self.assertGreaterEqual(loss.item(), 0.0)

    def test_loss_can_exceed_one(self) -> None:
        logits = torch.where(self.target == 1, -10.0, 10.0)
        loss = self.criterion(logits, self.target)
        self.assertGreater(loss.item(), 1.0)

    def test_backward(self) -> None:
        logits = self.logits.clone().requires_grad_(True)
        loss = self.criterion(logits, self.target)
        loss.backward()

        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all().item())
        self.assertGreater(logits.grad.abs().sum().item(), 0.0)

    def test_gradient_signs(self) -> None:
        logits = self.logits.clone().requires_grad_(True)
        self.criterion(logits, self.target).backward()

        self.assertTrue((logits.grad[self.target == 1] < 0).all().item())
        self.assertTrue((logits.grad[self.target == 0] > 0).all().item())

    def test_weighted_gradient(self) -> None:
        alpha = 0.3
        logits = self.logits.clone().requires_grad_(True)

        bce_gradient = torch.autograd.grad(self.bce(logits, self.target), logits)[0]
        dice_gradient = torch.autograd.grad(self.dice(logits, self.target), logits)[0]

        expected = alpha * bce_gradient + (1.0 - alpha) * dice_gradient
        actual = torch.autograd.grad(BCEDiceLoss(alpha=alpha)(logits, self.target), logits)[0]

        torch.testing.assert_close(actual, expected)

    def test_gradient_check(self) -> None:
        logits = self.logits.double().requires_grad_(True)
        target = self.target.double()
        self.assertTrue(torch.autograd.gradcheck(self.criterion, (logits, target)))

    def test_extreme_logits(self) -> None:
        logits = torch.tensor([[[[-1000.0, 1000.0], [1000.0, -1000.0]]]], requires_grad=True)
        loss = self.criterion(logits, self.target)
        loss.backward()

        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_empty_target(self) -> None:
        target = torch.zeros_like(self.target)
        loss = self.criterion(self.logits, target)
        self.assertTrue(torch.isfinite(loss).item())

    def test_full_target(self) -> None:
        target = torch.ones_like(self.target)
        loss = self.criterion(self.logits, target)
        self.assertTrue(torch.isfinite(loss).item())

    def test_batch_duplication_invariance(self) -> None:
        logits = self.logits.repeat(4, 1, 1, 1)
        target = self.target.repeat(4, 1, 1, 1)
        expected = self.criterion(self.logits, self.target)
        actual = self.criterion(logits, target)
        torch.testing.assert_close(actual, expected)

    def test_float64_precision(self) -> None:
        loss = self.criterion(self.logits.double(), self.target.double())
        self.assertEqual(loss.dtype, torch.float64)

    def test_invalid_inputs(self) -> None:
        for alpha in [0.0, 0.5, 1.0]:
            with self.subTest(alpha=alpha):
                criterion = BCEDiceLoss(alpha=alpha)

                with self.assertRaises(ValueError):
                    criterion(self.logits, torch.zeros(1, 1, 8, 8))

                with self.assertRaises(TypeError):
                    criterion(self.logits, self.target.long())


if __name__ == "__main__":
    unittest.main()
