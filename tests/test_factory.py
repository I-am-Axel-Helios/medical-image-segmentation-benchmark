import copy
import unittest
from unittest.mock import patch

import torch

from src.models.unet import UNet
from src.models.deeplabv3plus import DeepLabV3Plus
from src.models.factory import SUPPORTED_MODELS, build_model


class TestModelFactory(unittest.TestCase):
    """Test segmentation model construction and configuration handling."""

    def setUp(self) -> None:
        self.unet_config = {
            "name": "unet",
            "in_channels": 3,
            "out_channels": 1,
            "base_channels": 32,
        }

        self.deeplab_config = {
            "name": "deeplabv3plus",
            "out_channels": 1,
            "pretrained": False,
            "output_stride": 16,
            "aspp_channels": 256,
            "low_level_projection_channels": 48,
            "decoder_channels": 256,
        }

    # ---------------------------------------------------------
    # Supported architectures
    # ---------------------------------------------------------

    def test_unet_is_supported(self):
        self.assertIn("unet", SUPPORTED_MODELS)

    def test_deeplabv3plus_is_supported(self):
        self.assertIn("deeplabv3plus", SUPPORTED_MODELS)

    def test_supported_models_are_unique(self):
        self.assertEqual(len(SUPPORTED_MODELS), len(set(SUPPORTED_MODELS)))

    # ---------------------------------------------------------
    # U-Net construction
    # ---------------------------------------------------------

    @patch("src.models.factory.UNet")
    def test_unet_constructor_arguments(self, constructor):
        model = build_model(self.unet_config)

        constructor.assert_called_once_with(
            in_channels=3,
            out_channels=1,
            base_channels=32,
        )

        self.assertIs(model, constructor.return_value)

    @patch("src.models.factory.UNet")
    def test_unet_custom_channels(self, constructor):
        self.unet_config["in_channels"] = 1
        self.unet_config["out_channels"] = 2
        self.unet_config["base_channels"] = 16

        build_model(self.unet_config)

        constructor.assert_called_once_with(
            in_channels=1,
            out_channels=2,
            base_channels=16,
        )

    @patch("src.models.factory.UNet")
    def test_unet_configuration_unchanged(self, constructor):
        original = copy.deepcopy(self.unet_config)

        build_model(self.unet_config)

        self.assertEqual(self.unet_config, original)

    @patch("src.models.factory.UNet")
    def test_unet_resume_construction(self, constructor):
        build_model(self.unet_config, initialize_pretrained=False)

        constructor.assert_called_once_with(
            in_channels=3,
            out_channels=1,
            base_channels=32,
        )

    # ---------------------------------------------------------
    # DeepLabV3+ construction
    # ---------------------------------------------------------

    @patch("src.models.factory.DeepLabV3Plus")
    def test_deeplab_constructor_arguments(self, constructor):
        model = build_model(self.deeplab_config)

        constructor.assert_called_once_with(
            out_channels=1,
            pretrained=False,
            output_stride=16,
            aspp_channels=256,
            low_level_projection_channels=48,
            decoder_channels=256,
        )

        self.assertIs(model, constructor.return_value)

    @patch("src.models.factory.DeepLabV3Plus")
    def test_deeplab_custom_configuration(self, constructor):
        self.deeplab_config["out_channels"] = 2
        self.deeplab_config["output_stride"] = 8
        self.deeplab_config["aspp_channels"] = 128
        self.deeplab_config["low_level_projection_channels"] = 32
        self.deeplab_config["decoder_channels"] = 128

        build_model(self.deeplab_config)

        constructor.assert_called_once_with(
            out_channels=2,
            pretrained=False,
            output_stride=8,
            aspp_channels=128,
            low_level_projection_channels=32,
            decoder_channels=128,
        )

    @patch("src.models.factory.DeepLabV3Plus")
    def test_deeplab_configuration_unchanged(self, constructor):
        original = copy.deepcopy(self.deeplab_config)

        build_model(self.deeplab_config)

        self.assertEqual(self.deeplab_config, original)

    # ---------------------------------------------------------
    # Pretrained initialization and checkpoint resume
    # ---------------------------------------------------------

    @patch("src.models.factory.DeepLabV3Plus")
    def test_pretrained_initialization_enabled(self, constructor):
        self.deeplab_config["pretrained"] = True

        build_model(self.deeplab_config)

        self.assertTrue(constructor.call_args.kwargs["pretrained"])

    @patch("src.models.factory.DeepLabV3Plus")
    def test_pretrained_initialization_disabled(self, constructor):
        self.deeplab_config["pretrained"] = True

        build_model(self.deeplab_config, initialize_pretrained=False)

        self.assertFalse(constructor.call_args.kwargs["pretrained"])

    @patch("src.models.factory.DeepLabV3Plus")
    def test_pretrained_false_with_initialization_enabled(self, constructor):
        build_model(self.deeplab_config, initialize_pretrained=True)

        self.assertFalse(constructor.call_args.kwargs["pretrained"])

    @patch("src.models.factory.DeepLabV3Plus")
    def test_pretrained_false_with_initialization_disabled(self, constructor):
        build_model(self.deeplab_config, initialize_pretrained=False)

        self.assertFalse(constructor.call_args.kwargs["pretrained"])

    @patch("src.models.factory.DeepLabV3Plus")
    def test_resume_preserves_original_pretrained_configuration(self, constructor):
        self.deeplab_config["pretrained"] = True
        original = copy.deepcopy(self.deeplab_config)

        build_model(self.deeplab_config, initialize_pretrained=False)

        self.assertEqual(self.deeplab_config, original)

    # ---------------------------------------------------------
    # Invalid configurations
    # ---------------------------------------------------------

    def test_invalid_configuration_type(self):
        for config in [None, [], "unet", 42, True]:
            with self.subTest(config=config):
                with self.assertRaises(TypeError):
                    build_model(config)

    def test_invalid_initialization_flag(self):
        for flag in [None, 0, 1, "true", []]:
            with self.subTest(flag=flag):
                with self.assertRaises(TypeError):
                    build_model(self.unet_config, initialize_pretrained=flag)

    def test_unsupported_model(self):
        with self.assertRaisesRegex(ValueError, "Unsupported model"):
            build_model({"name": "unknown_model"})

    def test_missing_model_name(self):
        with self.assertRaises(KeyError):
            build_model({})

    def test_missing_unet_parameters(self):
        for key in ["in_channels", "out_channels", "base_channels"]:
            with self.subTest(key=key):
                config = copy.deepcopy(self.unet_config)
                del config[key]

                with self.assertRaises(KeyError):
                    build_model(config)

    def test_missing_deeplab_parameters(self):
        for key in self.deeplab_config:
            if key == "name":
                continue

            with self.subTest(key=key):
                config = copy.deepcopy(self.deeplab_config)
                del config[key]

                with self.assertRaises(KeyError):
                    build_model(config)

    def test_invalid_pretrained_type(self):
        for value in [None, 0, 1, "false", []]:
            with self.subTest(value=value):
                config = copy.deepcopy(self.deeplab_config)
                config["pretrained"] = value

                with self.assertRaises(TypeError):
                    build_model(config)

    # ---------------------------------------------------------
    # Real model integration
    # ---------------------------------------------------------

    def test_real_unet_construction(self):
        model = build_model(self.unet_config)

        self.assertIsInstance(model, UNet)

        num_parameters = sum(parameter.numel() for parameter in model.parameters())

        self.assertEqual(num_parameters, 7763041)

    def test_real_deeplab_construction(self):
        model = build_model(self.deeplab_config)

        self.assertIsInstance(model, DeepLabV3Plus)

        num_parameters = sum(parameter.numel() for parameter in model.parameters())

        self.assertEqual(num_parameters, 40347041)

    def test_real_unet_forward(self):
        model = build_model(self.unet_config)
        model.eval()

        images = torch.rand((1, 3, 64, 64))

        with torch.inference_mode():
            logits = model(images)

        self.assertEqual(logits.shape, (1, 1, 64, 64))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_real_deeplab_forward(self):
        model = build_model(self.deeplab_config)
        model.eval()

        images = torch.rand((1, 3, 64, 64))

        with torch.inference_mode():
            logits = model(images)

        self.assertEqual(logits.shape, (1, 1, 64, 64))
        self.assertTrue(torch.isfinite(logits).all().item())


if __name__ == "__main__":
    unittest.main()
