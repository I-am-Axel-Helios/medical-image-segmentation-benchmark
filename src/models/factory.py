"""Factory functions for medical image segmentation models."""

from torch import nn

from src.models.unet import UNet
from src.models.deeplabv3plus import DeepLabV3Plus
from src.models.segformer import SegFormer

SUPPORTED_MODELS = ("unet", "deeplabv3plus", "segformer")


def build_model(model_config: dict, initialize_pretrained: bool = True) -> nn.Module:
    """Construct a segmentation model from its configuration.

    Args:
        model_config: Dictionary containing the model name and
            architecture-specific parameters.
        initialize_pretrained: Whether pretrained weights may be
            initialized according to the model configuration.

    Returns:
        An initialized segmentation model.

    Raises:
        TypeError: If the configuration or initialization flag
            has an invalid type.
        ValueError: If the model architecture is unsupported.
        KeyError: If required configuration fields are missing.
    """
    if not isinstance(model_config, dict):
        raise TypeError("Model configuration must be a dictionary.")

    if not isinstance(initialize_pretrained, bool):
        raise TypeError("Initialize pretrained must be a boolean.")

    model_name = model_config["name"]

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model architecture: {model_name}")

    if model_name == "unet":
        return UNet(
            in_channels=model_config["in_channels"],
            out_channels=model_config["out_channels"],
            base_channels=model_config["base_channels"],
        )

    if model_name == "deeplabv3plus":
        pretrained = model_config["pretrained"]

        if not isinstance(pretrained, bool):
            raise TypeError("Pretrained must be a boolean.")

        return DeepLabV3Plus(
            out_channels=model_config["out_channels"],
            pretrained=pretrained and initialize_pretrained,
            output_stride=model_config["output_stride"],
            aspp_channels=model_config["aspp_channels"],
            low_level_projection_channels=model_config["low_level_projection_channels"],
            decoder_channels=model_config["decoder_channels"],
        )

    if model_name == "segformer":
        return SegFormer(
            in_channels=model_config["in_channels"],
            out_channels=model_config["out_channels"],
            embed_dim=model_config["embed_dim"],
            encoder_dropout=model_config["encoder_dropout"],
            decoder_dropout=model_config["decoder_dropout"],
        )

    raise ValueError(f"Unsupported model architecture: {model_name}")