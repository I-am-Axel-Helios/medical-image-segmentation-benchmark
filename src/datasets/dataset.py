
"""PyTorch dataset for paired Kvasir-SEG images and masks."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.datasets.transforms import SegmentationTransform


class KvasirSegDataset(Dataset):
    """Load Kvasir-SEG samples from a predefined split CSV file."""

    REQUIRED_COLUMNS = {"image_id", "image_path", "mask_path", "split"}
    VALID_SPLITS = {"train", "val", "test"}

    def __init__(
        self,
        split: str,
        root_dir: str | Path = ".",
        transform: SegmentationTransform | None = None,
    ) -> None:
        if split not in self.VALID_SPLITS:
            raise ValueError(f"Invalid split: {split}")

        self.split = split
        self.root_dir = Path(root_dir).resolve()
        self.csv_path = self.root_dir / "data" / "splits" / f"{split}.csv"

        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Split file not found: {self.csv_path}")

        self.dataframe = pd.read_csv(self.csv_path)
        self._validate_dataframe()

        if transform is not None and not callable(transform):
            raise TypeError("transform must be callable")

        self.transform = transform if transform is not None else SegmentationTransform(training=split == "train")

    def _validate_dataframe(self) -> None:
        """Validate the structure and consistency of the split CSV."""
        missing_columns = self.REQUIRED_COLUMNS - set(self.dataframe.columns)

        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

        if self.dataframe.empty:
            raise ValueError("The split CSV must not be empty")

        required_columns = sorted(self.REQUIRED_COLUMNS)

        if self.dataframe[required_columns].isna().any().any():
            raise ValueError("Required columns contain missing values")

        for column in required_columns:
            if self.dataframe[column].astype(str).str.strip().eq("").any():
                raise ValueError(f"Column contains empty values: {column}")

        if self.dataframe["image_id"].duplicated().any():
            raise ValueError("Duplicate image IDs found in the split")

        if not self.dataframe["split"].eq(self.split).all():
            raise ValueError("CSV contains samples from an unexpected split")

    def __len__(self) -> int:
        """Return the number of samples in the split."""
        return len(self.dataframe)

    def _resolve_path(self, relative_path: str) -> Path:
        """Resolve a portable dataset path relative to the project root."""
        path = Path(str(relative_path).replace("\\", "/"))

        return self.root_dir / path

    @staticmethod
    def _read_image(path: Path, flags: int) -> np.ndarray:
        """Read an image while supporting Unicode filesystem paths.

        Args:
            path: Path to the image file.
            flags: OpenCV image decoding flags.

        Returns:
            Decoded image array.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file cannot be decoded.
        """
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")

        encoded_image = np.fromfile(path, dtype=np.uint8)

        if encoded_image.size == 0:
            raise ValueError(f"Empty image file: {path}")

        image = cv2.imdecode(encoded_image, flags)

        if image is None:
            raise ValueError(f"Unable to decode image: {path}")

        return image

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        """Load and transform one paired segmentation sample.

        Args:
            index: Position of the sample in the split.

        Returns:
            Dictionary containing the image tensor, mask tensor and image ID.
        """
        row = self.dataframe.iloc[index]

        image_path = self._resolve_path(row["image_path"])
        mask_path = self._resolve_path(row["mask_path"])

        image = self._read_image(image_path, cv2.IMREAD_COLOR)
        mask = self._read_image(mask_path, cv2.IMREAD_GRAYSCALE)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image_tensor, mask_tensor = self.transform(image, mask)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_id": str(row["image_id"]),
        }
