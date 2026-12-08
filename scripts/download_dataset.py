from pathlib import Path
from zipfile import ZipFile

import truststore

truststore.inject_into_ssl()

import requests
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATASET_DIR = RAW_DIR / "Kvasir-SEG"
ARCHIVE_PATH = RAW_DIR / "Kvasir-SEG.zip"
DATASET_URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"


def download_dataset():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if ARCHIVE_PATH.exists():
        print("Archive already downloaded.")
        return

    temporary_path = ARCHIVE_PATH.with_suffix(".zip.part")

    with requests.get(DATASET_URL, stream=True, timeout=60) as response:
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))

        with open(temporary_path, "wb") as file, tqdm(total=total_size or None, unit="B", unit_scale=True, desc="Downloading Kvasir-SEG") as progress:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    file.write(chunk)
                    progress.update(len(chunk))

    temporary_path.replace(ARCHIVE_PATH)
    print("Download completed.")


def extract_dataset():
    if (DATASET_DIR / "images").is_dir() and (DATASET_DIR / "masks").is_dir():
        print("Dataset already extracted.")
        return

    with ZipFile(ARCHIVE_PATH, "r") as archive:
        archive.extractall(RAW_DIR)

    print("Extraction completed.")


def verify_dataset():
    images_dir = DATASET_DIR / "images"
    masks_dir = DATASET_DIR / "masks"

    if not images_dir.is_dir() or not masks_dir.is_dir():
        raise FileNotFoundError("Images or masks directory not found.")

    valid_extensions = {".jpg", ".jpeg", ".png"}

    images = [path for path in images_dir.iterdir() if path.suffix.lower() in valid_extensions]
    masks = [path for path in masks_dir.iterdir() if path.suffix.lower() in valid_extensions]

    image_ids = {path.stem for path in images}
    mask_ids = {path.stem for path in masks}

    print(f"Number of images: {len(images)}")
    print(f"Number of masks: {len(masks)}")
    print(f"Matching pairs: {len(image_ids & mask_ids)}")
    print(f"Images without masks: {len(image_ids - mask_ids)}")
    print(f"Masks without images: {len(mask_ids - image_ids)}")

    if len(images) != 1000 or len(masks) != 1000 or len(image_ids) != 1000 or image_ids != mask_ids:
        raise ValueError("Dataset integrity verification failed.")

    print("Dataset integrity verification passed.")


def main():
    download_dataset()
    extract_dataset()
    verify_dataset()


if __name__ == "__main__":
    main()