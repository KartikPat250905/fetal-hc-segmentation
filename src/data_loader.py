"""
HC18 dataset loading utilities.

HC18 annotation masks are *outline* images (a thin white ellipse curve on a
black background), not filled masks — cv2.fillPoly / floodFill turns that
outline into a solid filled mask, which is what we want the U-Net to predict
(a filled mask trains much better than a 1px-wide outline: the network gets
useful gradient everywhere inside the skull, not just on a thin curve).

Run directly for a sanity check:
    python src/data_loader.py
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "raw"
IMG_SIZE = 256  # resize target (original HC18 images are 800x540)


def load_metadata(split: str = "training") -> pd.DataFrame:
    """Load the HC18 CSV mapping filename -> pixel size (mm/px) and HC (mm).

    split: "training" or "test". Note the *test* set CSV only has pixel size,
    no ground-truth HC (HC18 withholds test labels for the challenge) — for
    our purposes, do the train/val/test split ourselves out of the training
    set instead of using HC18's official test set, so we always have ground
    truth to validate against.
    """
    csv_path = DATA_ROOT / f"{split}_set_pixel_size_and_hc.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Couldn't find {csv_path}.\n"
            f"Download HC18 from https://zenodo.org/records/1327317 and "
            f"unzip into {DATA_ROOT} — see README.md 'Getting the data'."
        )
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    return df


def outline_to_filled_mask(annotation_path: Path) -> np.ndarray:
    """Load an HC18 *_Annotation.png outline image and fill its interior.

    Returns a uint8 array (0 or 255) at the annotation's original resolution.
    """
    outline = cv2.imread(str(annotation_path), cv2.IMREAD_GRAYSCALE)
    if outline is None:
        raise FileNotFoundError(annotation_path)

    filled = outline.copy()
    contours, _ = cv2.findContours(outline, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(filled, [largest], -1, color=255, thickness=cv2.FILLED)
    return filled


def load_image_mask_pair(image_filename: str, split: str = "training"):
    """Load one (image, filled_mask) pair, resized to IMG_SIZE, normalized to [0,1]."""
    split_dir = DATA_ROOT / f"{split}_set"
    img_path = split_dir / image_filename
    ann_path = split_dir / image_filename.replace(".png", "_Annotation.png")

    image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(img_path)
    mask = outline_to_filled_mask(ann_path)

    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

    image = image.astype(np.float32) / 255.0
    mask = (mask > 127).astype(np.float32)

    return image[..., np.newaxis], mask[..., np.newaxis]


def make_dataset(filenames, split: str = "training", batch_size: int = 16, shuffle: bool = True):
    """Build a tf.data.Dataset of (image, mask) batches from a list of filenames."""

    def _gen():
        for fname in filenames:
            yield load_image_mask_pair(fname, split=split)

    ds = tf.data.Dataset.from_generator(
        _gen,
        output_signature=(
            tf.TensorSpec(shape=(IMG_SIZE, IMG_SIZE, 1), dtype=tf.float32),
            tf.TensorSpec(shape=(IMG_SIZE, IMG_SIZE, 1), dtype=tf.float32),
        ),
    )
    if shuffle:
        ds = ds.shuffle(buffer_size=len(filenames))
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def train_val_test_split(df: pd.DataFrame, val_frac=0.15, test_frac=0.15, seed=42):
    """Split HC18 training-set filenames into train/val/test, all with ground truth."""
    rng = np.random.RandomState(seed)
    filenames = np.array(df["filename"].tolist())
    rng.shuffle(filenames)

    n = len(filenames)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)

    test = filenames[:n_test]
    val = filenames[n_test:n_test + n_val]
    train = filenames[n_test + n_val:]
    return train, val, test


if __name__ == "__main__":
    df = load_metadata("training")
    print(f"Loaded metadata for {len(df)} images.")
    print(df.head())

    train, val, test = train_val_test_split(df)
    print(f"Split sizes -> train: {len(train)}, val: {len(val)}, test: {len(test)}")

    img, mask = load_image_mask_pair(train[0])
    print(f"Sample image shape: {img.shape}, dtype: {img.dtype}, range: [{img.min():.3f}, {img.max():.3f}]")
    print(f"Sample mask shape: {mask.shape}, unique values: {np.unique(mask)}")

    ds = make_dataset(train[:8], batch_size=4)
    for imgs, masks in ds.take(1):
        print(f"Batch shapes -> images: {imgs.shape}, masks: {masks.shape}")

    print("\nAll good — data pipeline is working.")
