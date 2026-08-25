"""
Evaluate the trained U-Net on the held-out test split:
    1. Segmentation quality: Dice + IoU per image
    2. Clinical measurement quality: predicted HC vs ground-truth HC,
       exported as a CSV for the Bland-Altman / regression analysis in R.

    python src/evaluate.py

Requires src/train.py to have been run first (uses its saved model +
train/val/test split CSVs, so evaluation is against the same held-out
images that were never trained or tuned on).
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from data_loader import DATA_ROOT, IMG_SIZE, load_image_mask_pair, load_metadata
from ellipse_measure import predicted_hc_mm
from unet_model import bce_dice_loss, dice_coefficient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
FIG_DIR = PROJECT_ROOT / "figures"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def dice_iou(y_true: np.ndarray, y_pred: np.ndarray, smooth=1e-6):
    y_true = (y_true > 0.5).astype(np.float32)
    y_pred = (y_pred > 0.5).astype(np.float32)
    intersection = np.sum(y_true * y_pred)
    union = np.sum(y_true) + np.sum(y_pred) - intersection
    dice = (2 * intersection + smooth) / (np.sum(y_true) + np.sum(y_pred) + smooth)
    iou = (intersection + smooth) / (union + smooth)
    return dice, iou


def main():
    model_path = MODELS_DIR / "best_unet.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"No trained model at {model_path} — run src/train.py first.")

    model = tf.keras.models.load_model(
        model_path,
        custom_objects={"bce_dice_loss": bce_dice_loss, "dice_coefficient": dice_coefficient},
    )

    test_split_path = PROCESSED_DIR / "test_split.csv"
    if not test_split_path.exists():
        raise FileNotFoundError(f"No test split at {test_split_path} — run src/train.py first.")
    test_files = pd.read_csv(test_split_path)["filename"].tolist()

    meta = load_metadata("training").set_index("filename")
    hc_col = [c for c in meta.columns if "head circumference" in c.lower()][0]
    px_col = [c for c in meta.columns if "pixel size" in c.lower()][0]

    rows = []
    dices, ious = [], []

    for fname in test_files:
        image, true_mask = load_image_mask_pair(fname, split="training")
        pred_mask_prob = model.predict(image[np.newaxis, ...], verbose=0)[0, ..., 0]

        dice, iou = dice_iou(true_mask[..., 0], pred_mask_prob)
        dices.append(dice)
        ious.append(iou)

        orig_img = cv2.imread(str(DATA_ROOT / "training_set" / fname), cv2.IMREAD_GRAYSCALE)
        orig_res = orig_img.shape  # (h, w)

        pixel_size = float(meta.loc[fname, px_col])
        true_hc = float(meta.loc[fname, hc_col])

        pred_hc = predicted_hc_mm(
            pred_mask_prob > 0.5,
            pixel_size_mm=pixel_size,
            mask_resolution=IMG_SIZE,
            original_resolution=orig_res,
        )

        rows.append({
            "filename": fname,
            "dice": dice,
            "iou": iou,
            "true_hc_mm": true_hc,
            "predicted_hc_mm": pred_hc,
        })

    results = pd.DataFrame(rows)
    n_failed = results["predicted_hc_mm"].isna().sum()
    if n_failed:
        print(f"WARNING: {n_failed}/{len(results)} images had no ellipse fit "
              f"(model predicted an empty mask) — excluded from HC error stats below.")

    PROCESSED_DIR.mkdir(exist_ok=True)
    out_csv = PROCESSED_DIR / "predicted_vs_true_hc.csv"
    results.to_csv(out_csv, index=False)
    print(f"Saved per-image results to {out_csv}")

    valid = results.dropna(subset=["predicted_hc_mm"])
    abs_error = (valid["predicted_hc_mm"] - valid["true_hc_mm"]).abs()

    print(f"\nTest set: {len(results)} images")
    print(f"Mean Dice: {results['dice'].mean():.4f} (+/- {results['dice'].std():.4f})")
    print(f"Mean IoU:  {results['iou'].mean():.4f} (+/- {results['iou'].std():.4f})")
    print(f"Mean absolute HC error: {abs_error.mean():.2f} mm")
    print(f"Median absolute HC error: {abs_error.median():.2f} mm")
    print(f"\nNext: Rscript scripts/bland_altman.R  (reads {out_csv.relative_to(PROJECT_ROOT)})")


if __name__ == "__main__":
    main()
