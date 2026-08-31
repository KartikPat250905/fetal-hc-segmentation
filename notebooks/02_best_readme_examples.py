"""
generate_readme_figures.py

Generates the "best 5" qualitative result figures for your README:
for each of the 5 highest-Dice validation images, saves a 3-panel PNG
showing (1) the original ultrasound, (2) ground-truth HC ellipse
overlaid, (3) your model's predicted mask overlaid.

ASSUMPTIONS (adjust the CONFIG block if these don't match your repo):
  - data/training_set/  contains "###_HC.png" images and
    "###_HC_Annotation.png" annotation images (this is the standard
    HC18 challenge layout — an ellipse OUTLINE drawn in white on black,
    not a filled mask).
  - models/best_unet.keras takes grayscale images resized to IMG_SIZE
    and outputs a single-channel sigmoid mask in [0, 1].
  - You held out a validation split during training. If you have a
    saved list of validation filenames, point VAL_SPLIT_FILE at it;
    otherwise this script just uses the last VAL_FRACTION of the
    sorted training_set as a stand-in "validation" set — swap this
    out for your real val split so the numbers are honest.

Run from your project root (inside the venv with TF installed):
    python scripts/generate_readme_figures.py
"""

import os
import glob
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from scipy.ndimage import binary_fill_holes

# ---------------------------------------------------------------- CONFIG
DATA_DIR = "data/raw/training_set"        # folder with *_HC.png / *_HC_Annotation.png
MODEL_PATH = "models/best_unet.keras"
IMG_SIZE = (256, 256)                   # <-- set to whatever you trained with
VAL_FRACTION = 0.15                     # fallback if no explicit val split saved
VAL_SPLIT_FILE = None                   # e.g. "data/val_filenames.txt", one name per line
OUT_DIR = "figures/readme"
GRID_OUT = "figures/readme_top5_grid.png"
THRESHOLD = 0.5
N_BEST = 5
# -------------------------------------------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)


def load_pairs():
    images = sorted(glob.glob(os.path.join(DATA_DIR, "*_HC.png")))
    images = [p for p in images if "Annotation" not in p]
    pairs = []
    for img_path in images:
        ann_path = img_path.replace("_HC.png", "_HC_Annotation.png")
        if os.path.exists(ann_path):
            pairs.append((img_path, ann_path))
    if not pairs:
        raise FileNotFoundError(
            f"No image/annotation pairs found in {DATA_DIR}. "
            "Check DATA_DIR and the filename pattern in load_pairs()."
        )
    return pairs


def get_val_pairs(pairs):
    if VAL_SPLIT_FILE and os.path.exists(VAL_SPLIT_FILE):
        with open(VAL_SPLIT_FILE) as f:
            keep = set(line.strip() for line in f if line.strip())
        return [p for p in pairs if os.path.basename(p[0]) in keep]
    n_val = max(1, int(len(pairs) * VAL_FRACTION))
    return pairs[-n_val:]


def preprocess_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    orig = img.copy()
    img_r = cv2.resize(img, IMG_SIZE)
    img_norm = img_r.astype(np.float32) / 255.0
    return orig, img_norm[..., np.newaxis]


def load_gt_mask(path, target_shape):
    ann = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    ann_bin = (ann > 20).astype(np.uint8)
    filled = binary_fill_holes(ann_bin).astype(np.uint8)
    filled_r = cv2.resize(filled, (target_shape[1], target_shape[0]),
                           interpolation=cv2.INTER_NEAREST)
    return filled_r


def dice_score(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()
    return 1.0 if denom == 0 else 2.0 * inter / denom


def overlay_mask(gray_img, mask, color):
    rgb = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR).astype(np.float32)
    contours, _ = cv2.findContours(mask.astype(np.uint8),
                                    cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(rgb, contours, -1, color, 2)
    return rgb.astype(np.uint8)


def main():
    print("Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    pairs = load_pairs()
    val_pairs = get_val_pairs(pairs)
    print(f"Evaluating {len(val_pairs)} validation images...")

    scored = []
    for img_path, ann_path in val_pairs:
        orig, model_in = preprocess_image(img_path)
        pred = model.predict(model_in[np.newaxis, ...], verbose=0)[0, ..., 0]
        pred_full = cv2.resize(pred, (orig.shape[1], orig.shape[0]))
        pred_mask = (pred_full > THRESHOLD).astype(np.uint8)

        gt_mask = load_gt_mask(ann_path, orig.shape)

        score = dice_score(pred_mask, gt_mask)
        scored.append((score, img_path, orig, pred_mask, gt_mask))

    scored.sort(key=lambda x: x[0], reverse=True)
    best = scored[:N_BEST]

    print("\nTop 5 by Dice score:")
    fig, axes = plt.subplots(N_BEST, 3, figsize=(9, 3 * N_BEST))
    for i, (score, img_path, orig, pred_mask, gt_mask) in enumerate(best):
        name = os.path.basename(img_path)
        print(f"  {name}: Dice = {score:.4f}")

        gt_overlay = overlay_mask(orig, gt_mask, (0, 255, 0))       # green = GT
        pred_overlay = overlay_mask(orig, pred_mask, (255, 0, 0))   # red = prediction

        # save individual figure
        fig_i, ax_i = plt.subplots(1, 3, figsize=(9, 3))
        for ax, im, title in zip(
            ax_i,
            [orig, gt_overlay[..., ::-1], pred_overlay[..., ::-1]],
            ["Original", "Ground truth", f"Prediction (Dice={score:.3f})"],
        ):
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        fig_i.tight_layout()
        out_path = os.path.join(OUT_DIR, f"top{i+1}_{name.replace('.png','')}.png")
        fig_i.savefig(out_path, dpi=150)
        plt.close(fig_i)

        # add row to combined grid
        for ax, im, title in zip(
            axes[i],
            [orig, gt_overlay[..., ::-1], pred_overlay[..., ::-1]],
            ["Original", "Ground truth", f"Prediction (Dice={score:.3f})"],
        ):
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
            ax.set_title(title, fontsize=9)
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(GRID_OUT, dpi=150)
    plt.close(fig)

    print(f"\nSaved {N_BEST} individual figures to {OUT_DIR}/")
    print(f"Saved combined grid to {GRID_OUT}")
    print("\nMarkdown snippet for your README:\n")
    print(f"![Top 5 segmentation results]({GRID_OUT})")


if __name__ == "__main__":
    main()