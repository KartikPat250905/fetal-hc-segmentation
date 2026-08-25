# %% [markdown]
# # Day 1-2: HC18 data exploration
#
# Open this in VS Code (it renders as a notebook with `# %%` cell markers) or
# just run it top to bottom with `python notebooks/01_data_exploration.py`.
# Figures get saved to `figures/` either way.
#
# Goals for today:
# - confirm the dataset loads correctly
# - look at a handful of images + their annotation outlines
# - look at the distribution of HC values and pixel sizes
# - understand what "filling" the outline annotation gives us as a mask

# %%
import sys
from pathlib import Path

# Make src/ importable whether this runs as a script or a VS Code notebook cell.
PROJECT_ROOT = Path(__file__).resolve().parent.parent if "__file__" in dir() else Path.cwd().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import cv2
import matplotlib.pyplot as plt
import numpy as np

from data_loader import DATA_ROOT, load_metadata, outline_to_filled_mask

FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

# %% [markdown]
# ## 1. Load metadata

# %%
df = load_metadata("training")
print(f"{len(df)} training images")
df.head()

# %% [markdown]
# Columns should be: `filename`, `pixel size(mm)`, `head circumference (mm)`.
# `pixel size` is mm-per-pixel — a single scalar per image because HC18 images
# are calibrated so both axes have the same physical scale. To convert a
# pixel measurement to mm you multiply by this value.

# %% [markdown]
# ## 2. HC and pixel-size distributions
#
# Worth looking at before training: what's the range of HC values (which
# gestational ages are represented), and does pixel size vary a lot across
# images (it does — images come from different scan depths/zoom levels,
# which is exactly why we can't skip the pixel-size conversion step).

# %%
hc_col = [c for c in df.columns if "head circumference" in c.lower()][0]
px_col = [c for c in df.columns if "pixel size" in c.lower()][0]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(df[hc_col], bins=30, color="#3b82f6")
axes[0].set_title("Head circumference (mm)")
axes[0].set_xlabel("HC (mm)")

axes[1].hist(df[px_col], bins=30, color="#10b981")
axes[1].set_title("Pixel size (mm/px)")
axes[1].set_xlabel("mm per pixel")

plt.tight_layout()
plt.savefig(FIG_DIR / "hc_pixelsize_distributions.png", dpi=150)
plt.show()

print(f"HC range: {df[hc_col].min():.1f} - {df[hc_col].max():.1f} mm")
print(f"Pixel size range: {df[px_col].min():.4f} - {df[px_col].max():.4f} mm/px")

# %% [markdown]
# ## 3. Look at a few images with their annotation overlaid
#
# For each sample: raw ultrasound, the raw outline annotation, and the
# filled mask (what `outline_to_filled_mask` produces, which is what the
# U-Net will actually be trained to predict).

# %%
n_samples = min(4, len(df))
sample_filenames = df["filename"].sample(n_samples, random_state=0).tolist()

fig, axes = plt.subplots(n_samples, 3, figsize=(9, 3 * n_samples))
for i, fname in enumerate(sample_filenames):
    img_path = DATA_ROOT / "training_set" / fname
    ann_path = DATA_ROOT / "training_set" / fname.replace(".png", "_Annotation.png")

    image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    outline = cv2.imread(str(ann_path), cv2.IMREAD_GRAYSCALE)
    filled = outline_to_filled_mask(ann_path)

    axes[i, 0].imshow(image, cmap="gray")
    axes[i, 0].set_title(f"{fname}\nraw image" if i == 0 else fname)
    axes[i, 1].imshow(outline, cmap="gray")
    axes[i, 1].set_title("outline annotation" if i == 0 else "")
    axes[i, 2].imshow(filled, cmap="gray")
    axes[i, 2].set_title("filled mask (training target)" if i == 0 else "")

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()
plt.savefig(FIG_DIR / "sample_images_masks.png", dpi=150)
plt.show()

# %% [markdown]
# ## 4. Image dimensions
#
# HC18 images are all the same size, but confirm rather than assume —
# this matters for the resize step in the data pipeline.

# %%
shapes = set()
for fname in df["filename"].sample(min(20, len(df)), random_state=1):
    img = cv2.imread(str(DATA_ROOT / "training_set" / fname), cv2.IMREAD_GRAYSCALE)
    shapes.add(img.shape)
print(f"Image shapes found in a sample of 20: {shapes}")

# %% [markdown]
# ## Notes / observations
#
# Fill in after running:
# - Any images where the annotation looks off (broken outline, wrong contour picked)?
# - Does HC distribution look roughly bell-shaped, or skewed toward certain
#   gestational ages (matters for whether the model will be biased)?
# - Any images that look unusually noisy/low quality?
