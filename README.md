# Fetal Head Circumference Measurement

This project trains a U-Net to segment the fetal skull in 2D ultrasound images and
estimate head circumference (HC) in millimetres. It fills each HC18 annotation
outline into a mask, trains a binary segmentation model, fits an ellipse to the
prediction, converts that ellipse from pixels to millimetres, and validates the
result against reference HC values with regression and Bland-Altman analysis.

This is a research project rather than a clinical tool, so it should not be used as
a replacement for a trained sonographer or doctor.

## Example segmentation results

The five highest-Dice cases from the held-out validation split — original
ultrasound, ground-truth skull outline, and the model's predicted outline:

![Top 5 segmentation results](figures/readme_top5_grid.png)

*Generated from the current checkpoint (`models/best_unet.keras`), not the
historical run reported below.*

| Image | Dice |
|---|---:|
| 702_HC.png | 0.9955 |
| 695_HC.png | 0.9953 |
| 710_HC.png | 0.9952 |
| 703_HC.png | 0.9950 |
| 752_HC.png | 0.9950 |

## Reported results

These numbers come from an earlier project run — the model, split files,
evaluation CSV, and stats report from that run are not currently committed to this
repository. Re-run the pipeline to verify results in your own environment.

**Segmentation** — Mean Dice `0.9662` (±`0.0327`), Mean IoU `0.9362` (±`0.0548`)

**Head circumference** — MAE `3.96 mm`, Median AE `2.86 mm`, RMSE `5.40 mm`,
MAPE `2.65%`, Pearson `0.9978`, R² `0.9956`

Regression fit: `predicted_hc = 1.0017 * true_hc + 2.8285`
Bland-Altman: bias `+3.14 mm`, SD of differences `4.41 mm`,
95% limits of agreement `-5.51 mm` to `+11.79 mm` (model tended to overestimate HC)

<details>
<summary><b>Result-count note</b></summary>

The old result summary mentions both 806 labelled images and split sizes of 701
training, 149 validation, and 149 test images. Those numbers add up to 999 images,
which does not match the 806-image dataset. The current code uses 15% validation and
15% test splits, so for 806 images you would expect roughly 566 training, 120
validation, and 120 test images. Treat the values above as historical results until
the original split files or evaluation report are restored and checked.

</details>

## How HC is measured

The model outputs a `256 x 256` probability map. Pixels above `0.5` form a binary
mask, the largest contour is fitted with `cv2.fitEllipse`, and Ramanujan's second
approximation estimates the ellipse circumference. The circumference is scaled back
to the original resolution and multiplied by the HC18 pixel spacing (mm/pixel) —
this matters because spacing metadata belongs to the original image, not the
resized model input.

```text
Dice = 2 * intersection / (predicted area + reference area)
IoU  = intersection / union
```

Correlation and regression show how measurements track each other; Bland-Altman
bias and limits of agreement show systematic differences and individual variation.
High correlation alone doesn't mean the two methods agree well.

## Repository layout

```text
data/
  raw/                 HC18 files; not included in the repo
  processed/           Saved data splits and evaluation CSV files
figures/               Training, validation, and README result plots
models/                Saved Keras checkpoint
notebooks/             Data exploration and README-figure scripts
reports/               Generated validation statistics
scripts/
  check_gpu.py         TensorFlow GPU diagnostic
  bland_altman.R       Regression and Bland-Altman analysis
src/
  data_loader.py       Metadata, masks, resizing, and tf.data pipeline
  ellipse_measure.py   Mask-to-ellipse and HC measurement utilities
  evaluate.py          Segmentation and HC evaluation
  train.py             U-Net training entry point
  unet_model.py        U-Net architecture and Dice/BCE-Dice loss
environment_setup.md   WSL2 and CUDA setup notes
requirements.txt       Python dependencies
```

## Pretrained model

- [best_unet.keras](https://huggingface.co/KartikPat250905/hc-segmentation-model/blob/main/best_unet.keras)

<details>
<summary><b>Setup and running the pipeline</b></summary>

### Requirements

- Windows with WSL2 and a Linux distribution for GPU training
- Python 3.10 or 3.11 recommended
- NVIDIA GPU with a working Windows driver for CUDA
- R with `Rscript` available for the final analysis
- HC18 training data from [Zenodo](https://zenodo.org/records/1327317)

TensorFlow GPU support is expected to run inside WSL2. You can do some CPU work in
native Windows, but that is not the main setup for training. See
[environment_setup.md](environment_setup.md) for more setup help.

### Get the HC18 data

Download the HC18 dataset from Zenodo and place the files in this structure:

```text
data/raw/
  training_set/
    000_HC.png
    000_HC_Annotation.png
    ...
  training_set_pixel_size_and_hc.csv
```

The loader uses the labeled `training_set` folder to make its own train, validation,
and test split. The annotation files are thin skull outlines rather than filled masks,
so `data_loader.py` fills the largest contour before training. The official HC18 test
set is optional here because its reference HC labels are hidden, so it can't be used
for the reported supervised evaluation.

Check the files are there:

```bash
find data/raw/training_set -maxdepth 1 -type f -name '*_HC.png' | wc -l
find data/raw/training_set -maxdepth 1 -type f -name '*_HC_Annotation.png' | wc -l
head -3 data/raw/training_set_pixel_size_and_hc.csv
```

### Setup in WSL2

```bash
cd ~/projects/fetal-hc-segmentation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Keep the project in the WSL2 filesystem (e.g. `~/projects/fetal-hc-segmentation`) for
more reliable file access and training.

Check the NVIDIA driver is visible before testing TensorFlow:

```bash
nvidia-smi
python scripts/check_gpu.py
```

The script should list at least one GPU and run a small matrix multiplication. If it
fails, follow the WSL2/CUDA steps in [environment_setup.md](environment_setup.md).
Do not install a separate Linux NVIDIA driver inside WSL2; the Windows driver handles
GPU passthrough.

### Run the project

Run these in order from the project root, with the venv activated.

**1. Check the data loader**

```bash
python src/data_loader.py
```

Loads metadata, creates the deterministic split, loads one image/mask, and checks a
batch. Expected shape: `(256, 256, 1)`.

**2. Train the U-Net**

```bash
python src/train.py
```

Default: 60 epochs, batch size 16, learning rate `0.0001`, 32 base filters. Early
stopping and LR reduction enabled.

```bash
python src/train.py --epochs 50 --batch-size 16 --lr 0.0001 --base-filters 32
```

Writes `models/best_unet.keras`, `figures/training_curves.png`, and split CSVs under
`data/processed/`. Split seed is `42`; the saved `test_split.csv` keeps evaluation on
the same held-out images later.

**3. Evaluate segmentation and HC**

```bash
python src/evaluate.py
```

Loads the checkpoint and test split, writes `data/processed/predicted_vs_true_hc.csv`
(filename, Dice, IoU, true/predicted HC in mm per row), and prints summary stats. Rows
with a failed ellipse fit keep a missing predicted HC and are skipped in HC error
stats.

**4. Run statistical validation**

```bash
Rscript scripts/bland_altman.R
```

Writes `figures/bland_altman.png`, `figures/regression_scatter.png`, and
`reports/hc_validation_stats.txt`. Base R only, no extra packages needed.

</details>

<details>
<summary><b>Troubleshooting, reproducibility, and license</b></summary>

### Troubleshooting

**Metadata file not found:** make sure it's exactly at
`data/raw/training_set_pixel_size_and_hc.csv`, run from the project root.

**Images or annotations not found:** PNGs should be directly inside
`data/raw/training_set/`, named like `000_HC.png` / `000_HC_Annotation.png`.

**TensorFlow does not see a GPU:** run `nvidia-smi` in the same WSL2 terminal, then
check [environment_setup.md](environment_setup.md).

**Evaluation says the model or split is missing:** run `python src/train.py` before
`python src/evaluate.py`.

**R cannot find the evaluation CSV:** run `python src/evaluate.py` first. The R
script resolves paths relative to its own location, so it works from the project
root as shown above.

### Reproducibility and limitations

The train/validation/test split is deterministic with seed `42`, but neural-network
initialization and GPU execution can still change weights and metrics between runs.
The reported test set is a random held-out part of the labeled HC18 training set, not
the official hidden-label challenge test set. Dataset size, annotation variation,
acquisition angle, and ultrasound quality can all affect performance. Results should
be treated as research evidence, not clinical validation.

### License and citation

The HC18 data is provided by its original authors and hosted on Zenodo. Check the
[dataset record](https://zenodo.org/records/1327317) for licensing and citation rules
before redistributing the data or any derived files.

</details>