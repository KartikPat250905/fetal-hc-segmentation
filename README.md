# Fetal Head Circumference Measurement

This project trains a U-Net to segment the fetal skull in 2D ultrasound images and
then estimate head circumference (HC) in millimetres. The pipeline takes each HC18
annotation outline, turns it into a filled mask, trains a binary segmentation model,
fits an ellipse to the prediction, and converts that ellipse from pixels to
millimetres using the image spacing. The final measurements are compared against the
reference HC values using regression and Bland-Altman analysis.

This is a research project rather than a clinical tool, so it should not be used as
a replacement for a trained sonographer or doctor.

A good first pass is to confirm the dataset is present, then run the loader once to
check the preprocessing pipeline before starting model training. This helps catch
basic setup mistakes early.

## What the pipeline does

1. Reads the HC18 ultrasound images, annotation outlines, and metadata.
2. Fills the thin skull outlines to create binary training masks.
3. Resizes images and masks to `256 x 256` and normalizes images to `[0, 1]`.
4. Splits the labelled data into train, validation, and held-out test sets.
5. Trains a U-Net with binary cross-entropy plus Dice loss.
6. Saves the checkpoint with the best validation Dice score.
7. Calculates Dice and IoU on the held-out test set.
8. Fits an ellipse to each predicted mask and estimates HC in millimetres.
9. Runs regression and Bland-Altman checks in base R.

## Repository layout

```text
data/
  raw/                 HC18 files; not included in the repo
  processed/           Saved data splits and evaluation CSV files
figures/               Training and validation plots
models/                Saved Keras checkpoint
notebooks/             Data exploration scripts/notebooks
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
README.md              Project guide
```

## Pretrained model

Available on Hugging Face:

- [best_unet.keras](https://huggingface.co/KartikPat250905/hc-segmentation-model/blob/main/best_unet.keras)

## Requirements

- Windows with WSL2 and a Linux distribution for GPU training
- Python 3.10 or 3.11 recommended
- NVIDIA GPU with a working Windows driver for CUDA
- R with `Rscript` available for the final analysis
- HC18 training data from [Zenodo](https://zenodo.org/records/1327317)

TensorFlow GPU support is expected to run inside WSL2. You can do some CPU work in
native Windows, but that is not the main setup for training.
See [environment_setup.md](environment_setup.md) for more setup help.

## Get the HC18 data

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
set is optional for this project because its reference HC labels are hidden, which
means it cannot be used for the reported supervised evaluation.

Before moving on, check that the files are there:

```bash
find data/raw/training_set -maxdepth 1 -type f -name '*_HC.png' | wc -l
find data/raw/training_set -maxdepth 1 -type f -name '*_HC_Annotation.png' | wc -l
head -3 data/raw/training_set_pixel_size_and_hc.csv
```

## Setup in WSL2

Run these commands in a WSL2 terminal. It is best to keep the project in the WSL2
filesystem, like `~/projects/fetal-hc-segmentation`, so file access and training are
more reliable.

```bash
cd ~/projects/fetal-hc-segmentation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check that the NVIDIA driver is visible before testing TensorFlow:

```bash
nvidia-smi
python scripts/check_gpu.py
```

The script should list at least one GPU and run a small matrix multiplication. If it
fails, follow the WSL2 and CUDA steps in [environment_setup.md](environment_setup.md).
Do not install a separate Linux NVIDIA driver inside WSL2; the Windows driver handles
GPU passthrough.

## Run the project

Activate the environment and run the stages below in order from the project root.

### 1. Check the data loader

```bash
source .venv/bin/activate
python src/data_loader.py
```

This loads the metadata, creates the deterministic split, loads one image and mask,
and checks a dataset batch. The expected image and mask shapes are `(256, 256, 1)`.

### 2. Train the U-Net

```bash
python src/train.py
```

The default setup is 60 epochs, batch size 16, learning rate `0.0001`, and 32 base
filters. Early stopping and learning-rate reduction are enabled.

For a shorter or smaller run:

```bash
python src/train.py --epochs 50 --batch-size 16 --lr 0.0001 --base-filters 32
```

Training writes:

- `models/best_unet.keras`
- `figures/training_curves.png`
- `data/processed/train_split.csv`
- `data/processed/val_split.csv`
- `data/processed/test_split.csv`

The split uses seed `42`, and the saved `test_split.csv` makes sure evaluation uses the
same held-out images later.

### 3. Evaluate segmentation and HC

```bash
python src/evaluate.py
```

This loads the saved checkpoint and test split, then writes
`data/processed/predicted_vs_true_hc.csv`. Each row includes the filename, Dice,
IoU, true HC in millimetres, and predicted HC in millimetres. The script also prints
mean Dice, mean IoU, and HC error summaries. If an ellipse cannot be fitted, the row
is kept with a missing predicted HC value and skipped in the HC error statistics.

### 4. Run statistical validation

```bash
Rscript scripts/bland_altman.R
```

This reads the evaluation CSV and creates:

- `figures/bland_altman.png`
- `figures/regression_scatter.png`
- `reports/hc_validation_stats.txt`

The R script only uses base R, so no extra packages are needed.

## How HC is measured

The model produces a probability map at `256 x 256`. Any pixel above `0.5` is turned
into a binary mask, the largest contour is fitted with `cv2.fitEllipse`, and
Ramanujan's second approximation is used to estimate the ellipse circumference. The
circumference is then scaled back to the original image resolution and multiplied by
the HC18 pixel spacing in millimetres per pixel. This matters because the pixel
spacing metadata belongs to the original image, not the resized model input.

Dice and IoU are used to summarize segmentation overlap:

```text
Dice = 2 * intersection / (predicted area + reference area)
IoU  = intersection / union
```

Correlation and regression show how the measurements track each other, while
Bland-Altman bias and limits of agreement show systematic differences and how much
individual measurements vary. A high correlation alone does not mean the two
methods agree well.

## Reported results

These numbers come from an earlier project run. They are included as reference values,
but the model, the split files, the evaluation CSV, and the stats report are not
currently committed to this repository. Re-run the pipeline if you want to verify the
results in your own environment.

### Segmentation

Reported held-out evaluation results:

| Metric | Result |
|---|---:|
| Mean Dice | 0.9662 |
| Dice standard deviation | 0.0327 |
| Mean IoU | 0.9362 |
| IoU standard deviation | 0.0548 |

### Head circumference

Reported HC measurement results:

| Metric | Result |
|---|---:|
| Mean absolute error | 3.96 mm |
| Median absolute error | 2.86 mm |
| RMSE | 5.40 mm |
| Mean absolute percentage error | 2.65% |
| Pearson correlation | 0.9978 |
| R-squared | 0.9956 |

Reported regression fit:

```text
predicted_hc = 1.0017 * true_hc + 2.8285
```

Reported Bland-Altman summary:

- Mean bias: `+3.14 mm`
- Standard deviation of differences: `4.41 mm`
- 95% limits of agreement: `-5.51 mm` to `+11.79 mm`

The positive bias means the model tended to overestimate HC in that run. The high
correlation shows the predictions tracked the reference values closely, but it does
not by itself prove agreement for individual images.

### Example segmentation results

The five highest-Dice cases from the held-out validation split, showing the
original ultrasound, the ground-truth skull outline, and the model's predicted
outline:

![Top 5 segmentation results](figures/readme_top5_grid.png)

| Image | Dice |
|---|---:|
| 702_HC.png | 0.9955 |
| 695_HC.png | 0.9953 |
| 710_HC.png | 0.9952 |
| 703_HC.png | 0.9950 |
| 752_HC.png | 0.9950 |

### Result-count note

The old result summary mentions both 806 labelled images and split sizes of 701
training, 149 validation, and 149 test images. Those numbers add up to 999 images,
which does not match the 806-image dataset. The current code uses 15% validation and
15% test splits, so for 806 images you would expect roughly 566 training, 120
validation, and 120 test images. Treat the values above as historical results until
the original split files or evaluation report are restored and checked.

## Troubleshooting

**Metadata file not found:** make sure the file is exactly at
`data/raw/training_set_pixel_size_and_hc.csv` and that you are running the command
from the project root.

**Images or annotations not found:** make sure the PNG files are directly inside
`data/raw/training_set/`, with names like `000_HC.png` and `000_HC_Annotation.png`.

**TensorFlow does not see a GPU:** run `nvidia-smi` in the same WSL2 terminal, then
check the driver and CUDA setup in [environment_setup.md](environment_setup.md).

**Evaluation says the model or split is missing:** run `python src/train.py` before
`python src/evaluate.py`.

**R cannot find the evaluation CSV:** run `python src/evaluate.py` first. The R
script resolves paths relative to its own location, so it can be called from the
project root as shown above.

## Reproducibility and limitations

The train/validation/test split is deterministic with seed `42`, but neural-network
initialization and GPU execution can still change weights and metrics between runs.
The reported test set is a random held-out part of the labeled HC18 training set, not
the official hidden-label challenge test set. Dataset size, annotation variation,
acquisition angle, and ultrasound quality can all affect performance. Results should
be treated as research evidence, not clinical validation.

## License and citation

The HC18 data is provided by its original authors and hosted on Zenodo. Check the
[dataset record](https://zenodo.org/records/1327317) for licensing and citation rules
before redistributing the data or any derived files.
