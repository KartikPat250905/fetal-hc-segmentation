"""
Train the U-Net on HC18.

    python src/train.py
    python src/train.py --epochs 50 --batch-size 16

Saves:
    models/best_unet.keras         (best val_dice checkpoint)
    figures/training_curves.png     (loss + dice over epochs)
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf

from data_loader import load_metadata, make_dataset, train_val_test_split
from unet_model import build_unet, bce_dice_loss, dice_coefficient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
FIG_DIR = PROJECT_ROOT / "figures"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--base-filters", type=int, default=32)
    return p.parse_args()


def main():
    args = parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print(f"GPUs visible: {tf.config.list_physical_devices('GPU')}")

    df = load_metadata("training")
    train_files, val_files, test_files = train_val_test_split(df)
    print(f"train/val/test: {len(train_files)}/{len(val_files)}/{len(test_files)}")

    # Save the split so evaluate.py and the R analysis use the exact same
    # held-out set we trained against (reproducibility — don't re-split later).
    import pandas as pd
    pd.DataFrame({"filename": train_files}).to_csv(PROJECT_ROOT / "data/processed/train_split.csv", index=False)
    pd.DataFrame({"filename": val_files}).to_csv(PROJECT_ROOT / "data/processed/val_split.csv", index=False)
    pd.DataFrame({"filename": test_files}).to_csv(PROJECT_ROOT / "data/processed/test_split.csv", index=False)

    train_ds = make_dataset(train_files, split="training", batch_size=args.batch_size, shuffle=True)
    val_ds = make_dataset(val_files, split="training", batch_size=args.batch_size, shuffle=False)

    model = build_unet(input_size=256, base_filters=args.base_filters)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=bce_dice_loss,
        metrics=[dice_coefficient],
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(MODELS_DIR / "best_unet.keras"),
            monitor="val_dice_coefficient",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_dice_coefficient",
            mode="max",
            patience=12,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_dice_coefficient",
            mode="max",
            factor=0.5,
            patience=6,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    # Plot training curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="val")
    axes[0].set_title("Loss (BCE + Dice)")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    axes[1].plot(history.history["dice_coefficient"], label="train")
    axes[1].plot(history.history["val_dice_coefficient"], label="val")
    axes[1].set_title("Dice coefficient")
    axes[1].set_xlabel("epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "training_curves.png", dpi=150)
    print(f"\nSaved training curves to {FIG_DIR / 'training_curves.png'}")
    print(f"Best model saved to {MODELS_DIR / 'best_unet.keras'}")

    best_val_dice = max(history.history["val_dice_coefficient"])
    print(f"Best val Dice: {best_val_dice:.4f}")


if __name__ == "__main__":
    main()
