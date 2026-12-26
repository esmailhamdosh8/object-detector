from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

BOX_COLUMNS = ["xmin", "ymin", "xmax", "ymax"]
MIN_BOX_SIDE = 4


def load_raw(csv_path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Download 'Car Object Detection' from Kaggle and place it under data/raw/ (see data/raw/README.md)."
        )

    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in ["image", *BOX_COLUMNS] if c not in df.columns]
    if missing:
        raise ValueError(f"Unexpected columns {list(df.columns)}; expected image, xmin, ymin, xmax, ymax.")
    return df[["image", *BOX_COLUMNS]]


def clean(df, images_dir) -> pd.DataFrame:
    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images folder not found at {images_dir} (see data/raw/README.md).")

    df = df.copy()
    for col in BOX_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["image", *BOX_COLUMNS])
    df["image"] = df["image"].astype(str).str.strip()
    df = df[(df.xmax - df.xmin >= MIN_BOX_SIDE) & (df.ymax - df.ymin >= MIN_BOX_SIDE)]
    df = df[df["image"].map(lambda name: (images_dir / name).is_file())]
    return df.reset_index(drop=True)


def load_dataset(csv_path, images_dir) -> dict:
    df = clean(load_raw(csv_path), images_dir)
    return {
        name: group[BOX_COLUMNS].to_numpy(dtype=float)
        for name, group in df.groupby("image", sort=True)
    }


def split_images(names, seed=42, fractions=(0.70, 0.15, 0.15)):
    if abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must add up to 1")
    names = sorted(names)
    if len(names) < 6:
        raise ValueError(f"need at least 6 annotated images to split, got {len(names)}")
    order = np.random.default_rng(seed).permutation(len(names))
    n_val = max(1, round(fractions[1] * len(names)))
    n_test = max(1, round(fractions[2] * len(names)))
    pick = lambda idx: [names[i] for i in sorted(idx)]
    return pick(order[n_val + n_test:]), pick(order[:n_val]), pick(order[n_val:n_val + n_test])


def load_image(path) -> Image.Image:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")
