"""Radiologist labels from the VinBigData train.csv.

One row is one box drawn by one reader; "No finding" rows have no box. Coordinates are in pixels.
"""
from pathlib import Path

import pandas as pd

from boxtrust.findings import FINDINGS, NO_FINDING
from boxtrust.geometry import Box

COMPETITION = "vinbigdata-chest-xray-abnormalities-detection"
BOX_COLUMNS = ["x_min", "y_min", "x_max", "y_max"]
COLUMNS = ["image_id", "class_name", "rad_id", *BOX_COLUMNS]


def find_competition_dir(root="/kaggle/input") -> Path:
    """Locate the folder with train.csv and train/, without walking through 18,000 files."""
    for path in (Path(root) / COMPETITION, Path(root) / "competitions" / COMPETITION):
        if (path / "train.csv").is_file() and (path / "train").is_dir():
            return path
    raise FileNotFoundError(
        f"Competition data not found under {root}. In the notebook sidebar choose "
        "Add Input -> Competitions -> VinBigData Chest X-ray Abnormalities Detection.")


def load_labels(csv_path) -> pd.DataFrame:
    labels = pd.read_csv(csv_path)
    if missing := set(COLUMNS) - set(labels.columns):
        raise ValueError(f"{csv_path}: missing columns {sorted(missing)}")
    if missing := {*FINDINGS, NO_FINDING} - set(labels["class_name"]):
        raise ValueError(f"{csv_path}: class names differ from what we expect, missing {sorted(missing)}")
    return labels[COLUMNS]


def count_reader_votes(labels: pd.DataFrame) -> pd.DataFrame:
    """image_id x class table: how many different readers marked each class (0 to 3)."""
    pairs = labels[["image_id", "class_name", "rad_id"]].drop_duplicates()
    return pairs.groupby(["image_id", "class_name"]).size().unstack(fill_value=0)


def reader_boxes(image_labels: pd.DataFrame, finding: str, width: int, height: int) -> dict[str, list[Box]]:
    """{reader: normalised boxes} for one image and one finding."""
    rows = image_labels[(image_labels["class_name"] == finding) & image_labels["x_min"].notna()]
    return {reader: [(x0 / width, y0 / height, x1 / width, y1 / height)
                     for x0, y0, x1, y1 in group[BOX_COLUMNS].itertuples(index=False)]
            for reader, group in rows.groupby("rad_id")}
