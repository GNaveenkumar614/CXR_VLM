"""Shared test data: made-up labels, DICOM files and a small dataset folder. No real X-rays."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

from boxtrust.config import load_config
from boxtrust.data.labels import COLUMNS, COMPETITION
from boxtrust.findings import FINDINGS, NO_FINDING

matplotlib.use("Agg")
ROOT = Path(__file__).parents[1]


def make_labels(n_images=400, seed=0) -> pd.DataFrame:
    """Every third image is abnormal; each reader sees its finding with probability 0.85."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_images):
        image_id = f"{i:032x}"
        for reader in ("R1", "R2", "R3"):
            finding = FINDINGS[(i // 3) % len(FINDINGS)]
            if i % 3 == 0 and rng.random() < 0.85:
                rows += [(image_id, finding, reader, 10, 20, 50, 60)] * 2  # two boxes, still one vote
            else:
                rows.append((image_id, NO_FINDING, reader, np.nan, np.nan, np.nan, np.nan))
    return pd.DataFrame(rows, columns=COLUMNS)


def write_dicom(path, pixels, photometric="MONOCHROME2", window=None) -> None:
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.1"
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    if window:
        ds.WindowCenter, ds.WindowWidth = window
    ds.PixelData = pixels.astype("<u2").tobytes()
    ds.save_as(path, enforce_file_format=True)


@pytest.fixture(scope="session")
def labels():
    return make_labels()


@pytest.fixture(scope="session")
def config():
    return load_config(ROOT / "configs" / "pilot.yaml")


@pytest.fixture
def kaggle(tmp_path):
    """A small copy of the Kaggle folder layout with 60 synthetic images, 80 high and 64 wide."""
    data = tmp_path / "input" / "competitions" / COMPETITION
    (data / "train").mkdir(parents=True)
    (tmp_path / "working").mkdir()
    labels = make_labels(180)
    labels.to_csv(data / "train.csv", index=False)
    rng = np.random.default_rng(1)
    for k, image_id in enumerate(labels["image_id"].unique()):
        pixels = rng.integers(0, 4000, (80, 64))
        pixels[0, 0], pixels[1, 1], pixels[1, 2] = (k % 3) * 16 + 160, 0, 4095  # the stand-in model reads [0, 0]
        write_dicom(data / "train" / f"{image_id}.dicom", pixels)
    return tmp_path
