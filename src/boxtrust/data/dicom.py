"""DICOM file -> 8-bit image that a vision-language model can read."""
import numpy as np
import pydicom
from PIL import Image

try:
    from pydicom.pixels import apply_modality_lut, apply_voi_lut
except ImportError:  # pydicom < 3
    from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut


def render_dicom(path) -> tuple[Image.Image, dict]:
    """Return an RGB image and its metadata.

    Applies the stored display window if there is one and inverts MONOCHROME1, so bone is
    always bright. Keeps the original size and never flips or crops, so reader boxes still fit.
    """
    ds = pydicom.dcmread(path)
    pixels = apply_voi_lut(apply_modality_lut(ds.pixel_array, ds), ds).astype(np.float32)
    if pixels.ndim != 2:
        raise ValueError(f"expected one greyscale frame, got shape {pixels.shape}")
    low, high = float(pixels.min()), float(pixels.max())
    if high <= low:
        raise ValueError("image is constant")
    pixels = (pixels - low) / (high - low)
    photometric = str(ds.PhotometricInterpretation)
    if photometric == "MONOCHROME1":
        pixels = 1.0 - pixels
    elif photometric != "MONOCHROME2":
        raise ValueError(f"unexpected photometric interpretation {photometric}")
    image = Image.fromarray((pixels * 255).round().astype(np.uint8)).convert("RGB")
    return image, {"width": image.width, "height": image.height, "photometric": photometric,
                   "has_window": "WindowCenter" in ds or "VOILUTSequence" in ds}
