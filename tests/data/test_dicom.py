import numpy as np
import pytest

from boxtrust.data.dicom import render_dicom
from conftest import write_dicom

RAMP = np.tile(np.linspace(0, 4095, 50).astype(int), (30, 1))  # dark on the left, bright on the right


def left_and_right(path):
    image, _ = render_dicom(path)
    return image.getpixel((0, 0))[0], image.getpixel((49, 0))[0]


def test_size_and_orientation_are_kept(tmp_path):
    write_dicom(tmp_path / "x.dicom", RAMP)
    image, metadata = render_dicom(tmp_path / "x.dicom")
    assert image.size == (50, 30) and image.mode == "RGB"
    assert (metadata["width"], metadata["height"], metadata["has_window"]) == (50, 30, False)
    assert left_and_right(tmp_path / "x.dicom") == (0, 255)


def test_monochrome1_is_inverted_once(tmp_path):
    write_dicom(tmp_path / "x.dicom", RAMP, photometric="MONOCHROME1")
    assert left_and_right(tmp_path / "x.dicom") == (255, 0)


def test_stored_window_is_applied(tmp_path):
    write_dicom(tmp_path / "x.dicom", RAMP, window=(2048, 400))
    image, metadata = render_dicom(tmp_path / "x.dicom")
    assert metadata["has_window"] and image.getpixel((10, 0))[0] == 0 and image.getpixel((40, 0))[0] == 255


def test_constant_image_is_an_error(tmp_path):
    write_dicom(tmp_path / "x.dicom", np.full((30, 50), 7))
    with pytest.raises(ValueError, match="constant"):
        render_dicom(tmp_path / "x.dicom")
