"""Pack the package and configs into dist/boxtrust_bundle.zip, to upload as a private Kaggle dataset.

Usage: python scripts/build_kaggle_bundle.py
Contains code and settings only: never data, results or tokens.
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boxtrust import code_version  # noqa: E402


def build(target: Path) -> Path:
    files = sorted([*(ROOT / "src" / "boxtrust").rglob("*.py"), *(ROOT / "configs").glob("*.yaml")])
    target.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(ROOT).as_posix())
    return target


if __name__ == "__main__":
    print(f"Wrote {build(ROOT / 'dist' / 'boxtrust_bundle.zip')}, code version {code_version()}")
