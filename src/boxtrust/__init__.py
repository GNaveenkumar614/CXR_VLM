"""boxtrust: does a drawn box make a chest X-ray claim more trustworthy?"""
import hashlib
from pathlib import Path


def code_version() -> str:
    """Short fingerprint of this package's source, saved with every record.

    Kaggle has no git history, so a commit hash is not available there. Line endings are
    normalised so that Windows and Linux copies of the same code give the same value.
    """
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py"), key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:12]
