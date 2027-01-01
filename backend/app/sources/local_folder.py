"""Videos in a folder on this computer. Files are only ever read."""

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .base import FileGone, SourceFile

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    ".webm",
    ".m4v",
    ".mts",
    ".m2ts",
    ".mpg",
    ".mpeg",
    ".3gp",
}
_SAMPLE = 1024 * 1024


def fingerprint(path: Path) -> str:
    """Size plus the first, middle and last megabyte. Reading whole videos would be too slow."""
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    with path.open("rb") as f:
        for offset in (0, max(0, size // 2), max(0, size - _SAMPLE)):
            f.seek(offset)
            digest.update(f.read(_SAMPLE))
    return digest.hexdigest()


class LocalFolder:
    def __init__(self, location: str):
        self.root = Path(location).resolve()

    def list_files(self) -> Iterator[SourceFile]:
        if not self.root.is_dir():
            raise FileNotFoundError(f"Folder not found: {self.root}")
        for path in sorted(self.root.rglob("*")):
            hidden = any(part.startswith(".") for part in path.relative_to(self.root).parts)
            if hidden or path.suffix.lower() not in VIDEO_EXTENSIONS or not path.is_file():
                continue
            yield SourceFile(
                key=str(path.relative_to(self.root)),
                filename=path.name,
                size_bytes=path.stat().st_size,
                fingerprint=fingerprint(path),
            )

    def fingerprint(self, key: str) -> str:
        with self.open_local(key) as path:
            return fingerprint(path)

    @contextmanager
    def open_local(self, key: str) -> Iterator[Path]:
        path = (self.root / key).resolve()
        # Never serve anything outside the folder the user chose.
        if not path.is_relative_to(self.root):
            raise PermissionError("Path is outside the chosen folder")
        if not self.root.is_dir():
            raise FileNotFoundError(f"Folder not found: {self.root}")
        if not path.is_file():
            raise FileGone(f"Video not found: {path.name}")
        yield path
