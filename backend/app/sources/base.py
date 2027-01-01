"""The interface for places videos come from. Google Drive will follow the same one."""

from collections.abc import Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass
class SourceFile:
    key: str
    filename: str
    size_bytes: int
    fingerprint: str


class FileGone(FileNotFoundError):
    """The source is there, but this file is not in it any more."""


class VideoSource(Protocol):
    def list_files(self) -> Iterator[SourceFile]: ...

    def fingerprint(self, key: str) -> str:
        """The same as in list_files, as the file is now."""
        ...

    def open_local(self, key: str) -> AbstractContextManager[Path]:
        """Give a readable path to the video, or raise FileGone. Drive will download to a temporary
        file here."""
        ...
