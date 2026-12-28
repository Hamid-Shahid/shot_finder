from .base import VideoSource
from .local_folder import LocalFolder

KINDS = {"local_folder": LocalFolder}


def open_source(kind: str, location: str) -> VideoSource:
    return KINDS[kind](location)
