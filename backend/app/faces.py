"""Finds the faces in a video and cuts them out, ready to be recognised."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import media
from .config import get_config
from .models import registry
from .models.base import Face

# Raise this when the way faces are found or grouped changes, so that videos are done again.
VERSION = 2

# Pictures wider than this are made smaller first. It saves time and loses no useful face.
WIDEST = 1920
# Where the eyes, nose and corners of the mouth must be in a face of 112 x 112 pixels.
# All common face recognition models are trained on faces in this position.
FACE_SIZE = 112
_POINTS = np.array([[38.3, 51.7], [73.5, 51.5], [56.0, 71.7], [41.5, 92.4], [70.7, 92.2]])


@dataclass
class Seen:
    """One face in one picture of the video."""

    time: float
    box: tuple[float, float, float, float]
    """Left, top, width and height, as parts of the picture."""
    clear: float
    vector: np.ndarray
    person: Image.Image
    portrait: Image.Image


def find_faces(
    video: Path, every: float, cuts: list[media.Cut]
) -> Iterator[tuple[float, list[Seen]]]:
    """The time of each picture that was looked at, and the faces in it. These must be the same
    pictures as for picture search, to know who is in them."""
    cfg = get_config().faces
    for time, _, raw in media.pictures(video, every, cuts):
        image = media.upright(raw, WIDEST)
        found = [
            f
            for f in registry.face_finder().find(image)
            if min(f.box[2:]) >= cfg.smallest and f.sure >= cfg.sure and _is_inside(f, image)
        ]
        yield time, [_look_closer(image, time, f) for f in found]


def _is_inside(face: Face, image: Image.Image) -> bool:
    """At least the middle of the face must be in the picture."""
    left, top, width, height = face.box
    return 0 < left + width / 2 < image.width and 0 < top + height / 2 < image.height


def _look_closer(image: Image.Image, time: float, face: Face) -> Seen:
    straight = straighten(image, face.points)
    left, top, width, height = face.box
    size = np.array([image.width, image.height] * 2)
    return Seen(
        time=time,
        box=tuple((np.array(face.box) / size).tolist()),
        clear=sharpness(straight),
        vector=registry.face_recognizer().embed_faces([straight])[0],
        # From the hair to about the waist, for clothes and what the hands do.
        person=_cut(
            image, left - width, top - 0.4 * height, left + 2 * width, top + 4.2 * height, 320
        ),
        portrait=_cut(
            image,
            left - 0.3 * width,
            top - 0.3 * height,
            left + 1.3 * width,
            top + 1.3 * height,
            160,
        ),
    )


def _cut(image: Image.Image, left, top, right, bottom, largest: int) -> Image.Image:
    box = (
        max(0, round(left)),
        max(0, round(top)),
        min(image.width, round(right)),
        min(image.height, round(bottom)),
    )
    part = image.crop(box)
    part.thumbnail((largest, largest))
    return part


def straighten(image: Image.Image, points: np.ndarray) -> Image.Image:
    """Turns, moves and resizes the picture so that the face is in the usual position."""
    # Finds the turn (a, b) and the move (x, y) that fit the five points best.
    sums = np.zeros((10, 4))
    sums[0::2] = np.c_[_POINTS[:, 0], -_POINTS[:, 1], np.ones(5), np.zeros(5)]
    sums[1::2] = np.c_[_POINTS[:, 1], _POINTS[:, 0], np.zeros(5), np.ones(5)]
    a, b, x, y = np.linalg.lstsq(sums, points.reshape(-1), rcond=None)[0]
    scale = float(np.hypot(a, b))
    if scale > 2:
        # A big face: shrink it first, or most of its pixels would be skipped.
        # Only the part around the face, because shrinking a whole picture is slow.
        middle, reach = points.mean(axis=0), 2 * FACE_SIZE * scale
        left, top = np.maximum(0, np.floor(middle - reach)).astype(int)
        right, bottom = np.minimum(image.size, np.ceil(middle + reach)).astype(int)
        part = image.crop((left, top, right, bottom))
        size = (max(1, round(part.width / scale)), max(1, round(part.height / scale)))
        image = part.resize(size, Image.Resampling.BOX)
        a, b, x, y = a / scale, b / scale, (x - left) / scale, (y - top) / scale
    return image.transform(
        (FACE_SIZE, FACE_SIZE),
        Image.Transform.AFFINE,
        (a, -b, x, b, a, y),
        Image.Resampling.BILINEAR,
    )


def sharpness(face: Image.Image) -> float:
    """About 0.05 for a blurry face and 0.2 for a sharp one, in good and in bad light."""
    grey = np.asarray(face.convert("L"), dtype=np.float32)[15:105, 15:97]
    edges = (
        4 * grey[1:-1, 1:-1] - grey[:-2, 1:-1] - grey[2:, 1:-1] - grey[1:-1, :-2] - grey[1:-1, 2:]
    )
    # The middle one of 16 parts. The sharp shoulder of somebody in front fills only a few.
    parts = edges.reshape(4, 22, 4, 20).std(axis=(1, 3))
    return float(np.median(parts) / (grey.std() + 8))
