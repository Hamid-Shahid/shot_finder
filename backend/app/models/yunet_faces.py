"""Finds faces in a picture with YuNet, a tiny and fast model from OpenCV (MIT license)."""

from functools import cached_property

import numpy as np
from PIL import Image

from .base import Face, overlap
from .onnx import session

# The model only takes pictures of this size. It sees faces from about 10 pixels wide in them.
SIZE = 640
STEPS = (8, 16, 32)
SURE = 0.6
# Two boxes that share more than this are the same face, found twice.
SAME_FACE = 0.3


class YunetFaceFinder:
    def __init__(self, model: str):
        self._repo = model

    @cached_property
    def _session(self):
        return session(self._repo, "face_detection_yunet_2023mar.onnx")

    def find(self, image: Image.Image) -> list[Face]:
        scale = min(SIZE / image.width, SIZE / image.height)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        small = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
        pixels = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
        pixels[: small.height, : small.width] = np.asarray(small)[:, :, ::-1]  # Blue first.
        names = [f"{part}_{step}" for step in STEPS for part in ("cls", "obj", "bbox", "kps")]
        out = self._session.run(names, {"input": pixels.transpose(2, 0, 1)[None]})
        faces = []
        for i, step in enumerate(STEPS):
            faces += _read(step, *(part[0] for part in out[4 * i : 4 * i + 4]), scale)
        faces.sort(key=lambda f: -f.sure)
        kept: list[Face] = []
        for face in faces:
            if all(overlap(face.box, k.box) < SAME_FACE for k in kept):
                kept.append(face)
        return kept


def _read(step: int, cls, obj, boxes, points, scale: float) -> list[Face]:
    """The model answers for every spot of a grid. This keeps the spots with a face."""
    sure = np.sqrt(np.clip(cls[:, 0], 0, 1) * np.clip(obj[:, 0], 0, 1))
    faces = []
    for i in np.flatnonzero(sure >= SURE):
        spot = np.array([i % (SIZE // step), i // (SIZE // step)])
        middle = (spot + boxes[i, :2]) * step
        size = np.exp(boxes[i, 2:]) * step
        box = np.concatenate([middle - size / 2, size]) / scale
        where = (points[i].reshape(5, 2) + spot) * step / scale
        faces.append(Face(tuple(box.tolist()), where, float(sure[i])))
    return faces
