"""Recognises faces with AuraFace from fal. Free for business use (Apache 2.0 license), unlike most
face models. The other models in its download folder are not free for that, so only one is used."""

from functools import cached_property

import numpy as np
from PIL import Image

from .onnx import normalize, session


class AuraFaceRecognizer:
    def __init__(self, model: str):
        self._repo = model

    @cached_property
    def _session(self):
        return session(self._repo, "glintr100.onnx")

    def embed_faces(self, faces: list[Image.Image]) -> np.ndarray:
        pixels = np.stack([np.asarray(f.convert("RGB"), dtype=np.float32) for f in faces])
        pixels = (pixels.transpose(0, 3, 1, 2) - 127.5) / 127.5
        return normalize(self._session.run(None, {"data": pixels})[0])
