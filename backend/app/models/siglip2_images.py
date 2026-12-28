"""Picture search with SigLIP 2, running on this computer."""

import json
from functools import cached_property

import numpy as np
from PIL import Image
from tokenizers import Tokenizer

from .onnx import fetch, normalize, session

MAX_TOKENS = 64


class SiglipImageEmbedder:
    def __init__(self, model: str):
        self.name = f"siglip2:{model}"
        self._repo = model

    # Searching needs only the words half and indexing only the pictures half,
    # so each is loaded when first used.
    @cached_property
    def _vision(self):
        return session(self._repo, "onnx/vision_model.onnx")

    @cached_property
    def _text(self):
        return session(self._repo, "onnx/text_model_int8.onnx")

    @cached_property
    def _size(self) -> int:
        with open(fetch(self._repo, "preprocessor_config.json")) as f:
            return json.load(f)["size"]["height"]

    @cached_property
    def _tokenizer(self) -> Tokenizer:
        tokenizer = Tokenizer.from_file(fetch(self._repo, "tokenizer.json"))
        tokenizer.enable_truncation(MAX_TOKENS)
        tokenizer.enable_padding(length=MAX_TOKENS, pad_id=0, pad_token="<pad>")
        return tokenizer

    def _pixels(self, image: Image.Image) -> np.ndarray:
        resized = image.convert("RGB").resize((self._size, self._size), Image.Resampling.BILINEAR)
        return (np.asarray(resized, dtype=np.float32) / 127.5 - 1.0).transpose(2, 0, 1)

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        pixels = np.stack([self._pixels(i) for i in images])
        return normalize(self._vision.run(["pooler_output"], {"pixel_values": pixels})[0])

    def embed_query(self, query: str) -> np.ndarray:
        # SigLIP 2 was trained on lowercase text.
        ids = np.array([self._tokenizer.encode(query.lower()).ids], dtype=np.int64)
        return normalize(self._text.run(["pooler_output"], {"input_ids": ids})[0])[0]
