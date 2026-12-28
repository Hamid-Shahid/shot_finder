"""Meaning-based text search with BGE-M3, running on this computer.

It covers 100+ languages, so an English search can find Hindi or Urdu speech.
"""

from functools import cached_property

import numpy as np
from tokenizers import Tokenizer

from .onnx import fetch, normalize, session

MAX_TOKENS = 512


class BgeM3TextEmbedder:
    def __init__(self, model: str):
        self.name = f"bge_m3:{model}"
        self._repo = model

    @cached_property
    def _session(self):
        return session(self._repo, "onnx/model_int8.onnx")

    @cached_property
    def _tokenizer(self) -> Tokenizer:
        tokenizer = Tokenizer.from_file(fetch(self._repo, "tokenizer.json"))
        tokenizer.enable_truncation(MAX_TOKENS)
        tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        return tokenizer

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        encoded = self._tokenizer.encode_batch(texts)
        inputs = {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
        }
        # The first token's vector stands for the whole text.
        return normalize(self._session.run(None, inputs)[0][:, 0])

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]
