"""Rates how well a text answers a search with BGE Reranker v2 M3, running on this computer.

It covers the same 100+ languages as BGE-M3.
"""

from functools import cached_property

import numpy as np
from tokenizers import Tokenizer

from .onnx import fetch, session

# Longer texts take more time and rate worse, because most of their words are about other things.
MAX_TOKENS = 128


class BgeMatchChecker:
    def __init__(self, model: str):
        self._repo = model

    @cached_property
    def _session(self):
        return session(self._repo, "onnx/model_int8.onnx")

    @cached_property
    def _tokenizer(self) -> Tokenizer:
        tokenizer = Tokenizer.from_file(fetch(self._repo, "tokenizer.json"))
        # Shortens the text first, and the search only when it is very long.
        tokenizer.enable_truncation(MAX_TOKENS, strategy="longest_first")
        return tokenizer

    def check(self, query: str, texts: list[str]) -> list[float]:
        # One at a time. Together would be slightly faster, but in this small version of the model
        # the texts then change each other's scores.
        return [self._score(query, text) for text in texts]

    def _score(self, query: str, text: str) -> float:
        encoded = self._tokenizer.encode(query, text)
        inputs = {
            "input_ids": np.array([encoded.ids], dtype=np.int64),
            "attention_mask": np.array([encoded.attention_mask], dtype=np.int64),
        }
        return float(self._session.run(None, inputs)[0][0, 0])
