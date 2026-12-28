"""Speech to text with models made with NVIDIA NeMo, running on this computer.

- IndicConformer, by AI4Bharat, for Hindi. It writes English words in Hindi letters, by sound.
- Parakeet, by NVIDIA, for English.
"""

import math
from collections.abc import Iterator
from functools import cached_property
from pathlib import Path

import numpy as np
import onnx_asr
import onnxruntime as ort

from .audio import RATE
from .base import SpeechSegment
from .onnx import CPU_THREADS, fetch

# A line ends at a pause this long, or at the next word once it is this long.
PAUSE_S = 0.6
LONG_LINE_S = 8.0
# No word is shorter than this, and the models write nonsense for it.
SHORTEST_S = 0.1


def split_lines(
    tokens: list[str], times: list[float], logprobs: list[float], end: float
) -> Iterator[SpeechSegment]:
    """Cuts one stretch of speech into short lines, always between words."""
    text, start, last = "", 0.0, 0.0
    sure: list[float] = []

    def line(line_end: float) -> SpeechSegment:
        return SpeechSegment(start, line_end, text.strip(), math.exp(sum(sure) / len(sure)))

    for token, time, logprob in zip(tokens, times, logprobs):
        new_word = token.startswith(" ")
        if text.strip() and new_word and (time - last >= PAUSE_S or time - start >= LONG_LINE_S):
            yield line(last + 0.2)
            text, sure = "", []
        if not text.strip():
            start = time
        # Parakeet writes this where it learned from censored text, inside swear words.
        text += token.replace("<unk>", "*")
        sure.append(logprob)
        last = time
    if text.strip():
        yield line(min(last + 0.2, end))


class NemoTranscriber:
    def __init__(self, repo: str, kind: str, files: list[str]):
        """`kind` is the name that the onnx-asr package gives to this type of model."""
        self._repo, self._kind, self._files = repo, kind, files

    @cached_property
    def _model(self):
        files = [Path(fetch(self._repo, f)) for f in [*self._files, "vocab.txt", "config.json"]]
        options = ort.SessionOptions()
        options.intra_op_num_threads = CPU_THREADS
        options.enable_cpu_mem_arena = False
        return onnx_asr.load_model(
            self._kind, files[0].parent, quantization="int8", sess_options=options
        ).with_timestamps()

    def hear(self, speech: np.ndarray) -> Iterator[SpeechSegment]:
        if len(speech) < SHORTEST_S * RATE:
            return
        heard = self._model.recognize(speech, sample_rate=RATE)
        yield from split_lines(heard.tokens, heard.timestamps, heard.logprobs, len(speech) / RATE)
