"""Turns the names in config.yaml into models.

To add a provider: write one file that follows base.py, then add one line here.
Imports happen inside the functions so only the chosen provider is loaded.
"""

import ctypes
import gc
import sys
from functools import lru_cache

from ..config import get_config, get_settings
from .base import (
    FaceFinder,
    FaceRecognizer,
    ImageEmbedder,
    LanguageDetector,
    MatchChecker,
    SearchReader,
    TextEmbedder,
    Transcriber,
)


def _gemini(cfg):
    from .gemini_reader import GeminiSearchReader

    return GeminiSearchReader(cfg.model, get_settings().gemini_api_key.get_secret_value())


def _indic_conformer(cfg):
    from .nemo_speech import NemoTranscriber

    return NemoTranscriber(cfg.model, "nemo-conformer-ctc", ["model.int8.onnx"])


def _parakeet(cfg):
    from .nemo_speech import NemoTranscriber

    files = ["encoder-model.int8.onnx", "decoder_joint-model.int8.onnx"]
    return NemoTranscriber(cfg.model, "nemo-conformer-tdt", files)


def _whisper_language(cfg):
    from .whisper_language import WhisperLanguageDetector

    return WhisperLanguageDetector(cfg.model)


def _siglip2(cfg):
    from .siglip2_images import SiglipImageEmbedder

    return SiglipImageEmbedder(cfg.model)


def _bge_m3(cfg):
    from .bge_m3_text import BgeM3TextEmbedder

    return BgeM3TextEmbedder(cfg.model)


def _bge_reranker(cfg):
    from .bge_reranker import BgeMatchChecker

    return BgeMatchChecker(cfg.model)


def _yunet(cfg):
    from .yunet_faces import YunetFaceFinder

    return YunetFaceFinder(cfg.model)


def _auraface(cfg):
    from .auraface import AuraFaceRecognizer

    return AuraFaceRecognizer(cfg.model)


SEARCH_READER = {"gemini": _gemini}
SPEECH = {"indic_conformer": _indic_conformer, "parakeet": _parakeet}
LANGUAGE = {"whisper_language": _whisper_language}
IMAGE_SEARCH = {"siglip2": _siglip2}
TEXT_SEARCH = {"bge_m3": _bge_m3}
MATCH_CHECK = {"bge_reranker": _bge_reranker}
FACE_FINDER = {"yunet": _yunet}
FACE_RECOGNITION = {"auraface": _auraface}


def _build(providers: dict, cfg):
    if cfg.provider not in providers:
        raise ValueError(f"Unknown provider '{cfg.provider}'. Available: {', '.join(providers)}")
    return providers[cfg.provider](cfg)


@lru_cache(maxsize=1)
def search_reader() -> SearchReader | None:
    """None without a key or without a line in config.yaml. Then only the rules in query.py read a
    search."""
    cfg, key = get_config().search_reader, get_settings().gemini_api_key
    return _build(SEARCH_READER, cfg) if cfg and key and key.get_secret_value() else None


@lru_cache(maxsize=1)
def hindi_speech() -> Transcriber:
    return _build(SPEECH, get_config().hindi_speech)


@lru_cache(maxsize=1)
def english_speech() -> Transcriber:
    return _build(SPEECH, get_config().english_speech)


@lru_cache(maxsize=1)
def language_detector() -> LanguageDetector:
    return _build(LANGUAGE, get_config().language_detector)


@lru_cache(maxsize=1)
def image_embedder() -> ImageEmbedder:
    return _build(IMAGE_SEARCH, get_config().image_search)


@lru_cache(maxsize=1)
def text_embedder() -> TextEmbedder:
    return _build(TEXT_SEARCH, get_config().text_search)


@lru_cache(maxsize=1)
def match_checker() -> MatchChecker:
    return _build(MATCH_CHECK, get_config().match_check)


@lru_cache(maxsize=1)
def face_finder() -> FaceFinder:
    return _build(FACE_FINDER, get_config().face_finder)


@lru_cache(maxsize=1)
def face_recognizer() -> FaceRecognizer:
    return _build(FACE_RECOGNITION, get_config().face_recognition)


def release_models() -> None:
    """Free memory between indexing stages, so only the models of one stage are loaded."""
    speech = (hindi_speech, english_speech, language_detector)
    faces = (face_finder, face_recognizer)
    for loader in (*speech, *faces, image_embedder, text_embedder, match_checker):
        loader.cache_clear()
    gc.collect()
    if sys.platform == "linux":
        # Python keeps freed memory for itself. This gives it back to the computer.
        ctypes.CDLL(None).malloc_trim(0)
