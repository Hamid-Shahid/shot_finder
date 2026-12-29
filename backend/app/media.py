"""Everything that touches video files: details, audio, frames and preview clips."""

import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from PIL import Image

THUMB_WIDTH = 480


@dataclass
class Frame:
    start: float
    end: float
    image: Image.Image


def _run(args: list[str]) -> str:
    # FFmpeg listens for key presses. Started from a terminal in the background, that makes
    # Linux pause it together with the whole API or worker, so it gets no keyboard.
    result = subprocess.run(
        args, check=False, stdin=subprocess.DEVNULL, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"{args[0]} failed: {result.stderr.strip()[-500:]}")
    return result.stdout


def probe(path: Path) -> dict:
    out = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-show_entries",
            "stream=codec_type,codec_name,pix_fmt",
            "-of",
            "json",
            str(path),
        ]
    )
    data = json.loads(out)
    streams = data.get("streams", [])
    video = next((s for s in streams if s["codec_type"] == "video"), None)
    if video is None:
        raise ValueError("This file has no video track")
    return {
        "duration": float(data["format"].get("duration") or 0),
        "has_audio": any(s["codec_type"] == "audio" for s in streams),
        "video_codec": video["codec_name"],
        "pix_fmt": video.get("pix_fmt"),
    }


def extract_audio(video: Path, out: Path) -> None:
    _run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(video),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(out),
        ]
    )


def _look(image: Image.Image) -> np.ndarray:
    """A tiny grey copy, enough to tell whether two frames look the same."""
    return np.asarray(image.convert("L").resize((32, 18)), dtype=np.float32)


def sample_frames(
    video: Path, every: float, same_difference: float, duration: float
) -> Iterator[Frame]:
    """One frame about every `every` seconds, leaving out frames that look the same.

    Only keyframes are decoded, which is many times faster than decoding everything.
    Cameras and encoders write one at least every few seconds.
    """
    kept: Frame | None = None
    kept_look = None
    last_time = None
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.skip_frame = "NONKEY"
        stream.codec_context.thread_type = "AUTO"
        offset = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
        for raw in container.decode(stream):
            if raw.time is None:
                continue
            time = max(0.0, raw.time - offset)
            if last_time is not None and time - last_time < every:
                continue
            last_time = time
            height = max(2, round(raw.height * THUMB_WIDTH / raw.width))
            image = raw.to_image(width=THUMB_WIDTH, height=height)
            look = _look(image)
            if kept is not None:
                kept.end = time
                if float(np.abs(look - kept_look).mean()) < same_difference:
                    continue
                yield kept
            kept, kept_look = Frame(time, time, image), look
    if kept is not None:
        kept.end = max(kept.end, duration)
        yield kept


def make_clip(video: Path, start: float, length: float, out: Path) -> None:
    """A short MP4 that every browser can play. The original is not changed."""
    info = probe(video)
    tmp = out.with_suffix(".part.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(video),
            "-t",
            f"{length:.3f}",
            "-map",
            "0:v:0",
            *(["-map", "0:a:0"] if info["has_audio"] else []),
            "-vf",
            "scale='min(1280,iw)':-2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ac",
            "2",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
    )
    tmp.replace(out)
