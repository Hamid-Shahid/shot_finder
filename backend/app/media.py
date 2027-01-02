"""Everything that touches video files: details, audio, frames and preview clips."""

import json
import math
import re
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import av
import numpy as np
from PIL import Image

# Raise this when other pictures are taken from a video, so that videos are read again.
VERSION = 2

THUMB_WIDTH = 480
THREADS = 8
# How much must change at once to call it a cut, from 0 to 1. Checked by eye: from 0.15 on all are
# real cuts. From 0.1 to 0.15 most are, often in the dark, and the others do no harm: pictures that
# look the same are left out later.
CUT = 0.1
# Shorter than this it is an effect or a flash. Right after a cut, the picture can still be part of one.
SHORTEST_SHOT_S = 0.5
# Many quick changes that go on for longer are quick shots.
LONGEST_EFFECT_S = 1.0
# The first picture of a shot is taken at most this long after its start.
FIRST_PICTURE_S = 2.0
# At fewer pictures a second than this, every one of them counts.
FLUENT_FPS = 15
ROUNDING_S = 0.002
# So close to the end of a shot, a picture can be the next shot: in some old files times are not exact.
EDGE_S = 0.1


@dataclass
class Frame:
    start: float
    end: float  # where the next one starts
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


class Cut(NamedTuple):
    end: float
    """Where the shot before it ends."""
    start: float
    """Where the next shot starts. That is later when there is an effect between them."""


def find_cuts(video: Path) -> Iterator[Cut]:
    """Where the shots change, from early to late."""
    cut: Cut | None = None
    for time in _sudden_changes(video):
        # In an effect between two shots everything changes a few times.
        if cut and time - cut.start < SHORTEST_SHOT_S and time - cut.end < LONGEST_EFFECT_S:
            cut = Cut(cut.end, time)
            continue
        if cut:
            yield cut
        cut = Cut(time, time)
    if cut:
        yield cut


def _sudden_changes(video: Path) -> Iterator[float]:
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        offset = _offset(stream)
        fluent = (stream.average_rate or 0) >= FLUENT_FPS
    small = "scale=320:-2:flags=fast_bilinear"
    # Times are counted in millionths of a second, because FFmpeg shortens times with a point.
    find = f"{small},select='gt(scene,{CUT})',settb=AVTB,metadata=print:file=-:direct=1"
    command = ["ffmpeg", "-v", "error", "-threads", str(THREADS), "-copyts"]
    if fluent:
        # Frames that no other frame needs are left out. That is faster and finds the same cuts.
        command += ["-skip_frame", "noref"]
    command += ["-skip_loop_filter", "all", "-i", str(video)]
    command += ["-map", "0:v:0", "-vf", find, "-f", "null", "-"]
    with (
        tempfile.TemporaryFile("w+") as errors,
        subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors, text=True
        ) as ffmpeg,
    ):
        try:
            for line in ffmpeg.stdout:
                if found := re.search(r"\bpts:(-?\d+)", line):
                    yield max(0.0, int(found[1]) / 1_000_000 - offset)
        except BaseException:
            ffmpeg.kill()
            raise
        if ffmpeg.wait() != 0:
            errors.seek(0)
            raise RuntimeError(f"ffmpeg failed: {errors.read().strip()[-500:]}")


def _offset(stream: av.VideoStream) -> float:
    return float(stream.start_time * stream.time_base) if stream.start_time else 0.0


def keyframes(video: Path) -> Iterator[tuple[float, av.VideoFrame]]:
    """Pictures with their time. Only keyframes are decoded, which is many times faster than
    decoding everything. Cameras and encoders write one at least every few seconds."""
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.skip_frame = "NONKEY"
        stream.codec_context.thread_type = "AUTO"
        for time, raw in _decode(container, stream, _offset(stream)):
            yield max(0.0, time), raw


class Picture(NamedTuple):
    time: float
    start: float
    """Where its shot starts. A long shot has more pictures: the later ones start at their time."""
    raw: av.VideoFrame


class _Shot(NamedTuple):
    start: float
    end: float

    @property
    def settled(self) -> float:
        """From here on, the picture is no longer part of an effect."""
        return self.start + min(SHORTEST_SHOT_S, (self.end - self.start) / 2)

    @property
    def wanted(self) -> float:
        return self.start + min(FIRST_PICTURE_S, self.end - self.start) / 2

    @property
    def latest(self) -> float:
        return min(self.start + FIRST_PICTURE_S, self.end - EDGE_S)


def pictures(video: Path, every: float, cuts: list[Cut]) -> Iterator[Picture]:
    """At least one picture of every shot, and one about every `every` seconds in long shots."""
    ends = [*(c.end for c in cuts), math.inf]
    shots = [_Shot(start, end) for start, end in zip([0.0, *(c.start for c in cuts)], ends)]
    done = 0  # shots that have a picture
    last = -math.inf
    # The latest one. Before the first there can be pictures too: a clip cut out of a longer video
    # often has its keyframe before the start, and some files give the second keyframe first.
    keyframe: float | None = None
    with av.open(str(video)) as container:
        container.streams.video[0].codec_context.thread_type = "AUTO"
        for time, raw in keyframes(video):
            first = done
            while done < len(shots) and shots[done].latest < time:
                done += 1
            for picture in _without_keyframe(container, keyframe, shots[first:done]):
                last = picture.time
                yield picture
            keyframe = time if keyframe is None else max(keyframe, time)
            if done < len(shots) and shots[done].settled <= time + ROUNDING_S:
                yield Picture(time, min(time, shots[done].start), raw)
                done += 1
                last = time
            elif done and time < shots[done - 1].end - EDGE_S and time - last >= every:
                yield Picture(time, time, raw)
                last = time
        for picture in _without_keyframe(container, keyframe, shots[done:]):
            last = picture.time
            yield picture
    if last == -math.inf:
        raise ValueError("No picture in this video can be read")


def _without_keyframe(
    container: av.container.InputContainer, keyframe: float | None, shots: list[_Shot]
) -> Iterator[Picture]:
    """One picture of each of these shots, which have no good keyframe of their own. Everything from
    the last keyframe before them is decoded, once. That is slow, but there is no other way."""
    left = iter(shots)
    shot = next(left, None)
    if shot is None:
        return
    best: Picture | None = None
    for time, raw in _decode_from(container, keyframe):
        while shot and time >= shot.end - ROUNDING_S:
            # Nothing came after the wanted time. That happens at a few pictures a second.
            if best:
                yield best
            best, shot = None, next(left, None)
        if shot and time >= shot.start - ROUNDING_S:
            best = Picture(time, min(time, shot.start), raw)
            if time >= shot.wanted - ROUNDING_S:
                yield best
                best, shot = None, next(left, None)
        if shot is None:
            return
    if best:
        yield best


def _decode_from(
    container: av.container.InputContainer, keyframe: float | None
) -> Iterator[tuple[float, av.VideoFrame]]:
    """Every picture from this keyframe on, or from the very first one that can be read."""
    stream = container.streams.video[0]
    offset = _offset(stream)
    # Some files, like MPEG recordings, have no list of keyframes. Then FFmpeg can end up after the
    # right one, and must start earlier. At the very start that means before the first picture, which
    # other files refuse.
    for earlier in (math.inf, 0) if keyframe is None else (0, 1, 10, math.inf):
        start = max(-1.0, (keyframe or 0.0) - earlier) + offset
        try:
            container.seek(round(start / stream.time_base), stream=stream)
        except av.FFmpegError:
            continue
        frames = _decode(container, stream, offset)
        first = next(frames, None)
        if first and (keyframe is None or first[0] <= keyframe + ROUNDING_S):
            yield first
            yield from frames
            return
    # In a damaged file, going back can fail. Opening it again always works.
    with av.open(container.name) as again:
        again.streams.video[0].codec_context.thread_type = "AUTO"
        yield from _decode(again, again.streams.video[0], offset)


def _decode(
    container: av.container.InputContainer, stream: av.VideoStream, offset: float
) -> Iterator[tuple[float, av.VideoFrame]]:
    packets = container.demux(stream)
    first = True
    while True:
        try:
            packet = next(packets, None)
            if packet is None:
                return
            pictures = packet.decode()
        except av.FFmpegError:
            continue  # A damaged spot. What comes after it can still be read.
        for raw in pictures:
            if raw.time is not None:
                yield raw.time - offset, raw
            elif first:
                yield 0.0, raw  # The cover of a sound file has no time.
            first = False


def upright(raw: av.VideoFrame, widest: int) -> Image.Image:
    """The picture as a player shows it. Phones save a tall video lying down, with a note to turn
    it. Faces lying down would not be found."""
    turned = raw.rotation % 180 == 90
    width, height = (raw.height, raw.width) if turned else (raw.width, raw.height)
    size = (min(width, widest), max(2, round(height * min(width, widest) / width)))
    image = raw.to_image(width=size[turned], height=size[not turned])
    return image.rotate(raw.rotation, expand=True) if raw.rotation else image


def sample_frames(
    video: Path, every: float, same_difference: float, duration: float, cuts: list[Cut]
) -> Iterator[Frame]:
    """Small pictures of the video, leaving out those that look the same as the one before."""
    kept: Frame | None = None
    kept_look = None
    for _, start, raw in pictures(video, every, cuts):
        image = upright(raw, THUMB_WIDTH)
        look = _look(image)
        if kept is not None:
            if float(np.abs(look - kept_look).mean()) < same_difference:
                continue
            kept.end = start
            yield kept
        kept, kept_look = Frame(start, start, image), look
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
