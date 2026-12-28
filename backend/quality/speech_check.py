"""Scores the speech models from config.yaml against subtitles.

Usage: python -m quality.speech_check VIDEO_OR_AUDIO SUBTITLES.srt START:LENGTH ...

"wrong" is the usual word error rate. "found" is the share of subtitle words the model also
heard, which matters most for search. Spelling differences are removed first. Subtitles are
shortened by their writers, so even a perfect model would not score 0% wrong.
"""

import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from app import speech
from app.roman import search_key

from .subtitles import read


def edit_distance(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def main() -> None:
    audio, subtitles, *parts = sys.argv[1:]
    lines = read(Path(subtitles))
    wrong = total = found = seconds = 0
    began = time.time()
    for part in parts:
        start, length = map(float, part.split(":"))
        want = search_key(
            " ".join(x.text for x in lines if start <= (x.start + x.end) / 2 < start + length)
        ).split()
        with tempfile.NamedTemporaryFile(suffix=".wav") as cut:
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", str(length)]
                + ["-i", audio, "-map", "0:a:0", "-ac", "1", "-ar", "16000", cut.name],
                check=True,
            )
            segments = list(speech.listen(Path(cut.name)))
        got = search_key(" ".join(s.text for s in segments)).split()
        wrong += edit_distance(want, got)
        total += len(want)
        found += sum((Counter(want) & Counter(got)).values())
        seconds += length
        print(f"--- {part}: {edit_distance(want, got) / max(1, len(want)):.0%} wrong")
        for s in segments[:4]:
            print(f"    {s.start:6.1f}  {s.text}")
    took = time.time() - began
    print(f"{wrong / total:.0%} wrong, {found / total:.0%} found, {seconds / took:.1f}x real time")


if __name__ == "__main__":
    main()
