"""Reads .srt subtitles, which serve as the answer key for speech and search checks."""

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Line:
    start: float
    end: float
    text: str


def _seconds(stamp: str) -> float:
    h, m, s = stamp.strip().replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def read(path: Path) -> list[Line]:
    lines = []
    for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig")):
        rows = block.strip().splitlines()
        at = next((i for i, r in enumerate(rows) if "-->" in r), None)
        if at is None:
            continue
        start, end = rows[at].split("-->")
        text = re.sub(r"<[^>]+>|\{[^}]+\}", "", " ".join(rows[at + 1 :]))
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            lines.append(Line(_seconds(start), _seconds(end.split()[0]), text))
    return lines
