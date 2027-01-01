"""Scores the real search on an indexed video with realistic searches.

Usage: python -m quality.search_check VIDEO_ID SUBTITLES.srt SEARCHES.yaml

A search passes when one of its first 5 results is within 5 seconds of a right answer. Google is not
asked to read these searches: the free plan would stop after 15 of them, and this checks the rest.
"""

import re
import sys
from pathlib import Path

import yaml

from app.db import close, connect, default_user_id
from app.models import registry
from app.search import search

from .subtitles import read

TOP = 5
NEAR_S = 5


def main() -> None:
    registry.search_reader = lambda: None
    video_id, subtitles, searches = sys.argv[1:]
    lines = read(Path(subtitles))
    tests = yaml.safe_load(Path(searches).read_text())
    with connect() as conn:
        user = default_user_id(conn)
    passed = 0
    for test in tests:
        answers = [x for x in lines if re.search(test["find"], x.text, re.IGNORECASE)]
        results = search(user, said=test["said"], limit=TOP)["results"]
        place = next(
            (
                n
                for n, r in enumerate(results, 1)
                if r["video_id"] == int(video_id)
                and any(
                    r["start"] - NEAR_S <= a.end and r["end"] + NEAR_S >= a.start for a in answers
                )
            ),
            None,
        )
        passed += place is not None
        first = results[0]["said"] if results else "nothing found"
        print(f"{'ok ' + str(place) if place else 'MISS':5} {test['said']:48} -> {first[:70]}")
    print(f"\n{passed} of {len(tests)} searches had a right answer in the first {TOP}")
    close()


if __name__ == "__main__":
    main()
