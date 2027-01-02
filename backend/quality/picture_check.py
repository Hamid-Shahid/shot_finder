"""Scores picture search with searches whose answers were checked by eye.

Usage: python -m quality.picture_check PICTURES.yaml [SHEET.jpg]

PICTURES.yaml has searches with the pictures that were looked at:

    - shown: a man riding a horse
      right: [[1, 312.5]]         # video id, second in the video
      wrong: [[3, 2789.0]]
      unsure: []                  # pictures to leave out of the count

A search can give pictures that nobody has looked at yet, for example after a change of model. They are
listed, and SHEET.jpg shows them, so that they can be added. Until then the score is not complete.

Also prints fair numbers for `shown_match` in config.yaml. Use at least 40 searches, some of them for
things that are in no video.
"""

import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from app import search
from app.config import get_config, get_settings
from app.db import close, connect, default_user_id
from app.query import Query

from .match_check import fit

TOP = 5
SHOWN_FROM = 0.4  # the usual minimum match on the page
SHEET_COLUMNS = 8
WIDTH, HEIGHT = 240, 135


def results(conn, user: int, text: str) -> list[dict]:
    """The first pictures on the page, best first."""
    hits = search.find_shown(conn, user, Query(text))
    moments = sorted(search.group_moments(hits), key=lambda m: -m.match)[:TOP]
    frames = [
        conn.execute("SELECT * FROM frames WHERE id = %s", (m.frame_id,)).fetchone()
        for m in moments
    ]
    return [{**f, "match": m.match, "picture": m.picture} for f, m in zip(frames, moments)]


def answer(frame: dict, test: dict) -> str:
    """Whether this picture is right, wrong or unsure. "?" when nobody has looked at it yet."""
    for kind in ("right", "wrong", "unsure"):
        for video, second in test.get(kind) or []:
            if video == frame["video_id"] and frame["start_s"] <= second < frame["end_s"]:
                return kind
    return "?"


def save_sheet(pictures: list[tuple[str, dict]], file: Path) -> None:
    rows = -(-len(pictures) // SHEET_COLUMNS)
    sheet = Image.new("RGB", (SHEET_COLUMNS * WIDTH, rows * (HEIGHT + 24)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (text, frame) in enumerate(pictures):
        x, y = i % SHEET_COLUMNS * WIDTH, i // SHEET_COLUMNS * (HEIGHT + 24)
        draw.text((x, y), f"{i} {text[:36]}", fill="black")
        # A little after the start, so that rounding does not make it the shot before.
        second = frame["start_s"] + 0.05
        draw.text((x, y + 11), f"[{frame['video_id']}, {second:.2f}]", fill="black")
        with Image.open(get_settings().thumbs_dir / frame["thumb"]) as image:
            image.thumbnail((WIDTH - 4, HEIGHT))
            sheet.paste(image, (x, y + 24))
    sheet.save(file)


def main() -> None:
    tests = yaml.safe_load(Path(sys.argv[1]).read_text())
    unknown, shots = [], []
    found = possible = right_shown = wrong_shown = 0
    with connect() as conn:
        user = default_user_id(conn)
        for test in tests:
            marks = []
            for frame in results(conn, user, test["shown"]):
                kind = answer(frame, test)
                marks.append(f"{kind} {frame['match']:.0%}")
                if kind == "?":
                    unknown.append((test["shown"], frame))
                if kind in ("?", "unsure"):
                    continue
                right = kind == "right"
                shots.append({"picture": frame["picture"], "right": right})
                right_shown += right and frame["match"] >= SHOWN_FROM
                wrong_shown += not right and frame["match"] >= SHOWN_FROM
            possible += bool(test.get("right"))
            found += any(m.startswith("right") for m in marks)
            print(f"{test['shown'][:50]:50} {' | '.join(marks)}")
    print(f"\n{found} of {possible} searches have a right picture in the first {TOP}")
    print(
        f"From {SHOWN_FROM:.0%} on, {right_shown} right and {wrong_shown} wrong pictures are shown"
    )
    if unknown:
        print(f"Nobody has looked at {len(unknown)} pictures yet, so this is not complete")
        if len(sys.argv) > 2:
            save_sheet(unknown, Path(sys.argv[2]))
    if len({s["right"] for s in shots}) == 2:
        picture, start = fit(shots, ["picture"])
        now = get_config().search.shown_match
        print("Numbers for shown_match in config.yaml (now):")
        print(f"  start: {start:.2f}  ({now.start})\n  picture: {picture:.1f}  ({now.picture})")
        scores = np.array([s["picture"] for s in shots])
        right = np.array([s["right"] for s in shots])
        for low in range(0, 100, 20):
            match = 1 / (1 + np.exp(-(start + picture * scores)))
            here = (match >= low / 100) & (match < low / 100 + 0.2)
            share = f"{right[here].mean():.0%} were right" if here.any() else "none"
            print(f"  with the new numbers, rated {low}-{low + 20}%: {here.sum()}, {share}")
    close()


if __name__ == "__main__":
    main()
