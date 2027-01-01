"""Checks that the percentage on each spoken match is fair, and finds the numbers behind it.

Usage: python -m quality.match_check MARKS.yaml

MARKS.yaml has searches with their right answers:

    - said: talking about hypnosis
      right: [[3, 312, 312], [3, 2789, 2789]]   # video id, from second, to second
      unsure: []                                # shots to leave out of the count
      unsure_words: hypno                       # unmarked shots with these words, too

Copy the printed numbers to `said_match` in config.yaml. Use at least 40 searches, some of them
about things that are not in any video.

The searches are read by Gemini, just like those on the page, at the pace of its free plan: 40 searches
take about 5 minutes. Without a key the simple rules read them.
"""

import re
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from app import search
from app.config import get_config
from app.db import close, connect, default_user_id
from app.models import registry
from app.models.base import Reading
from app.query import ask_reader, read_search

NEAR_S = 3
# The free plan of Gemini allows 15 searches a minute.
PACE_S = 4.2
SIGNALS = ["checked", "meaning", "words", "missing", "short"]
# Keeps the numbers modest, so a few odd searches cannot push them far.
CAUTION = 0.3


def _is_in(moment, marks: list) -> bool:
    return any(
        moment.video_id == video and moment.start - NEAR_S <= to and moment.end + NEAR_S >= start
        for video, start, to in marks or []
    )


def read(said: str) -> Reading | None:
    """Waits for Gemini, so that no search is left to the rules by accident."""
    if not registry.search_reader():
        return None
    for _ in range(10):
        time.sleep(PACE_S)
        if reading := ask_reader(said, "")[0]:
            return reading
    print(f"Gemini did not read “{said}”, so the simple rules did.")
    return None


def collect(conn, user: int, test: dict, reading: Reading | None) -> list[dict]:
    query, _ = read_search(conn, user, test["said"], "", reading)
    if not query:
        return []  # Only about pictures.
    on_screen = search.OnScreen(conn, query)
    factor = search.said_factor(query, on_screen)
    hits = search.find_said(conn, user, query, on_screen)
    moments = search.best(search.group_moments(hits), factor, search.RATED)
    shots = []
    for moment, signals in zip(moments, search.said_signals(conn, moments, hits)):
        right = _is_in(moment, test["right"])
        words = search._words(conn, moment)["roman"] or ""
        hint = test.get("unsure_words")
        unsure = _is_in(moment, test["unsure"]) or (hint and re.search(hint, words, re.IGNORECASE))
        if right or not unsure:
            shots.append({**signals, "right": right, "factor": factor(moment), "text": words})
    return shots


def _table(shots: list[dict], signals: list[str]) -> np.ndarray:
    return np.array([[s[k] for k in signals] + [1.0] for s in shots])


def fit(shots: list[dict], signals: list[str]) -> np.ndarray:
    """Logistic regression: the weights that make 80% mean right in 8 of 10 shots."""
    x = _table(shots, signals)
    scale = np.append(x[:, :-1].std(axis=0), 1.0)
    x = x / scale
    right = np.array([s["right"] for s in shots], dtype=float)
    caution = np.diag([CAUTION] * len(signals) + [1e-6])
    weights = np.zeros(x.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-x @ weights))
        slope = x.T @ (p - right) + caution @ weights
        weights -= np.linalg.solve((x.T * (p * (1 - p))) @ x + caution, slope)
    return weights / scale


def rated(searches: list[list[dict]], signals: list[str]) -> list[np.ndarray]:
    """Rates each search with weights that never saw that search, so the result is honest."""
    out = []
    for i, shots in enumerate(searches):
        others = [s for j, other in enumerate(searches) if j != i for s in other]
        x = _table(shots, signals) @ fit(others, signals)
        out.append(np.array([s["factor"] for s in shots]) / (1 + np.exp(-x)))
    return out


def report(searches: list[list[dict]], matches: list[np.ndarray]) -> None:
    right = np.array([s["right"] for shots in searches for s in shots])
    match = np.concatenate(matches)
    print("Is the percentage fair?")
    for low in range(0, 100, 20):
        here = (match >= low / 100) & (match < low / 100 + 0.2)
        share = f"{right[here].mean():.0%} were right" if here.any() else "none"
        print(f"  shots rated {low}-{low + 20}%: {here.sum():5}, {share}")
    print("What does a minimum match do?")
    for least in (0.2, 0.3, 0.4, 0.5, 0.6):
        shown = match >= least
        good, bad = (shown & right).sum(), (shown & ~right).sum()
        print(f"  {least:.0%}: shows {good} of {right.sum()} right shots and {bad} wrong ones")


def main() -> None:
    tests = yaml.safe_load(Path(sys.argv[1]).read_text())
    readings = [read(t["said"]) for t in tests]
    with connect() as conn:
        user = default_user_id(conn)
        searches = [s for t, r in zip(tests, readings) if (s := collect(conn, user, t, r))]
    report(searches, rated(searches, SIGNALS))
    weights = fit([s for shots in searches for s in shots], SIGNALS)
    now = get_config().search.said_match
    print("Numbers for said_match in config.yaml (now):")
    for name, weight in zip([*SIGNALS, "start"], weights):
        print(f"  {name}: {weight:.2f}  ({getattr(now, name)})")
    close()


if __name__ == "__main__":
    main()
