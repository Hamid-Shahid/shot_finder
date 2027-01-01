"""Shows how well the face model tells people apart in your own videos, to set `faces` in
config.yaml. Run it after changing `face_recognition`, when all videos are done again.

Usage: python -m quality.face_check

Nobody has to mark anything. Two faces in one picture are different people. A face at the same place
in the next picture is nearly always the same person.
"""

import numpy as np

from app.config import get_config
from app.db import close, connect, default_user_id
from app.models.base import overlap
from app.people import as_array

# At most this many faces of each video, which is plenty and keeps it quick.
FACES = 4000


def collect(conn, user: int) -> tuple[np.ndarray, np.ndarray]:
    same, different = [], []
    for video in conn.execute("SELECT id FROM videos WHERE user_id = %s", (user,)).fetchall():
        faces = conn.execute(
            "SELECT time_s, box, embedding FROM faces WHERE video_id = %s AND clear >= %s"
            " ORDER BY time_s LIMIT %s",
            (video["id"], get_config().faces.clear, FACES),
        ).fetchall()
        times = sorted({f["time_s"] for f in faces})
        by_time = {t: [f for f in faces if f["time_s"] == t] for t in times}
        for t, following in zip(times, [*times[1:], None]):
            now = by_time[t]
            for i, a in enumerate(now):
                different += [_alike(a, b) for b in now[i + 1 :]]
                for b in by_time.get(following, []):
                    if overlap(a["box"], b["box"]) >= 0.5:
                        same.append(_alike(a, b))
    return np.array(same), np.array(different)


def _alike(a: dict, b: dict) -> float:
    return float(as_array(a["embedding"]) @ as_array(b["embedding"]))


def main() -> None:
    with connect() as conn:
        same, different = collect(conn, default_user_id(conn))
    close()
    if len(same) < 50 or len(different) < 50:
        print("Too few clear faces to say anything. Add more videos with several people.")
        return
    print(f"{len(same)} pairs of the same person, {len(different)} of different people\n")
    print(f"{'limit':>6} {'same person kept':>18} {'different people mixed':>24}")
    for limit in np.arange(0.15, 0.71, 0.05):
        kept, mixed = (same >= limit).mean(), (different >= limit).mean()
        print(f"{limit:6.2f} {kept:18.0%} {mixed:24.2%}")
    now = get_config().faces
    print(
        f"\nNow: same_face {now.same_face}, left_over {now.left_over}, same_person {now.same_person}"
    )
    print("same_face: the first limit that mixes less than 0.5%. left_over: about 0.13 higher.")
    print("same_person compares averages, which are more alike: about 0.23 higher.")


if __name__ == "__main__":
    main()
