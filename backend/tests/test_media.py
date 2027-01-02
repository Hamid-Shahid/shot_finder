"""A picture of every shot, also of short ones."""

import subprocess

import numpy as np
import pytest

from app import faces, media

SHOTS = [("red", 3.0), ("blue", 0.8), ("lime", 1.0), ("white", 12.0), ("red", 0.2), ("blue", 0.8)]
# The red flash of 0.2 seconds is no shot.
STARTS = [0.0, 3.0, 3.8, 4.8, 17.0]
ENDS = [3.0, 3.8, 4.8, 16.8]
COLORS = ["red", "blue", "lime", "white", "blue"]
RGB = {"red": (255, 0, 0), "blue": (0, 0, 255), "lime": (0, 255, 0), "white": (255, 255, 255)}
ONE_KEYFRAME = ["-g", "999", "-sc_threshold", "0"]


def make(path, shots, *options, fps="25", change="null"):
    command = ["ffmpeg", "-v", "error", "-y"]
    for color, seconds in shots:
        command += ["-f", "lavfi", "-i", f"color={color}:s=320x180:r={fps}:d={seconds}"]
    joined = f"concat=n={len(shots)},{change}"
    command += ["-filter_complex", joined, "-pix_fmt", "yuv420p"]
    if path.suffix != ".mpg":
        command += ["-c:v", "libx264"]
    subprocess.run([*command, *options, str(path)], check=True)
    return path


def color(raw) -> str:
    look = np.asarray(media.upright(raw, 64), dtype=float).mean(axis=(0, 1))
    return min(RGB, key=lambda name: np.abs(look - RGB[name]).sum())


def look(film, every=5):
    """The colour and the start of the shot for each picture."""
    cuts = list(media.find_cuts(film))
    found = list(media.pictures(film, every, cuts))
    times = [p.time for p in found]
    assert times == sorted(set(times))
    assert all(p.start <= p.time for p in found)
    return [(color(p.raw), p.start) for p in found]


# Few and many keyframes, a video that does not start at zero, and files without a list of keyframes.
@pytest.fixture(
    params=[
        ("film.mp4", ONE_KEYFRAME),
        ("film.mp4", ["-g", "25"]),
        ("film.mp4", []),
        ("film.mp4", ["-g", "50", "-output_ts_offset", "20000.03"]),
        ("film.ts", ONE_KEYFRAME),
        ("film.ts", ["-g", "50", "-sc_threshold", "0"]),
        ("film.mpg", ["-g", "50", "-sc_threshold", "1000000000"]),
        ("film.avi", [*ONE_KEYFRAME, "-bf", "0"]),
    ],
    ids=lambda p: " ".join([p[0], *p[1]]),
)
def film(request, tmp_path):
    name, options = request.param
    return make(tmp_path / name, SHOTS, *options)


def test_every_shot_has_a_picture(film):
    cuts = list(media.find_cuts(film))
    assert [c.end for c in cuts] == pytest.approx(ENDS, abs=0.05)
    assert [c.start for c in cuts] == pytest.approx(STARTS[1:], abs=0.05)
    first = {}
    for name, start in look(film):
        first.setdefault(sum(start >= s - 0.05 for s in STARTS) - 1, (name, start))
    assert [first[n][0] for n in range(len(STARTS))] == COLORS
    assert [first[n][1] for n in range(len(STARTS))] == pytest.approx(STARTS, abs=0.05)


def test_a_picture_is_never_before_its_start(tmp_path):
    """Or a search for a person would show the picture before."""
    film = make(tmp_path / "film.mp4", [("blue", 187 / 15), ("red", 3)], "-g", "1", fps="30")
    (cut,) = media.find_cuts(film)
    times = [time for time, _ in media.keyframes(film)]
    assert min(abs(cut.start - time) for time in times) < 0.00001
    assert [name for name, _ in look(film)] == ["blue", "blue", "blue", "red"]


def test_slides(tmp_path):
    slides = [(name, 3) for name in ("red", "blue", "lime", "white", "red")]
    film = make(
        tmp_path / "slides.mp4", slides, *ONE_KEYFRAME, change="fps=1/3:start_time=0:round=up"
    )
    assert [name for name, _ in look(film)] == [name for name, _ in slides]


def test_no_picture_of_an_effect(tmp_path):
    """Also not when its keyframe is the only one."""
    shots = [("red", 3), ("blue", 0.8), ("lime", 0.3), ("white", 3)]
    film = make(tmp_path / "a.mp4", shots, *ONE_KEYFRAME, "-force_key_frames", "3.8")
    assert [name for name, _ in look(film)] == ["red", "blue", "white"]
    fade = "fade=in:st=6:d=0.4:color=white:enable='gte(t,6)'"
    film = make(tmp_path / "b.mp4", [("blue", 6), ("red", 4)], "-g", "250", change=fade)
    assert [name for name, _ in look(film)] == ["blue", "red"]


def test_quick_shots_are_no_effect(tmp_path):
    film = make(tmp_path / "film.mp4", [("red", 0.4), ("blue", 0.4), ("lime", 0.4)] * 4)
    assert len(look(film)) >= 3


@pytest.mark.parametrize("part", [0.02, 0.06, 0.1, 0.15])
def test_a_recording_that_starts_in_the_middle(tmp_path, part):
    """Nothing can be seen before the first keyframe, but everything after it."""
    shots = [("red", 3), ("blue", 3), ("lime", 3), ("white", 5), ("blue", 3)]
    film = make(tmp_path / "film.ts", shots, "-g", "100")
    data = film.read_bytes()
    film.write_bytes(data[round(len(data) * part / 188) * 188 :])
    assert [name for name, _ in look(film)][-4:] == ["blue", "lime", "white", "blue"]
    one = make(tmp_path / "one.ts", [("red", 20)], "-g", "250")
    data = one.read_bytes()
    one.write_bytes(data[round(len(data) * part / 188) * 188 :])
    assert {name for name, _ in look(one)} == {"red"}


MANY = [("red", 4), ("blue", 2.5), ("lime", 1), ("white", 5), ("blue", 0.8), ("lime", 6)]


@pytest.mark.parametrize("name", ["film.mp4", "film.mts"])
def test_keyframes_in_another_order(tmp_path, name):
    """Phones and newer cameras write HEVC. There the second keyframe can come out first."""
    film = make(tmp_path / name, MANY, "-c:v", "libx265", "-x265-params", "log-level=error")
    assert [name for name, _ in look(film, 99)] == [name for name, _ in MANY]


@pytest.mark.parametrize("start, first", [(0.2, 0), (3, 0), (7, 2)])
def test_a_part_cut_out_of_a_video(tmp_path, start, first):
    """Without a new encoding, its keyframe is before the start, where players hide it."""
    film = make(tmp_path / "film.mp4", MANY, *ONE_KEYFRAME)
    part = tmp_path / "part.mp4"
    command = ["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(film), "-c", "copy", str(part)]
    subprocess.run(command, check=True)
    assert [name for name, _ in look(part, 99)] == [name for name, _ in MANY[first:]]


@pytest.mark.parametrize("name", ["film.mp4", "film.avi", "film.mkv"])
def test_a_damaged_file(tmp_path, name):
    """A download that stopped, and a few wrong bytes. The rest can still be seen."""
    options = ["-g", "25", "-bf", "0", *(["-movflags", "+faststart"] if name == "film.mp4" else [])]
    film = make(tmp_path / name, MANY * 3, *options)
    data = film.read_bytes()
    film.write_bytes(data[: round(len(data) * 0.7)])
    assert [name for name, _ in look(film, 99)][:10] == [name for name, _ in MANY * 2][:10]
    half = len(data) // 2
    film.write_bytes(data[:half] + b"\xff" * 300 + data[half + 300 :])
    found = [name for name, _ in look(film, 99)]
    assert found[:6] == [name for name, _ in MANY]
    assert found[-4:] == [name for name, _ in MANY][-4:]


def test_a_damaged_file_with_few_keyframes(tmp_path):
    """FFmpeg refuses to go back to its start."""
    film = make(tmp_path / "film.avi", MANY * 3, *["-g", "250", "-sc_threshold", "0", "-bf", "2"])
    data = film.read_bytes()
    film.write_bytes(data[: round(len(data) * 0.6)])
    assert [name for name, _ in look(film, 99)][:9] == [name for name, _ in MANY * 2][:9]


@pytest.mark.parametrize("name", ["song.mp4", "song.mkv"])
def test_sound_with_a_cover(tmp_path, name):
    cover = make(tmp_path / "cover.jpg", [("blue", 0.04)], "-c:v", "mjpeg", "-frames:v", "1")
    song = tmp_path / name
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=5", "-i", str(cover)]
    if name == "song.mkv":
        command = [*command[:-2], "-attach", str(cover), "-metadata:s:t", "mimetype=image/jpeg"]
    else:
        command += ["-map", "0", "-map", "1", "-c:v", "copy", "-disposition:v:0", "attached_pic"]
    subprocess.run([*command, str(song)], check=True)
    assert look(song) == [("blue", 0)]


def test_old_files_with_times_that_are_not_exact(tmp_path):
    shots = [("red", 1.2), ("blue", 1.6), ("lime", 3), ("white", 1), ("red", 1.4), ("blue", 2)]
    film = make(tmp_path / "old.avi", shots, "-c:v", "libxvid", "-bf", "2", "-g", "250")
    assert [name for name, _ in look(film)] == [name for name, _ in shots]


def test_nothing_is_decoded_twice(tmp_path, monkeypatch):
    film = make(tmp_path / "film.mp4", [("red", 1), ("blue", 1), ("lime", 1)] * 5, *ONE_KEYFRAME)
    decode, calls = media._decode_from, []
    monkeypatch.setattr(media, "_decode_from", lambda *a: calls.append(a) or decode(*a))
    assert len(look(film)) == 15
    assert len(calls) == 1


def test_a_long_shot_has_more_pictures(tmp_path):
    film = make(tmp_path / "long.mp4", [("white", 12.0)], "-g", "25")
    found = list(media.pictures(film, 5, []))
    assert [p.time for p in found] == pytest.approx([1, 6, 11], abs=0.05)
    assert [p.start for p in found] == [0, *(p.time for p in found[1:])]
    # For search one of them is enough, because they look the same.
    (frame,) = media.sample_frames(film, 5, 4, 12.0, [])
    assert (frame.start, frame.end) == (0, 12)


def test_a_picture_lasts_until_the_next_one(film):
    frames = list(media.sample_frames(film, 5, 4, 17.8, list(media.find_cuts(film))))
    assert [f.start for f in frames] == pytest.approx(STARTS, abs=0.05)
    assert [f.end for f in frames] == [*(f.start for f in frames[1:]), 17.8]


def test_faces_are_looked_for_in_the_same_pictures(film, monkeypatch):
    """Otherwise nobody knows who is in a picture."""

    class Nobody:
        def find(self, image):
            return []

    monkeypatch.setattr(faces.registry, "face_finder", lambda: Nobody())
    cuts = list(media.find_cuts(film))
    looked = [time for time, _ in faces.find_faces(film, 5, cuts)]
    assert looked == [p.time for p in media.pictures(film, 5, cuts)]


def test_a_broken_video_says_so(tmp_path):
    film = make(tmp_path / "film.mp4", SHOTS)
    film.write_bytes(film.read_bytes()[:400])
    with pytest.raises(Exception, match="(?i)invalid|failed"):
        list(media.find_cuts(film))
    with pytest.raises(Exception, match="(?i)invalid|failed|can be read"):
        list(media.pictures(film, 5, []))
