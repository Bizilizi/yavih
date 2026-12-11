"""Folder tests of ravdess_emotion (run: ``python -m pytest "$(yavih bench path ravdess_emotion)/tests" -q -p no:cacheprovider``).

What nothing else checks: the rows are the 1 440 RAVDESS speech recordings in mteb/RAVDESS_AV's order, the folds are
mteb's ``KFold(5, shuffle=True, random_state=42)`` over that order, the label and the extras are the fields of the
file name, ``make_manifest.py`` re-derives the committed files from the member list, its mteb cross-check catches a
disagreement, and the reader hands the one mp4 over as stored for both streams. ``yavih bench lint`` (run once per folder by
the repository) checks the layout, the yaml, the hashes, the conformance fixture and the docs.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from yavih.testing import folder as F

HERE = F.folder_of(__file__)
_isolated_yavih_home = F.isolated_yavih_home
spec, rows, classes, mm = F.spec, F.rows, F.classes, F.mm

READOUT = "clf"
HEADLINE = "acc_mean"
STREAMS = {"video": "video", "audio": "audio"}
FOLDS = ["fold0", "fold1", "fold2", "fold3", "fold4"]
CLIPS = dict.fromkeys(FOLDS, 288)
READINGS = ("a", "v", "av")
EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
COLUMNS = ["clip_id", "labels", "split", "rel_video", "actor", "sex", "statement", "intensity", "repetition", "smoke"]
NATIVE_SR = 48000


@pytest.fixture()
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No site config, no site census, no media-root override."""
    monkeypatch.setenv("YAVIH_CONFIG", str(tmp_path / "_no_such_config.toml"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("YAVIH_HOME", str(tmp_path / "yavih_home"))
    monkeypatch.delenv("YAVIH_DATA__RAVDESS_EMOTION__MEDIA_ROOT", raising=False)
    return tmp_path


def _members(rows: list[dict[str, str]]) -> str:
    """The member list (``members.txt``) rebuilt from the committed manifest."""
    names = [r["rel_video"].split("/", 1)[1] for r in rows]
    return "".join(f"{n}\n" for n in sorted(names))


# ----------------------------------------------------------------------------- yaml + files


def test_sha256_matches(spec: dict):
    F.assert_manifest_hashes(HERE, spec)


def test_splits_assigned_once(spec: dict, rows: list[dict[str, str]]):
    counts = F.assert_splits_assigned_once(spec, rows)
    assert {s: counts[s] for s in CLIPS} == CLIPS == spec["budget"]["clips"]
    assert spec["splits"]["folds"] == FOLDS and spec["metrics"]["aggregation"]["over"] == "folds"


def test_metric_names_resolve(spec: dict):
    F.assert_metric_names_resolve(HERE, spec)
    assert spec["scorer"] == READOUT and spec["metrics"]["headline"] == HEADLINE
    assert spec["metrics"]["chance"] == {HEADLINE: 0.125}


def test_yaml_identity(spec: dict):
    ic = spec["input_contract"]
    assert {k: v["kind"] for k, v in spec["fields"].items()} == STREAMS
    assert set(ic["handed_over"]) == set(ic["info"]) == set(STREAMS)
    assert spec["fields"]["video"]["media_column"] == "rel_video" and spec["fields"]["audio"]["media_column"] == "rel_video"
    assert spec["manifest"]["columns"]["rel_video"]["stream"] == ["video", "audio"]
    assert spec["external"] == [] and not (HERE / "eval.py").exists()
    assert spec["protocol"] == {"clip_seconds": None, "train_draw": None, "views": "none"}


def test_manifest_rows_are_the_file_names(rows: list[dict[str, str]]):
    """Every row is one full audio-video speech file; label and extras are its name's fields."""
    assert list(rows[0]) == COLUMNS and len(rows) == 1440
    assert len({r["clip_id"] for r in rows}) == 1440
    for r in rows:
        mod, vc, ee, ii, ss, rr, aa = r["clip_id"].split("-")
        assert (mod, vc) == ("01", "01")
        assert r["labels"] == EMOTIONS[int(ee) - 1]
        assert r["rel_video"] == f"video/Actor_{aa}/{r['clip_id']}.mp4"
        assert r["actor"] == aa and r["sex"] == ("male" if int(aa) % 2 else "female")
        assert r["statement"] == {"01": "kids", "02": "dogs"}[ss]
        assert r["intensity"] == {"01": "normal", "02": "strong"}[ii]
        assert r["repetition"] == str(int(rr))
    assert not any(r["labels"] == "neutral" and r["intensity"] == "strong" for r in rows)


def test_row_order_is_mtebs(rows: list[dict[str, str]]):
    """mteb/RAVDESS_AV's rows are ordered by actor, then file name (make_manifest.py --mteb checks the real file)."""
    ids = [r["clip_id"] for r in rows]
    assert ids == sorted(ids, key=lambda c: (int(c.split("-")[6]), c))
    assert ids[:2] == ["01-01-01-01-01-01-01", "01-01-01-01-01-02-01"] and ids[-1] == "01-01-08-02-02-02-24"


def test_classes_owner_code_order(classes: list[dict[str, str]], rows: list[dict[str, str]]):
    assert [c["name"] for c in classes] == EMOTIONS and [c["index"] for c in classes] == [str(i) for i in range(8)]
    per_class = Counter(r["labels"] for r in rows)
    assert per_class == {**dict.fromkeys(EMOTIONS, 192), "neutral": 96}


def test_folds_are_mtebs_kfold(rows: list[dict[str, str]], mm):
    """Test fold k of KFold(5, shuffle=True, random_state=42) over the rows in order is split fold<k>."""
    test = mm.kfold_test_indices(len(rows))
    assert [len(t) for t in test] == [288] * 5
    for k, t in enumerate(test):
        assert {rows[i]["split"] for i in t.tolist()} == {FOLDS[k]}
    # the copied index arithmetic, by hand: one RandomState(42) shuffle of arange(1440), cut in five
    idx = np.arange(1440)
    np.random.RandomState(42).shuffle(idx)
    assert all(rows[i]["split"] == FOLDS[j // 288] for j, i in enumerate(idx.tolist()))
    sk = pytest.importorskip("sklearn.model_selection")
    for k, (_, t) in enumerate(sk.KFold(n_splits=5, shuffle=True, random_state=42).split(range(1440))):
        assert {rows[i]["split"] for i in t.tolist()} == {FOLDS[k]}


def test_folds_are_drawn_over_files(rows: list[dict[str, str]]):
    """Every actor and every emotion is in every fold; 573 of the 720 repetition pairs are split (curation)."""
    for f in FOLDS:
        mine = [r for r in rows if r["split"] == f]
        assert {r["actor"] for r in mine} == {f"{a:02d}" for a in range(1, 25)}
        assert {r["labels"] for r in mine} == set(EMOTIONS)
    pairs = defaultdict(set)
    for r in rows:
        pairs[(r["actor"], r["labels"], r["intensity"], r["statement"])].add(r["split"])
    assert len(pairs) == 720 and sum(len(v) > 1 for v in pairs.values()) == 573


def test_curation_sums(spec: dict, rows: list[dict[str, str]]):
    up = spec["manifest"]["upstream"]
    cur = up["curation"]
    listed = sum(v["listed"] for v in cur["per_split"].values())
    assert listed + sum(cur["excluded"].values()) == cur["total_upstream"] == up["rows"] == len(rows)
    assert {k: v["listed"] for k, v in cur["per_split"].items()} == CLIPS
    assert "24 of 24 actors in every fold, 573 of 720 repetition pairs split" in cur["leakage_audit"]["against"]


def test_smoke_rows(rows: list[dict[str, str]]):
    """The first clip of each emotion in every fold: 8 rows per fold, every class."""
    for f in FOLDS:
        marked = [r for r in rows if r["split"] == f and r["smoke"] == "1"]
        assert len(marked) == 8 and {r["labels"] for r in marked} == set(EMOTIONS)
    assert {r["smoke"] for r in rows} == {"1", ""}


# ----------------------------------------------------------------------------- prepare/


def test_prepare_scripts_present():
    names = sorted(p.name for p in (HERE / "prepare").iterdir() if p.is_file())
    assert names == ["01_download.sh", "02_extract.py", "03_make_manifest.sh"]
    assert all(re.match(r"^\d+_[A-Za-z0-9_.-]+\.(?:sh|py)$", n) for n in names), names


def test_download_table_covers_the_speech_zips(spec: dict, mm):
    """Step 01 fetches exactly the 24 zips whose sha256 the yaml pins, with Zenodo's sizes summing to source.bytes."""
    text = (HERE / "prepare" / "01_download.sh").read_text(encoding="utf-8")
    table = text.split("<<'TABLE'\n", 1)[1].split("\nTABLE", 1)[0].splitlines()
    entries = [line.split() for line in table]
    assert [e[0] for e in entries] == [*mm.VIDEO_ZIPS]
    assert sum(int(e[1]) for e in entries) == spec["source"]["bytes"]
    pinned = {k.rsplit("/", 1)[1]: v for k, v in spec["manifest"]["upstream"]["upstream_files"].items()}
    assert {e[0]: e[3] for e in entries} == pinned == mm.ZIP_SHA256


def test_extract_step_pins_agree(spec: dict, mm):
    """Step 02 checks the same member-list digest make_manifest.py pins, and the yaml's media digest."""
    step = F.load_module(HERE / "prepare" / "02_extract.py")
    assert step.NAMES_SHA256 == mm.NAMES_SHA256 == spec["source"]["sha256"]["members.txt"]
    assert step.MEDIA_SHA256SUM == spec["source"]["sha256"]["media.sha256sum"]


# ----------------------------------------------------------------------------- make_manifest.py


def test_make_manifest_check(tmp_path: Path, spec: dict, rows: list[dict[str, str]], mm):
    """``--no-media --metadata members.txt --check`` re-derives the committed files from the member list (rebuilt
    from the committed manifest) and prints the yaml's upstream block."""
    members = tmp_path / "members.txt"
    members.write_text(_members(rows), encoding="utf-8")
    assert mm.names_digest(_members(rows).splitlines()) == mm.NAMES_SHA256 == spec["manifest"]["upstream"]["sha256"]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert mm.main(["--no-media", "--metadata", str(members), "--check"]) == 0
    report = json.loads(out.getvalue())
    assert report["manifest"] == {"sha256": spec["manifest"]["sha256"], "classes_sha256": spec["manifest"]["classes_sha256"],
                                  "rows": 1440}
    assert report["upstream"] == {k: v for k, v in spec["manifest"]["upstream"].items() if k != "note"}


def test_make_manifest_refuses_another_member_list(tmp_path: Path, rows: list[dict[str, str]], mm):
    members = tmp_path / "members.txt"
    members.write_text(_members(rows[1:]), encoding="utf-8")
    with pytest.raises(SystemExit, match="sha256"):
        mm.main(["--no-media", "--metadata", str(members), "--check"])


def test_make_manifest_check_staged(mm):
    """With the data staged: the full re-derivation from the staged media (presence)."""
    root = F.site_root(HERE, "media_root", needs=("members.txt", "video"))
    if root is None:
        pytest.skip("RAVDESS is not staged here (ravdess_emotion.media_root)")
    with contextlib.redirect_stdout(io.StringIO()):
        assert mm.main(["--media-root", str(root), "--check"]) == 0


def test_mteb_cross_check_logic(rows: list[dict[str, str]], mm):
    """``--mteb``'s comparison passes on mteb-shaped rows built from the manifest and fails on a swap, a wrong label
    or a wrong sex (the real check reads mteb/RAVDESS_AV's parquet columns: make_manifest.py --mteb hf)."""
    sorted_names = sorted(EMOTIONS)
    good = [{"video_id": f"{r['clip_id']}.mp4", "emotion": sorted_names.index(r["labels"]),
             "gender": 0 if r["sex"] == "male" else 1} for r in rows]
    assert mm.compare_mteb(good, rows)["ok"]
    swapped = [good[1], good[0], *good[2:]]
    res = mm.compare_mteb(swapped, rows)
    assert not res["ok"] and not res["same_order"]
    relabelled = [dict(good[0], emotion=(good[0]["emotion"] + 1) % 8), *good[1:]]
    assert mm.compare_mteb(relabelled, rows)["emotion_mismatch"] == 1
    resexed = [*good[:-1], dict(good[-1], gender=1 - good[-1]["gender"])]
    assert mm.compare_mteb(resexed, rows)["sex_mismatch"] == 1


# ----------------------------------------------------------------------------- reader + bridge template


def _write_mp4(path: Path, secs: float, seed: int, fps: int = 10, h: int = 36, w: int = 64) -> None:
    """A tiny mp4 as RAVDESS stores it: a video track and an AAC 48 kHz stereo track in one file."""
    av = pytest.importorskip("av")
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        codec = "libx264" if "libx264" in av.codecs_available else "mpeg4"
        s = c.add_stream(codec, rate=fps)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        a = c.add_stream("aac", rate=NATIVE_SR)
        a.layout = "stereo"
        for i in range(int(secs * fps)):
            img = np.full((h, w, 3), (i * 7) % 255, np.uint8)
            img[: h // 2, : w // 2] = 255 - img[: h // 2, : w // 2]
            for pkt in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)
        pcm = np.random.default_rng(seed).uniform(-0.5, 0.5, (2, int(secs * NATIVE_SR))).astype(np.float32)
        frame = av.AudioFrame.from_ndarray(pcm, format="fltp", layout="stereo")
        frame.sample_rate = NATIVE_SR
        for pkt in a.encode(frame):
            c.mux(pkt)
        for pkt in a.encode(None):
            c.mux(pkt)


def _stage(media: Path, rows: list[dict[str, str]], seconds: tuple[float, ...] = (3.5, 2.0)) -> None:
    """A tiny mp4 (video + AAC) for the first rows, one per entry of ``seconds``."""
    for k, (r, secs) in enumerate(zip(rows[: len(seconds)], seconds, strict=True)):
        _write_mp4(media / r["rel_video"], secs, k)


def test_reader_smoke_synthetic_raw(isolated: Path, rows: list[dict[str, str]], spec: dict):
    """The reader hands each stored mp4 over byte for byte as both streams with the guaranteed facts and
    ``meta == {"facts": {}}``; canaries equal their originals."""
    from yavih import Benchmark

    fold0 = [r for r in rows if r["split"] == "fold0"]
    media = isolated / "media"
    seconds = (3.5, 2.0, 4.8, 3.0)
    _stage(media, fold0, seconds)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    samples = list(b.reader("fold0", rows=range(0, 4), batch_size=1, canaries=1))
    assert [s.row for s in samples[:4]] == [0, 1, 2, 3] and len(samples) == 5
    for s, r, secs in zip(samples[:4], fold0[:4], seconds, strict=True):
        assert s.clip_id == r["clip_id"] and set(s.streams) == set(STREAMS) and s.meta == {"facts": {}}
        stored = (media / r["rel_video"]).read_bytes()
        for name in STREAMS:
            st = s.streams[name]
            assert st.bytes() == stored
            for key in spec["input_contract"]["info"][name]:
                assert st.info[key] is not None, (name, key)
        a = s.streams["audio"].info
        assert (a["sample_rate"], a["channels"], a["container"]) == (NATIVE_SR, 2, "mp4")
        assert a["n_samples"] == pytest.approx(secs * NATIVE_SR, abs=2048)
        assert (s.streams["video"].info["width"], s.streams["video"].info["height"]) == (64, 36)
    c = samples[4]
    assert c._canary_of == c.row and c.streams["audio"].bytes() == samples[c.row].streams["audio"].bytes()


@pytest.mark.parametrize("reading", READINGS)
def test_bridge_template_end_to_end(isolated: Path, rows: list[dict[str, str]], reading: str):
    """The template serves each reading: the streams it reads, a fixed [N, D], ``used`` inside the media."""
    pytest.importorskip("PIL")
    from yavih import Benchmark
    from yavih.bridge import DESCRIBE_REQUIRED

    fold0 = [r for r in rows if r["split"] == "fold0"]
    media = isolated / "media"
    _stage(media, fold0)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    mod = F.load_module(HERE / "bridge_template.py")
    bridge = mod.RavdessEmotionBridge(b.view(), {"reading": reading})
    d = bridge.describe()
    assert set(DESCRIBE_REQUIRED) <= set(d) and d["reading"] == reading and d["model"] == "TODO-model"
    want = {"a": ["audio"], "v": ["video"], "av": ["video", "audio"]}[reading]
    assert d["streams"] == want and sorted(d["input"]) == sorted(want)
    samples = list(b.reader("fold0", rows=range(0, 2)))
    header = [int(s.streams["audio"].info["n_samples"]) for s in samples]
    feats, pos, used = F.encode_prepared(bridge, samples)
    n_tok = (8 * 14 * 14 if "video" in want else 0) + (mod.AUDIO_T * mod.AUDIO_F if "audio" in want else 0)
    assert np.asarray(feats).shape == (2, n_tok, mod.D) and np.asarray(pos).shape == (2, n_tok, 4)
    for u, n in zip(used, header, strict=True):
        assert sorted(u) == sorted(want)
        if "audio" in want:
            assert u["audio"]["pad"] == [0, 0] and all(0 <= lo < hi <= n for lo, hi in u["audio"]["samples"])
            assert u["audio"]["samples"] == [[0, n]]
        if "video" in want:
            assert len(u["video"]["times"]) == mod.N_FRAMES
