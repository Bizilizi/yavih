"""Folder tests of ucf101 (run: ``python -m pytest "$(yavih bench path ucf101)/tests" -q -p no:cacheprovider``).

What nothing else checks (``yavih bench lint``, run once per folder by the repository, covers the layout, the yaml,
the hashes, the conformance fixture and the README.md / setup.md structure):

* the frozen facts: rows per group block, columns and charsets, the 101-class ``classInd.txt`` vocabulary, the smoke
  rows, the curation sums, the floor quoted in ``metrics.notes``, the pins shared by ``make_manifest.py``, the
  prepare steps and ``benchmark.yaml``;
* ``make_manifest.py --no-media --metadata --check`` on the seven official list files, rebuilt byte for byte from the
  committed manifest and classes (their sha256 must equal the pinned upstream digests), so it runs anywhere;
* the folder's scorer: the three official (train, test) pairs, and that it is the core ``clf`` scorer otherwise;
* the reader on synthetic avi files written for a few manifest rows, and the bridge template on what it hands over;
* the checks against the staged files (the list files, real-media reader smoke) skip when they are absent.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from yavih.testing import folder as F

HERE = F.folder_of(__file__)
_isolated_yavih_home = F.isolated_yavih_home
spec, rows, classes = F.spec, F.rows, F.classes

READOUT = "ucf101"
HEADLINE = "acc_mean"
STREAMS = {"video": "video"}
CLIPS = {"g01_07": 3783, "g08_14": 3734, "g15_21": 3696, "g22_25": 2107}
GROUPS = {"g01_07": range(1, 8), "g08_14": range(8, 15), "g15_21": range(15, 22), "g22_25": range(22, 26)}
HELD_OUT = ["g01_07", "g08_14", "g15_21"]  # official splits 1, 2, 3
READINGS = ["v"]
EXTERNAL: list[str] = []
HAS_EVAL = True
NUM_CLASSES = 101
COLUMNS = ["clip_id", "rel_media", "label", "split", "group", "smoke"]
INFO_KEYS = ["duration_s", "fps", "n_frames", "width", "height", "container", "bytes"]
MANIFEST_SHA256 = "49b02431d1c5c3884fddadbad635ff8fdfca305b1d97a04696ea731e6e16349d"


@pytest.fixture
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No site configuration: data roots come only from what a test passes."""
    monkeypatch.setenv("YAVIH_CONFIG", str(tmp_path / "_no_such_config.toml"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("YAVIH_HOME", str(tmp_path / "yavih_home"))
    monkeypatch.delenv("YAVIH_DATA__UCF101__MEDIA_ROOT", raising=False)
    return tmp_path


# ----------------------------------------------------------------------------- yaml + files


def test_sha256_matches(spec: dict):
    F.assert_manifest_hashes(HERE, spec)
    assert spec["manifest"]["sha256"] == MANIFEST_SHA256


def test_splits_assigned_once(spec: dict, rows: list[dict[str, str]]):
    counts = F.assert_splits_assigned_once(spec, rows)
    assert {s: counts[s] for s in CLIPS} == CLIPS == spec["budget"]["clips"]
    assert spec["splits"]["folds"] == list(CLIPS) and spec["splits"]["train"] == spec["splits"]["eval"] == []


def test_metric_names_resolve(spec: dict):
    """Every listed metric is a core metric of the scorer's family (``clf``): ``yavih.testing.folder``'s
    ``assert_metric_names_resolve`` checks the scorer's own name only, so the family is checked here."""
    from yavih.metrics.registry import REGISTRY, allows

    families = F.load_module(HERE / "eval.py", "ucf101_eval_metrics").SCORER.families()
    assert families == {"ucf101", "clf"}
    m = spec["metrics"]
    for name in [*m["list"], *m["floors"], *m["controls"]]:
        assert name in REGISTRY and allows(REGISTRY[name], families), name
    assert m["headline"] in m["list"] and set(m["chance"]) <= set(m["list"]) and set(m["ci"]) <= set(m["list"])
    assert spec["scorer"] == READOUT and spec["metrics"]["headline"] == HEADLINE
    assert spec["metrics"]["chance"] == {"acc_mean": round(1 / NUM_CLASSES, 6)}
    assert spec["metrics"]["aggregation"]["over"] == "folds"
    assert spec["protocol"]["train_draw"] is None  # every split trains on all its training clips
    # the probe selects on whole source videos: a (class, group) pair, since group numbers repeat across classes
    assert spec["protocol"]["holdout_groups"] == [spec["manifest"]["label"]["column"], "group"]
    assert spec["manifest"]["columns"]["group"]["role"] == "extra"


def test_yaml_identity(spec: dict):
    ic = spec["input_contract"]
    assert {k: v["kind"] for k, v in spec["fields"].items() if v.get("storage", "file") == "file"} == STREAMS
    assert set(ic["handed_over"]) == set(ic["info"]) == set(STREAMS)
    assert ic["info"]["video"] == INFO_KEYS and ic["facts"] == [] and ic["materialize"] is None
    assert [e["name"] for e in spec["external"] or []] == EXTERNAL
    assert (HERE / "eval.py").is_file() is HAS_EVAL
    assert spec["obtain"]["tier"] == "auto" and spec["source"]["kind"] == "public_url"


def test_manifest_columns_and_charsets(rows: list[dict[str, str]]):
    assert list(rows[0]) == COLUMNS
    for r in rows:
        m = re.fullmatch(r"v_([A-Za-z]+)_g(\d\d)_c(\d\d)", r["clip_id"])
        assert m, r["clip_id"]
        assert m[1].lower() == r["label"].lower()  # HandstandPushups / v_HandStandPushups_*: case differs, verbatim
        assert r["rel_media"] == f"UCF-101/{r['label']}/{r['clip_id']}.avi"
        assert int(m[2]) == int(r["group"]) and int(r["group"]) in GROUPS[r["split"]]
    assert len({r["clip_id"] for r in rows}) == len(rows)
    assert sum(r["clip_id"].startswith("v_HandStandPushups_") for r in rows) == 128


def test_list_order(rows: list[dict[str, str]], classes: list[dict[str, str]]):
    """The order of the official lists: class id, then group, then clip number."""
    index = {c["name"]: int(c["index"]) for c in classes}
    key = [(index[r["label"]], int(r["group"]), r["clip_id"]) for r in rows]
    assert key == sorted(key)


def test_classes_are_classind(classes: list[dict[str, str]], rows: list[dict[str, str]]):
    assert [int(c["index"]) for c in classes] == list(range(NUM_CLASSES))
    names = [c["name"] for c in classes]
    assert names[0] == "ApplyEyeMakeup" and names[36] == "HandstandPushups" and names[-1] == "YoYo"
    assert names == sorted(names, key=str.lower) and len(set(names)) == NUM_CLASSES
    for split in CLIPS:  # every block holds every class
        assert {r["label"] for r in rows if r["split"] == split} == set(names), split


def test_smoke_rows(rows: list[dict[str, str]], classes: list[dict[str, str]]):
    """16 per block: the first clip of each of the first 16 classes, so the smoke run trains and scores one class set."""
    first16 = [c["name"] for c in classes[:16]]
    for split in CLIPS:
        marked = [r for r in rows if r["split"] == split and r["smoke"] == "1"]
        assert [r["label"] for r in marked] == first16, split
        for r in marked:
            assert r == next(x for x in rows if x["split"] == split and x["label"] == r["label"])
    assert {r["smoke"] for r in rows} == {"1", ""}


def test_floor_and_majority(rows: list[dict[str, str]], classes: list[dict[str, str]]):
    """The numbers metrics.notes quotes: each split's train-majority class on its test clips, pooled, about 0.011."""
    order = [c["name"] for c in classes]
    hits = n = 0
    for held in HELD_OUT:
        tr = Counter(r["label"] for r in rows if r["split"] != held)
        te = Counter(r["label"] for r in rows if r["split"] == held)
        top = max(tr.values())
        majority = min((c for c, k in tr.items() if k == top), key=order.index)
        hits, n = hits + te[majority], n + sum(te.values())
        assert max(te.values()) / sum(te.values()) < 0.014
    assert (hits, n) == (123, 11213) and round(hits / n, 3) == 0.011
    assert len({(r["label"], r["group"]) for r in rows if r["split"] in HELD_OUT}) == 2121


def test_curation_sums(spec: dict, rows: list[dict[str, str]]):
    cur = spec["manifest"]["upstream"]["curation"]
    listed = sum(v["listed"] for v in cur["per_split"].values())
    assert listed + sum(cur["excluded"].values()) == cur["total_upstream"] == len(rows) == spec["manifest"]["upstream"]["rows"]
    assert {s: v["listed"] for s, v in cur["per_split"].items()} == CLIPS


def test_pins_agree(spec: dict):
    mm = F.load_module(HERE / "make_manifest.py", "ucf101_make_manifest_pins")
    up = spec["manifest"]["upstream"]
    assert up["upstream_files"] == mm.UPSTREAM_FILES and up["sha256"] == mm.SPLITS_ZIP_SHA256 == spec["source"]["sha256"][mm.SPLITS_ZIP]
    assert up["source"] == mm.UPSTREAM_SOURCE and mm.ROWS == CLIPS and list(mm.BLOCKS) == list(CLIPS)
    step1 = (HERE / "prepare" / "01_download.sh").read_text(encoding="utf-8")
    for name in ("UCF101.rar", mm.SPLITS_ZIP):
        assert re.search(rf"^{re.escape(name)} \d+ {spec['source']['sha256'][name]}$", step1, re.M), name
    step2 = (HERE / "prepare" / "02_extract.sh").read_text(encoding="utf-8")
    assert f"WANT_DIGEST={spec['source']['sha256']['avi.sha256sum']}" in step2 and "WANT_FILES=13320" in step2
    step3 = (HERE / "prepare" / "03_make_manifest.sh").read_text(encoding="utf-8")
    assert spec["manifest"]["sha256"] in step3 and spec["manifest"]["classes_sha256"] in step3


# ----------------------------------------------------------------------------- prepare/


def test_prepare_scripts_present():
    names = sorted(p.name for p in (HERE / "prepare").iterdir() if p.is_file())
    assert names == ["01_download.sh", "02_extract.sh", "03_make_manifest.sh"]
    assert all(re.match(r"^\d+_[A-Za-z0-9_.-]+\.(?:sh|py)$", n) for n in names), names


# ----------------------------------------------------------------------------- make_manifest.py


def _upstream_files(rows: list[dict[str, str]], classes: list[dict[str, str]]) -> dict[str, bytes]:
    """The seven official list files, rebuilt byte for byte from the committed manifest and classes (CRLF line
    ends; train lines carry the 1-based class id, test lines none; list order = manifest order)."""
    index = {c["name"]: int(c["index"]) for c in classes}

    def crlf(lines: list[str]) -> bytes:
        return "".join(f"{ln}\r\n" for ln in lines).encode("ascii")

    out = {"classInd.txt": crlf([f"{int(c['index']) + 1} {c['name']}" for c in classes])}
    for k, held in enumerate(HELD_OUT, start=1):
        path = lambda r: r["rel_media"].removeprefix("UCF-101/")  # noqa: E731
        out[f"trainlist0{k}.txt"] = crlf([f"{path(r)} {index[r['label']] + 1}" for r in rows if r["split"] != held])
        out[f"testlist0{k}.txt"] = crlf([path(r) for r in rows if r["split"] == held])
    return out


def test_make_manifest_check(tmp_path: Path, spec: dict, rows: list[dict[str, str]], classes: list[dict[str, str]],
                             capsys: pytest.CaptureFixture):
    mm = F.load_module(HERE / "make_manifest.py", "ucf101_make_manifest")
    meta = tmp_path / "meta"
    meta.mkdir()
    files = _upstream_files(rows, classes)
    assert set(files) == set(mm.UPSTREAM_FILES)
    for name, data in files.items():
        (meta / name).write_bytes(data)
        assert hashlib.sha256(data).hexdigest() == mm.UPSTREAM_FILES[name], name
    assert mm.main(["--no-media", "--metadata", str(meta), "--check"]) == 0
    report = json.loads(capsys.readouterr().out)
    up = {k: v for k, v in spec["manifest"]["upstream"].items() if k in report["upstream"]}
    assert report["upstream"] == up
    assert report["manifest"] == {"sha256": spec["manifest"]["sha256"], "classes_sha256": spec["manifest"]["classes_sha256"], "rows": len(rows)}
    assert report["derived"]["smoke_rows"] == {s: 16 for s in CLIPS}
    # a changed upstream file is refused (pinned sha256)
    (meta / "testlist01.txt").write_bytes(b"\r\n")
    with pytest.raises(SystemExit, match="sha256"):
        mm.main(["--no-media", "--metadata", str(meta), "--check"])


def test_make_manifest_refuses_a_list_that_is_not_a_group_partition(rows: list[dict[str, str]], classes: list[dict[str, str]]):
    """The encoding (split value = group block) holds only if trainlist0k / testlist0k are exactly the blocks."""
    mm = F.load_module(HERE / "make_manifest.py", "ucf101_make_manifest_partition")
    files = _upstream_files(rows, classes)
    lines = files["testlist01.txt"].decode().split("\r\n")
    moved = lines.pop(0)  # a group-1 clip moved from test to train in split 1
    files["testlist01.txt"] = "\r\n".join(lines).encode()
    files["trainlist01.txt"] = files["trainlist01.txt"] + f"{moved} 1\r\n".encode()
    with pytest.raises(SystemExit, match="split 1"):
        mm.derive(files)


META_ROOT = F.site_root(HERE, "media_root", needs=("ucfTrainTestlist/classInd.txt",))


@pytest.mark.skipif(META_ROOT is None, reason="UCF101 split lists not staged on this machine")
def test_staged_metadata_is_the_pinned_files(rows: list[dict[str, str]], classes: list[dict[str, str]]):
    for name, data in _upstream_files(rows, classes).items():
        assert (META_ROOT / "ucfTrainTestlist" / name).read_bytes() == data, name


# ----------------------------------------------------------------------------- the folder's scorer (eval.py)


def test_scorer_is_the_core_clf_on_the_official_pairs():
    from yavih.readouts import clf

    ev = F.load_module(HERE / "eval.py", "ucf101_eval_pairs")
    s = ev.SCORER
    assert (s.name, s.family, s.kind, s.version) == ("ucf101", "clf", "probe", 1)
    for field in ("label_kinds", "train", "head", "loss", "geometry", "head_families", "losses", "floor_outputs"):
        assert getattr(s, field) == getattr(clf.SCORER, field), field
    assert s.score is ev.run_ucf101 and s.conformance_population is not None
    pairs = ev.official_pairs(list(CLIPS))
    assert pairs == [(["g08_14", "g15_21", "g22_25"], "g01_07"), (["g01_07", "g15_21", "g22_25"], "g08_14"),
                     (["g01_07", "g08_14", "g22_25"], "g15_21")]
    from yavih.readouts.base import ProbeRefused

    with pytest.raises(ProbeRefused):
        ev.official_pairs(["train", "test"])


def test_official_pairs_are_the_official_lists(rows: list[dict[str, str]]):
    """Split k of the scorer trains on exactly trainlist0k and scores exactly testlist0k (counts of the lists)."""
    ev = F.load_module(HERE / "eval.py", "ucf101_eval_lists")
    n = Counter(r["split"] for r in rows)
    got = [(sum(n[b] for b in train), n[test]) for train, test in ev.official_pairs(list(CLIPS))]
    assert got == [(9537, 3783), (9586, 3734), (9624, 3696)]


def test_conformance_population_scores_three_splits():
    from yavih import Benchmark, conformance

    out = conformance.compute(Benchmark.from_dir(HERE))
    metrics = out["values"]["*"]["metrics"]
    assert metrics["n_folds"] == 3 and len(metrics["acc_per_fold"]) == 3
    assert metrics["n_eval"] == 3 * conformance.POPULATION["clf"]["fold"]


# ----------------------------------------------------------------------------- bridge template


def test_bridge_template_describe_keys():
    from yavih import Benchmark
    from yavih.bridge import DESCRIBE_REQUIRED, Bridge

    mod = F.load_module(HERE / "bridge_template.py")
    (cls,) = [v for v in vars(mod).values()
              if isinstance(v, type) and issubclass(v, Bridge) and v.__module__ == mod.__name__]
    d = cls(Benchmark.from_dir(HERE).view(), {}).describe()
    assert set(DESCRIBE_REQUIRED) <= set(d), set(DESCRIBE_REQUIRED) - set(d)
    assert d["reading"] in READINGS and set(d["input"]) <= set(STREAMS) and d["views"] == 1


def test_bridge_template_defaults_are_severes():
    """16 frames at 16 Hz from a centred 1.0-s clip; short side 128, centre crop 112 (SEVERE's evaluation clip)."""
    from yavih.media.rules import crop_region, rule_times

    mod = F.load_module(HERE / "bridge_template.py", "ucf101_template_defaults")
    t = mod.Ucf101Bridge.TEMPORAL
    assert t == {"rule": "fps", "fps": 16.0, "n": 16, "start": "centre_clamped", "phase": 0, "edge": "clamp"}
    times = rule_times(t, {"duration_s": 6.0, "fps": 25.0, "n_frames": 150})
    assert times == pytest.approx((6.0 - 1.0) / 2 + np.arange(16) / 16)
    short = rule_times(t, {"duration_s": 1.07, "fps": 29.97, "n_frames": 32})
    assert short.min() >= 0 and short.max() <= 1.07
    y0, x0, y1, x1 = crop_region(mod.Ucf101Bridge.SPATIAL, 320, 240)
    assert y1 - y0 == pytest.approx(112 / 128) and x1 - x0 == pytest.approx(112 / (320 * 128 / 240), abs=0.005)


# ----------------------------------------------------------------------------- reader smoke on synthetic raw files


def _write_avi(path: Path, *, width: int, height: int, seconds: float, fps: int, audio: bool) -> None:
    av = pytest.importorskip("av")
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w", format="avi") as c:
        s = c.add_stream("mpeg4", rate=fps)
        s.width, s.height, s.pix_fmt = width, height, "yuv420p"
        a = c.add_stream("mp2", rate=44100) if audio else None
        for k in range(max(1, round(seconds * fps))):
            img = np.full((height, width, 3), (k * 7) % 256, dtype=np.uint8)
            img[: height // 2, : width // 2] = (255 - (k * 5) % 256)
            for pkt in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)
        if a is not None:
            n = int(seconds * 44100)
            frame = av.AudioFrame.from_ndarray(np.zeros((1, n), dtype=np.int16), format="s16", layout="mono")
            frame.sample_rate = 44100
            for pkt in a.encode(frame):
                c.mux(pkt)
            for pkt in a.encode():
                c.mux(pkt)


# width, height, seconds, fps, audio track: the real rates (25, 29.97 rounded) and the 400 x 226 geometry
GEOMS = [(160, 120, 3.0, 25, False), (160, 120, 1.2, 30, True), (200, 113, 4.0, 25, False), (160, 120, 2.0, 30, True)]


def _synthetic_media(root: Path, rels: list[str]) -> None:
    for rel, (w, h, sec, fps, audio) in zip(rels, GEOMS[: len(rels)], strict=True):
        _write_avi(root / rel, width=w, height=h, seconds=sec, fps=fps, audio=audio)


def test_reader_smoke_synthetic_raw(isolated: Path):
    """The reader hands over each stored avi byte for byte with the guaranteed info keys and ``meta == {"facts": {}}``;
    canaries equal their originals."""
    from yavih import Benchmark
    from yavih.sample import RawStream

    m = Benchmark.from_dir(HERE).manifest("g01_07")
    rels = [m.media[i]["video"] for i in range(4)]
    media = isolated / "media"
    _synthetic_media(media, rels)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    samples = list(b.reader("g01_07", rows=range(0, 4), canaries=1))
    assert [s.row for s in samples[:4]] == [0, 1, 2, 3] and len(samples) == 5
    for s, (w, h, sec, fps, _) in zip(samples[:4], GEOMS, strict=True):
        assert set(s.streams) == {"video"} and s.meta == {"facts": {}} and s.split == "g01_07"
        v = s.streams["video"]
        f = media / m.media[s.row]["video"]
        assert isinstance(v, RawStream) and v.kind == "video" and v.name == "video"
        assert Path(v.path).resolve() == f.resolve() and v.bytes() == f.read_bytes()
        with v.open() as fh:
            assert fh.read() == f.read_bytes()
        for k in INFO_KEYS:
            assert v.info[k] is not None, k
        assert (v.info["width"], v.info["height"]) == (w, h) and v.info["fps"] == pytest.approx(fps, rel=0.01)
        assert v.info["container"] == "avi" and v.info["bytes"] == f.stat().st_size
        assert v.info["duration_s"] == pytest.approx(sec, abs=0.15)
    c = samples[4]
    assert c._canary_of == c.row and c.streams["video"].bytes() == samples[c.row].streams["video"].bytes()


def test_reader_to_template_end_to_end(isolated: Path):
    """The template consumes what the reader hands over: N fixed, pos in [0, 1], ``used`` inside the media."""
    from yavih import Benchmark
    from yavih.bridge import validate_describe

    m = Benchmark.from_dir(HERE).manifest("g22_25")
    rels = [m.media[i]["video"] for i in range(3)]
    media = isolated / "media"
    _synthetic_media(media, rels)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    mod = F.load_module(HERE / "bridge_template.py", "ucf101_template_e2e")
    bridge = mod.Ucf101Bridge(b.view(), {})
    validate_describe(bridge.describe(), bridge, b)
    samples = list(b.reader("g22_25", rows=range(0, 3)))
    feats, pos, used = F.encode_prepared(bridge, samples)
    n = (mod.N_FRAMES // mod.TUBELET) * mod.GRID * mod.GRID
    assert np.asarray(feats).shape == (3, n, 3) and np.asarray(pos).shape == (3, n, 4)
    assert ((pos[..., 1] >= 0) & (pos[..., 1] <= 1)).all()
    for s, u in zip(samples, used, strict=True):
        t = np.asarray(u["video"]["times"])
        assert len(t) == mod.N_FRAMES and (t >= 0).all() and (t <= s.streams["video"].info["duration_s"] + 1e-6).all()


# ----------------------------------------------------------------------------- reader smoke on local media


MEDIA_ROOT = F.site_root(HERE, "media_root", needs=("UCF-101",))  # resolved at collection, before `isolated` hides the site config


@pytest.mark.skipif(MEDIA_ROOT is None, reason="UCF101 media not staged on this machine")
def test_reader_smoke_real_media(isolated: Path):
    from yavih import Benchmark

    b = Benchmark.from_dir(HERE, data={"media_root": str(MEDIA_ROOT)})
    for split in CLIPS:
        samples = list(b.reader(split, rows=range(0, 3)))
        assert [s.row for s in samples] == [0, 1, 2]
        for s in samples:
            v = s.streams["video"]
            assert (v.info["width"], v.info["height"]) == (320, 240) and v.info["container"] == "avi"
            assert v.bytes()[:4] == b"RIFF" and v.bytes()[8:12] == b"AVI " and s.meta == {"facts": {}}


@pytest.mark.skipif(MEDIA_ROOT is None, reason="UCF101 media not staged on this machine")
def test_template_picks_frames_in_display_order_real_media(isolated: Path):
    """Packed-bitstream Xvid clips (gotcha 6): PyAV's frame.pts is out of order, the template's pick is not."""
    from yavih import Benchmark
    from yavih.media.decode import all_pts
    from yavih.media.rules import rule_times

    b = Benchmark.from_dir(HERE, data={"media_root": str(MEDIA_ROOT)})
    mod = F.load_module(HERE / "bridge_template.py", "ucf101_template_display_order")
    samples = list(b.reader("g01_07", rows=range(0, 4)))  # v_ApplyEyeMakeup_g01_c01..c04, all with B-frames
    assert any((np.diff(all_pts(s.streams["video"])) < 0).any() for s in samples)
    for s in samples:
        v = s.streams["video"]
        want = rule_times(mod.Ucf101Bridge.TEMPORAL, v.info)
        frames, pts = mod.frames_in_display_order(v, want)
        assert frames.shape == (mod.N_FRAMES, 240, 320, 3)
        assert np.abs(pts - want).max() <= 0.5 / v.info["fps"] + 1e-3, s.row


@pytest.mark.skipif(MEDIA_ROOT is None, reason="UCF101 media not staged on this machine")
def test_template_picks_frame_slots_of_not_coded_frames_real_media(isolated: Path, rows: list[dict[str, str]]):
    """Not-coded frames (gotcha 7): v_GolfSwing_g22_c01 decodes 248 pictures for 303 frame slots; the pick runs over
    the slots, so every reported time is within half a frame of the rule, and a held slot shows the previous picture."""
    from yavih import Benchmark
    from yavih.media.decode import all_pts
    from yavih.media.rules import rule_times

    b = Benchmark.from_dir(HERE, data={"media_root": str(MEDIA_ROOT)})
    mod = F.load_module(HERE / "bridge_template.py", "ucf101_template_not_coded")
    block = [r["clip_id"] for r in rows if r["split"] == "g22_25"]
    row = block.index("v_GolfSwing_g22_c01")
    (s,) = list(b.reader("g22_25", rows=range(row, row + 1)))
    v = s.streams["video"]
    assert v.info["n_frames"] == 303 and len(all_pts(v)) == 248
    want = rule_times(mod.Ucf101Bridge.TEMPORAL, v.info)
    frames, pts = mod.frames_in_display_order(v, want)
    assert frames.shape == (mod.N_FRAMES, 240, 320, 3)
    assert np.abs(pts - want).max() <= 0.5 / v.info["fps"] + 1e-3
    # times on the clip's frame grid that no decoded picture carries: their slot shows the picture before them
    grid = np.arange(303) / v.info["fps"]
    shown = np.sort(all_pts(v))
    gap = next(t for t in grid if np.abs(shown - t).min() > 1e-3 and t > shown[0])
    held, _ = mod.frames_in_display_order(v, [gap])
    before, _ = mod.frames_in_display_order(v, [shown[shown < gap].max()])
    assert np.array_equal(held, before)
