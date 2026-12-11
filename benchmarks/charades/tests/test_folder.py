"""Folder tests of charades (run: ``python -m pytest "$(yavih bench path charades)/tests" -q -p no:cacheprovider``).

What nothing else checks (``yavih bench lint``, run once per folder by the repository, covers the layout, the yaml,
the hashes, the conformance fixture and the README.md / setup.md structure):

* the frozen facts: rows per split, columns and charsets, the 157-class vocabulary, multi-hot labels sorted by
  index, every class present in both splits, the curation sums, the floor and chance values, the smoke rows, the pins
  shared by ``make_manifest.py``, the prepare steps and ``benchmark.yaml``;
* ``make_manifest.py --no-media --metadata --check`` on stand-in annotation files rebuilt from the committed manifest
  (with the excluded no-action videos added and the pinned digests replaced by the stand-ins'), so the derivation runs
  anywhere; on the real files when the site has them staged;
* prepare step 02 on two small zips;
* the reader on synthetic mp4s written for a few manifest rows, and the bridge template on what it hands over;
* the checks against the staged files (the annotation files, real-media reader smoke) skip when they are absent.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pytest

from yavih.testing import folder as F

HERE = F.folder_of(__file__)
spec, rows, classes = F.spec, F.rows, F.classes

READOUT = "clf"
HEADLINE = "map"
STREAMS = {"video": "video"}
CLIPS = {"train": 7811, "test": 1814}
READINGS = ["v"]
EXTERNAL: list[str] = []
HAS_EVAL = False
NUM_CLASSES = 157
COLUMNS = ["clip_id", "rel_media", "labels", "split", "length_s", "verified", "smoke"]
INFO_KEYS = ["duration_s", "fps", "n_frames", "width", "height", "container", "bytes"]
MANIFEST_SHA256 = "1669957bee33aa74d7a3fee87a0e868ed84ef301b7149f5d9783f7aadce8f34d"


@pytest.fixture
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No site configuration: data roots come only from what a test passes."""
    monkeypatch.setenv("YAVIH_CONFIG", str(tmp_path / "_no_such_config.toml"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("YAVIH_HOME", str(tmp_path / "yavih_home"))
    monkeypatch.delenv("YAVIH_DATA__CHARADES__MEDIA_ROOT", raising=False)
    return tmp_path


def _multi_hot(rows: list[dict[str, str]], split: str) -> np.ndarray:
    sel = [r for r in rows if r["split"] == split]
    y = np.zeros((len(sel), NUM_CLASSES), dtype=bool)
    for i, r in enumerate(sel):
        for mid in r["labels"].split(";"):
            y[i, int(mid[1:])] = True
    return y


# ----------------------------------------------------------------------------- yaml + files


def test_sha256_matches(spec: dict):
    F.assert_manifest_hashes(HERE, spec)
    assert spec["manifest"]["sha256"] == MANIFEST_SHA256


def test_splits_assigned_once(spec: dict, rows: list[dict[str, str]]):
    counts = F.assert_splits_assigned_once(spec, rows)
    assert {s: counts[s] for s in CLIPS} == CLIPS == spec["budget"]["clips"]
    assert spec["splits"]["train"] == ["train"] and spec["splits"]["eval"] == ["test"]


def test_metric_names_resolve(spec: dict):
    F.assert_metric_names_resolve(HERE, spec)
    assert spec["scorer"] == READOUT and spec["metrics"]["headline"] == HEADLINE
    assert spec["metrics"]["list"] == ["map", "effective_pos_classes", "n_eval"] and spec["metrics"]["floors"] == ["map_floor"]
    assert spec["manifest"]["label"]["kind"] == "multi" and spec["manifest"]["label"]["class_key"] == "mid"
    assert spec["protocol"]["train_draw"] is None  # every labelled train video, no cap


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
        assert re.fullmatch(r"[A-Z0-9]{5}", r["clip_id"]), r["clip_id"]
        assert r["rel_media"] == f"Charades_v1_480/{r['clip_id']}.mp4"
        assert float(r["length_s"]) > 0 and r["verified"] in ("Yes", "No") and r["smoke"] in ("", "1")
    assert len({r["clip_id"] for r in rows}) == len(rows)
    # file order: the train CSV first, then the test CSV (the source's order; never re-sorted)
    assert [r["split"] for r in rows] == ["train"] * CLIPS["train"] + ["test"] * CLIPS["test"]


def test_classes_are_the_vocabulary(classes: list[dict[str, str]]):
    assert [int(c["index"]) for c in classes] == list(range(NUM_CLASSES))
    assert [c["mid"] for c in classes] == [f"c{i:03d}" for i in range(NUM_CLASSES)]
    names = [c["name"] for c in classes]
    assert len(set(names)) == NUM_CLASSES
    assert (names[0], names[8], names[156]) == ("Holding some clothes", "Opening a door", "Someone is eating something")


def test_labels_multi_hot_sorted_and_complete(rows: list[dict[str, str]]):
    for r in rows:
        mids = r["labels"].split(";")
        assert mids and mids == sorted(set(mids)), r["clip_id"]
    for split in CLIPS:
        y = _multi_hot(rows, split)
        assert y.any(axis=0).all(), split  # every class has a positive in both splits
    pos = _multi_hot(rows, "test").sum(axis=0)
    assert (int(pos.min()), int(pos.max()), int(pos.sum())) == (6, 430, 16285)


def test_floor_and_chance(spec: dict, rows: list[dict[str, str]]):
    """map_floor scores every test video with the train prevalence: constant per class, so each class's AP is its test
    prevalence and the floor is the mean test prevalence, the value of metrics.chance."""
    from yavih.metrics.classification import macro_average_precision

    y = _multi_hot(rows, "test")
    prev = _multi_hot(rows, "train").mean(axis=0)
    floor = macro_average_precision(np.broadcast_to(prev, y.shape), y)
    assert floor == pytest.approx(y.mean(), abs=1e-12)
    assert round(floor, 6) == spec["metrics"]["chance"]["map"] == 0.057181
    rng = np.random.default_rng(0)
    r = np.mean([macro_average_precision(rng.standard_normal(y.shape), y) for _ in range(20)])
    assert 0.0595 < r < 0.0625


def _official_ap(conf: np.ndarray, labels: np.ndarray) -> float:
    """Per-class AP of the official scorer, transcribed: Charades_v1_classify.m in Charades.zip (sha256 c616913e...),
    function THUMOSeventclspr. MATLAB's sort is stable, so tied scores rank in file order."""
    order = np.argsort(-conf, kind="stable")
    tp = labels[order]
    prec = np.cumsum(tp) / np.arange(1, len(conf) + 1)
    return prec[tp].sum() / labels.sum()


def test_map_is_the_official_script(rows: list[dict[str, str]]):
    """The core map equals the official script's MAP, and the 49 test videos without actions (score -inf and no
    label in the script) change nothing: excluding them from the manifest is the official population."""
    from yavih.metrics.classification import macro_average_precision

    y = _multi_hot(rows, "test")
    rng = np.random.default_rng(0)
    s = rng.standard_normal(y.shape) + y  # no ties
    y49 = np.vstack([y, np.zeros((49, y.shape[1]), dtype=bool)])
    s49 = np.vstack([s, np.full((49, y.shape[1]), -np.inf)])
    official = np.mean([_official_ap(s49[:, c], y49[:, c]) for c in range(NUM_CLASSES)])
    assert official == pytest.approx(macro_average_precision(s, y), abs=1e-12)


def test_curation_sums(spec: dict, rows: list[dict[str, str]]):
    up = spec["manifest"]["upstream"]
    cur = up["curation"]
    listed = sum(v["listed"] for v in cur["per_split"].values())
    assert listed + sum(cur["excluded"].values()) == cur["total_upstream"] == up["rows"] == 9848
    assert listed == len(rows)
    assert {s: v["listed"] for s, v in cur["per_split"].items()} == CLIPS
    assert cur["excluded"] == {"train_no_actions": 174, "test_no_actions": 49}


def test_smoke_rows(rows: list[dict[str, str]]):
    """A few rows of each split, marked by yavih.freeze.smoke_marks over the rows' classes: many classes, never all rows."""
    covered = {}
    for split in CLIPS:
        marked = [r for r in rows if r["split"] == split and r["smoke"] == "1"]
        assert len(marked) == 32, split
        covered[split] = len({m for r in marked for m in r["labels"].split(";")})
    assert covered == {"train": 91, "test": 130}


def test_pins_agree(spec: dict):
    mm = F.load_module(HERE / "make_manifest.py", "charades_make_manifest_pins")
    up = spec["manifest"]["upstream"]
    assert up["upstream_files"] == {mm.ARCHIVE: mm.ARCHIVE_SHA256, **mm.UPSTREAM_FILES}
    assert up["sha256"] == mm.UPSTREAM_FILES["Charades_v1_test.csv"]
    for name, sha in up["upstream_files"].items():
        assert spec["source"]["sha256"][name] == sha
    step1 = (HERE / "prepare" / "01_download.sh").read_text(encoding="utf-8")
    for name in ("Charades.zip", "Charades_v1_480.zip"):
        assert re.search(rf"^{re.escape(name)} \d+ {spec['source']['sha256'][name]}$", step1, re.M), name
    step2 = F.load_module(HERE / "prepare" / "02_extract.py", "charades_extract_pins")
    assert {k.split("/", 1)[1]: v for k, v in step2.PINNED.items()} == mm.UPSTREAM_FILES
    step3 = (HERE / "prepare" / "03_make_manifest.sh").read_text(encoding="utf-8")
    assert spec["manifest"]["sha256"] in step3 and spec["manifest"]["classes_sha256"] in step3


# ----------------------------------------------------------------------------- prepare/


def test_prepare_scripts_present():
    names = sorted(p.name for p in (HERE / "prepare").iterdir() if p.is_file())
    assert names == ["01_download.sh", "02_extract.py", "03_make_manifest.sh"]
    assert all(re.match(r"^\d+_[A-Za-z0-9_.-]+\.(?:sh|py)$", n) for n in names), names


def test_extract_step_on_small_zips(tmp_path: Path, capsys: pytest.CaptureFixture):
    """Step 02 extracts both zips, keeps what is already there, and refuses a tree that is not the release's."""
    import zipfile

    step2 = F.load_module(HERE / "prepare" / "02_extract.py", "charades_extract_small")
    with zipfile.ZipFile(tmp_path / "Charades.zip", "w") as z:
        z.writestr("Charades/README.txt", "readme")
    with zipfile.ZipFile(tmp_path / "Charades_v1_480.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("Charades_v1_480/", "")
        z.writestr("Charades_v1_480/AAAAA.mp4", b"\x00" * 100)
    with pytest.raises(FileNotFoundError):  # the pinned annotation files are not in this stand-in
        step2.main(["--root", str(tmp_path)])
    assert (tmp_path / "Charades_v1_480" / "AAAAA.mp4").read_bytes() == b"\x00" * 100
    assert (tmp_path / "Charades" / "README.txt").read_text() == "readme"
    assert step2.extract(tmp_path / "Charades_v1_480.zip", tmp_path, recheck=True) == (0, 1, 1)


# ----------------------------------------------------------------------------- make_manifest.py


def _stand_in_files(rows: list[dict[str, str]], classes: list[dict[str, str]]) -> dict[str, bytes]:
    """Annotation files rebuilt from the committed manifest and classes: one CSV row per listed video (its labels as
    actions with made-up times, in reverse order, and quoted free-text fields), and after each of the first listed
    videos one excluded video (empty actions) with a fresh id, as many as the release has."""
    mm = F.load_module(HERE / "make_manifest.py", "charades_make_manifest_standin")
    taken = {r["clip_id"] for r in rows}
    fresh = (f"Z{k:04d}" for k in range(10000) if f"Z{k:04d}" not in taken)
    out = {}
    for split, fname in mm.SPLIT_FILES:
        buf = io.StringIO(newline="")
        w = csv.writer(buf, lineterminator="\r\n")
        w.writerow(mm.CSV_COLUMNS)
        subject = "TR01" if split == "train" else "TE01"
        for k, r in enumerate(x for x in rows if x["split"] == split):
            actions = ";".join(f"{m} {k % 7}.00 {k % 7 + 3}.50" for m in reversed(r["labels"].split(";")))
            w.writerow([r["clip_id"], subject, "Kitchen", "6", "7", r["verified"], "A person, then\nanother", "cup",
                        "", actions, r["length_s"]])
            if k < mm.NO_ACTIONS[split]:
                w.writerow([next(fresh), subject, "Bedroom", "", "", "No", "script", "", "", "", "30.00"])
        out[fname] = buf.getvalue().encode()
    out["Charades_v1_classes.txt"] = "".join(f"{c['mid']} {c['name']}\n" for c in classes).encode()
    return out


def test_make_manifest_check(tmp_path: Path, spec: dict, rows: list[dict[str, str]], classes: list[dict[str, str]],
                             capsys: pytest.CaptureFixture):
    mm = F.load_module(HERE / "make_manifest.py", "charades_make_manifest")
    meta = tmp_path / "meta"
    meta.mkdir()
    pins = {}
    for name, data in _stand_in_files(rows, classes).items():
        (meta / name).write_bytes(data)
        pins[name] = hashlib.sha256(data).hexdigest()
    assert mm.main(["--no-media", "--metadata", str(meta), "--check"], pins=pins) == 0
    report = json.loads(capsys.readouterr().out)
    up = {k: v for k, v in spec["manifest"]["upstream"].items() if k in report["upstream"]}
    assert report["upstream"] == up  # the printed block names the real pins, whatever the stand-ins hash to
    assert report["manifest"] == {"sha256": spec["manifest"]["sha256"], "classes_sha256": spec["manifest"]["classes_sha256"], "rows": len(rows)}
    assert report["derived"]["map_floor_test"] == spec["metrics"]["chance"]["map"]
    # the real pins refuse the stand-ins
    with pytest.raises(SystemExit, match="sha256"):
        mm.main(["--no-media", "--metadata", str(meta), "--check"])
    # an action with an unknown class is refused
    bad = (meta / "Charades_v1_test.csv").read_bytes().replace(b"c000 ", b"c999 ", 1)
    (meta / "Charades_v1_test.csv").write_bytes(bad)
    pins["Charades_v1_test.csv"] = hashlib.sha256(bad).hexdigest()
    with pytest.raises(SystemExit, match="known class"):
        mm.main(["--no-media", "--metadata", str(meta), "--check"], pins=pins)


META_ROOT = F.site_root(HERE, "media_root", needs=("Charades/Charades_v1_test.csv",))


@pytest.mark.skipif(META_ROOT is None, reason="Charades annotation files not staged on this machine")
def test_make_manifest_check_on_staged_files(spec: dict, capsys: pytest.CaptureFixture):
    mm = F.load_module(HERE / "make_manifest.py", "charades_make_manifest_staged")
    assert mm.main(["--no-media", "--metadata", str(META_ROOT / "Charades"), "--check"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["upstream"] == {k: v for k, v in spec["manifest"]["upstream"].items() if k in report["upstream"]}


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


def test_bridge_template_defaults_cover_the_video():
    """16 frames spread uniformly over the whole video (video-level labels); short side 256, centre crop 224
    (VideoGLUE's)."""
    from yavih.media.rules import crop_region, rule_times

    mod = F.load_module(HERE / "bridge_template.py", "charades_template_defaults")
    t = mod.CharadesBridge.TEMPORAL
    assert t == {"rule": "uniform", "n": 16, "span": "full", "edge": "error"}
    times = rule_times(t, {"duration_s": 30.0, "fps": 30.0, "n_frames": 900})
    assert len(times) == 16
    assert times == pytest.approx((np.arange(16) + 0.5) * 30.0 / 16)
    assert times.min() < 1.0 and times.max() > 29.0  # spans the video
    short = rule_times(t, {"duration_s": 2.0, "fps": 30.0, "n_frames": 60})
    assert short.min() >= 0 and short.max() <= 2.0  # inside the clip, no clamp needed
    y0, x0, y1, x1 = crop_region(mod.CharadesBridge.SPATIAL, 640, 480)
    assert y1 - y0 == pytest.approx(224 / 256) and x1 - x0 == pytest.approx(224 / round(640 * 256 / 480), abs=1e-3)


# ----------------------------------------------------------------------------- reader smoke on synthetic raw files


def _write_mp4(path: Path, *, width: int, height: int, seconds: float, fps: int) -> None:
    av = pytest.importorskip("av")
    path.parent.mkdir(parents=True, exist_ok=True)
    codec = "libx264" if "libx264" in av.codecs_available else "mpeg4"
    with av.open(str(path), "w", format="mp4") as c:
        s = c.add_stream(codec, rate=fps)
        s.width, s.height, s.pix_fmt = width, height, "yuv420p"
        for k in range(max(1, round(seconds * fps))):
            img = np.full((height, width, 3), (k * 7) % 256, dtype=np.uint8)
            img[: height // 2, : width // 2] = (255 - (k * 5) % 256)
            for pkt in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


# width, height, seconds, fps: landscape and portrait shapes (scaled down), a clip shorter than the 2.67-s window
GEOMS = [(214, 120, 4.0, 30), (120, 214, 3.0, 24), (160, 120, 2.0, 30), (214, 120, 5.0, 15)]


def _synthetic_media(root: Path, clip_ids: list[str]) -> None:
    for cid, (w, h, sec, fps) in zip(clip_ids, GEOMS[: len(clip_ids)], strict=True):
        _write_mp4(root / "Charades_v1_480" / f"{cid}.mp4", width=w, height=h, seconds=sec, fps=fps)


def test_reader_smoke_synthetic_raw(isolated: Path):
    """The reader hands over each stored mp4 byte for byte with the guaranteed info keys and ``meta == {"facts": {}}``;
    canaries equal their originals."""
    from yavih import Benchmark
    from yavih.sample import RawStream

    m = Benchmark.from_dir(HERE).manifest("test")
    ids = list(m.clip_id[:4])
    media = isolated / "media"
    _synthetic_media(media, ids)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    samples = list(b.reader("test", rows=range(0, 4), canaries=1))
    assert [s.row for s in samples[:4]] == [0, 1, 2, 3] and len(samples) == 5
    for s, (w, h, sec, fps) in zip(samples[:4], GEOMS, strict=True):
        assert set(s.streams) == {"video"} and s.meta == {"facts": {}} and s.split == "test"
        v = s.streams["video"]
        f = media / "Charades_v1_480" / f"{s.clip_id}.mp4"
        assert isinstance(v, RawStream) and v.kind == "video" and v.name == "video"
        assert Path(v.path).resolve() == f.resolve() and v.bytes() == f.read_bytes()
        with v.open() as fh:
            assert fh.read() == f.read_bytes()
        for k in INFO_KEYS:
            assert v.info[k] is not None, k
        assert (v.info["width"], v.info["height"]) == (w, h) and v.info["fps"] == pytest.approx(fps, rel=0.01)
        assert v.info["duration_s"] == pytest.approx(sec, abs=0.1) and v.info["bytes"] == f.stat().st_size
    c = samples[4]
    assert c._canary_of == c.row and c.streams["video"].bytes() == samples[c.row].streams["video"].bytes()


def test_reader_to_template_end_to_end(isolated: Path):
    """The template consumes what the reader hands over: N fixed, pos in [0, 1], ``used`` inside the media."""
    from yavih import Benchmark
    from yavih.bridge import validate_describe

    m = Benchmark.from_dir(HERE).manifest("train")
    ids = list(m.clip_id[:4])
    media = isolated / "media"
    _synthetic_media(media, ids)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    mod = F.load_module(HERE / "bridge_template.py", "charades_template_e2e")
    bridge = mod.CharadesBridge(b.view(), {})
    validate_describe(bridge.describe(), bridge, b)
    samples = list(b.reader("train", rows=range(0, 4)))
    feats, pos, used = F.encode_prepared(bridge, samples)
    n = (mod.N_FRAMES // mod.TUBELET) * mod.GRID * mod.GRID
    assert np.asarray(feats).shape == (4, n, 3) and np.asarray(pos).shape == (4, n, 4)
    assert ((pos[..., 1] >= 0) & (pos[..., 1] <= 1)).all()
    for s, u in zip(samples, used, strict=True):
        t = np.asarray(u["video"]["times"])
        assert len(t) == mod.N_FRAMES and (t >= 0).all() and (t <= s.streams["video"].info["duration_s"] + 1e-6).all()


# ----------------------------------------------------------------------------- reader smoke on local media


MEDIA_ROOT = F.site_root(HERE, "media_root", needs=("Charades_v1_480",))  # resolved at collection, before `isolated` hides the site config


@pytest.mark.skipif(MEDIA_ROOT is None, reason="Charades media not staged on this machine")
def test_reader_smoke_real_media(isolated: Path, rows: list[dict[str, str]]):
    from yavih import Benchmark

    b = Benchmark.from_dir(HERE, data={"media_root": str(MEDIA_ROOT)})
    length = {r["clip_id"]: float(r["length_s"]) for r in rows}
    for split in CLIPS:
        samples = list(b.reader(split, rows=range(0, 3)))
        assert [s.row for s in samples] == [0, 1, 2]
        for s in samples:
            v = s.streams["video"]
            assert max(v.info["width"], v.info["height"]) == 480 and v.info["container"] == "mp4"
            assert v.bytes()[4:8] == b"ftyp" and s.meta == {"facts": {}}
            assert v.info["duration_s"] == pytest.approx(length[s.clip_id], abs=1.0)
