"""Folder tests of fma_small_genre (run: ``python -m pytest "$(yavih bench path fma_small_genre)/tests" -q -p no:cacheprovider``).

Three groups:

* the yaml, manifest and classes facts, read with pyyaml and csv only;
* the core on synthetic media: ``make_manifest.py``'s derivation re-run on records rebuilt from the committed
  manifest, the reader and the bridge template on synthetic mp3s;
* the staged data (``tracks.csv``, the corrupt short mp3s), skipped when no data root is configured.

``yavih bench lint`` (run once per folder by the repository) checks the layout, the hashes, the conformance fixture
and the README.md / setup.md structure; nothing here re-runs it or pins documentation wording.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from yavih.testing import folder as F

HERE = F.folder_of(__file__)
_isolated_yavih_home = F.isolated_yavih_home
spec, rows, classes, mm, template = F.spec, F.rows, F.classes, F.mm, F.template

READOUT = "clf"
HEADLINE = "acc"
STREAMS = {"audio": "audio"}
CLIPS = {"training": 6397, "validation": 800, "test": 800}
READINGS = ["a"]
EXTERNAL: list[str] = []
HAS_EVAL = False
GENRES = ["Hip-Hop", "Pop", "Folk", "Experimental", "Rock", "International", "Electronic", "Instrumental"]  # X-ARES class_label_maps
INFO_KEYS = ["duration_s", "sample_rate", "n_samples", "channels", "container", "bytes"]
# The three no-audio training tracks make_manifest.py excludes: (track_id, genre_top, artist id) from tracks.csv.
EXCLUDED = [("99134", "Electronic", "18011"), ("108925", "Rock", "18943"), ("133297", "Experimental", "21774")]
SHORT = {"098565", "098567", "098569"}


# ----------------------------------------------------------------------------- yaml + files


def test_sha256_matches(spec: dict):
    F.assert_manifest_hashes(HERE, spec)


def test_splits_assigned_once(spec: dict, rows: list[dict[str, str]]):
    counts = F.assert_splits_assigned_once(spec, rows)
    assert {s: counts[s] for s in CLIPS} == CLIPS == spec["budget"]["clips"]
    # the official validation split is the probe's selection rows: read, never trained on, never scored
    assert spec["splits"]["validation"] == ["validation"] and spec["splits"]["unused"] == []
    assert spec["splits"]["train"] == ["training"] and spec["splits"]["eval"] == ["test"] and spec["splits"]["folds"] is None


def test_metric_names_resolve(spec: dict):
    F.assert_metric_names_resolve(HERE, spec)
    m = spec["metrics"]
    assert spec["scorer"] == READOUT and m["headline"] == HEADLINE
    assert m["list"] == ["acc", "n_eval", "n_train"] and m["floors"] == ["acc_floor"] and m["controls"] == []
    assert m["chance"] == {"acc": 0.125} and m["ci"] == {"acc": "binomial"} and m["aggregation"] is None


def test_yaml_identity(spec: dict):
    ic = spec["input_contract"]
    assert {k: v["kind"] for k, v in spec["fields"].items() if v.get("storage", "file") == "file"} == STREAMS
    assert set(ic["handed_over"]) == set(ic["info"]) == set(STREAMS)
    assert ic["info"]["audio"] == INFO_KEYS and ic["facts"] == [] and ic["materialize"] is None
    assert [e["name"] for e in spec["external"] or []] == EXTERNAL
    assert (HERE / "eval.py").is_file() is HAS_EVAL
    assert spec["protocol"] == {"clip_seconds": 30.0, "train_draw": None, "views": "none"}
    assert spec["manifest"]["label"]["kind"] == "single" and spec["readout_params"] == {}


def test_manifest_schema(rows: list[dict[str, str]]):
    assert list(rows[0]) == ["clip_id", "labels", "split", "rel_path", "artist_id", "smoke"]
    ids = [r["clip_id"] for r in rows]
    assert len(set(ids)) == len(ids) == 7997 and ids == sorted(ids)          # tracks.csv order: ascending track_id
    for r in rows:
        assert re.fullmatch(r"\d{6}", r["clip_id"]) and r["artist_id"].isdigit()
        assert r["rel_path"] == f"fma_small/{r['clip_id'][:3]}/{r['clip_id']}.mp3"   # mdeff/fma utils.get_audio_path
    assert not {t for t, _, _ in EXCLUDED} & {str(int(i)) for i in ids}
    assert SHORT <= set(ids)


def test_classes_and_balance(classes: list[dict[str, str]], rows: list[dict[str, str]]):
    assert [c["name"] for c in classes] == GENRES and [int(c["index"]) for c in classes] == list(range(8))
    per = Counter((r["split"], r["labels"]) for r in rows)
    assert {per[("test", g)] for g in GENRES} == {per[("validation", g)] for g in GENRES} == {100}
    assert {g: per[("training", g)] for g in GENRES} == {g: 799 if g in ("Electronic", "Experimental", "Rock") else 800 for g in GENRES}


def test_artists_never_span_two_splits(rows: list[dict[str, str]]):
    splits_of: dict[str, set[str]] = {}
    for r in rows:
        splits_of.setdefault(r["artist_id"], set()).add(r["split"])
    assert all(len(s) == 1 for s in splits_of.values())


def test_smoke_rows(rows: list[dict[str, str]]):
    """One row per genre in each split, and the first short (corrupt) training clip."""
    smoke = [r for r in rows if r["smoke"]]
    assert {r["smoke"] for r in rows} == {"", "1"}
    for split in ("training", "validation", "test"):
        assert sorted({r["labels"] for r in smoke if r["split"] == split}) == sorted(GENRES)
    assert [r["clip_id"] for r in smoke if r["clip_id"] in SHORT] == ["098565"]
    assert Counter(r["split"] for r in smoke) == {"training": 9, "validation": 8, "test": 8}


def test_curation_sums(spec: dict, rows: list[dict[str, str]]):
    up = spec["manifest"]["upstream"]
    cur = up["curation"]
    counts = Counter(r["split"] for r in rows)
    assert sum(v["listed"] for v in cur["per_split"].values()) + sum(cur["excluded"].values()) == cur["total_upstream"] == up["rows"] == 8000
    for s, v in cur["per_split"].items():
        assert v["listed"] == counts[s] and v["staged"] == v["listed"] - v["missing"]
    assert cur["excluded"] == {"no_audio": 3} and cur["short_clips"] == len(SHORT)
    assert cur["leakage_audit"]["excluded"] == 0
    assert up["upstream_files"] == {"fma_metadata/tracks.csv": up["sha256"]} == {"fma_metadata/tracks.csv": spec["source"]["sha256"]["fma_metadata/tracks.csv"]}


def test_pins_agree(spec: dict, mm):
    sha = spec["source"]["sha256"]
    assert sha["fma_small.zip"] == mm.SMALL_ZIP_SHA256 and sha["fma_metadata.zip"] == mm.METADATA_ZIP_SHA256
    assert sha["fma_metadata/tracks.csv"] == mm.TRACKS_SHA256 and spec["source"]["revision"] == mm.UPSTREAM_COMMIT
    assert list(mm.CLASSES) == GENRES
    for step in ("01_download.sh", "02_verify.sh"):
        text = (HERE / "prepare" / step).read_text()
        assert mm.TRACKS_SHA256 in text and sha["fma_small/checksums"] in text
    dl = (HERE / "prepare" / "01_download.sh").read_text()
    assert mm.SMALL_ZIP_SHA256 in dl and mm.METADATA_ZIP_SHA256 in dl


# ----------------------------------------------------------------------------- prepare/


def test_prepare_scripts_present():
    names = sorted(p.name for p in (HERE / "prepare").iterdir() if p.is_file())
    assert names == ["01_download.sh", "02_verify.sh", "03_make_manifest.sh"]
    assert all(re.match(r"^\d+_[A-Za-z0-9_.-]+\.(?:sh|py)$", n) for n in names), names


# ----------------------------------------------------------------------------- make_manifest.py


def _tracks_from_manifest(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """The four columns make_manifest.py reads from tracks.csv, for the 8 000 small tracks (the committed rows plus
    the three excluded ones), in track_id order; plus one track of another subset, which must be ignored."""
    recs = [{"track_id": str(int(r["clip_id"])), "subset": "small", "split": r["split"], "genre_top": r["labels"],
             "artist_id": r["artist_id"]} for r in rows]
    recs += [{"track_id": t, "subset": "small", "split": "training", "genre_top": g, "artist_id": a} for t, g, a in EXCLUDED]
    recs.append({"track_id": "3", "subset": "large", "split": "training", "genre_top": "", "artist_id": "1"})
    return sorted(recs, key=lambda r: int(r["track_id"]))


def test_make_manifest_check(mm, rows: list[dict[str, str]]):
    """The derivation of make_manifest.py re-derives manifest.csv byte for byte from the tracks.csv columns it reads
    (rebuilt from the committed manifest: tracks.csv itself is 260 MB) and classes.csv from its class map."""
    from yavih.freeze import csv_bytes

    kept, excluded = mm.derive(_tracks_from_manifest(rows))
    assert [r["clip_id"] for r in excluded] == ["099134", "108925", "133297"]
    assert csv_bytes(mm.MANIFEST_COLUMNS, mm.manifest_rows(kept)) == F.read_manifest_bytes(HERE)
    assert mm.classes_bytes() == (HERE / "classes.csv").read_bytes()
    assert mm.artist_audit(kept + excluded) == 0
    broken = _tracks_from_manifest(rows)
    broken[10]["genre_top"] = "Rock" if broken[10]["genre_top"] != "Rock" else "Pop"
    with pytest.raises(SystemExit):
        mm.derive(broken)  # the release is balanced: a moved label is refused


def test_make_manifest_refuses_other_metadata(mm, tmp_path: Path):
    bad = tmp_path / "tracks.csv"
    bad.write_text(",set,set\n,split,subset\ntrack_id,,\n2,training,small\n")
    with pytest.raises(SystemExit, match="sha256"):
        mm.main(["--no-media", "--metadata", str(bad), "--check"])


META_ROOT = F.site_root(HERE, "media_root", needs=("fma_metadata/tracks.csv",))
MEDIA_ROOT = F.site_root(HERE, "media_root", needs=("fma_small/098/098565.mp3",))


@pytest.mark.skipif(META_ROOT is None, reason="fma_metadata not staged on this machine")
def test_make_manifest_check_staged_metadata(mm, capsys: pytest.CaptureFixture):
    """``make_manifest.py --no-media --check`` on the staged official tracks.csv: exit 0 and the yaml's upstream block."""
    assert mm.main(["--no-media", "--metadata", str(META_ROOT / "fma_metadata" / "tracks.csv"), "--check"]) == 0
    report = json.loads(capsys.readouterr().out)
    y = F.load_yaml(HERE)
    assert report["manifest"]["sha256"] == y["manifest"]["sha256"] and report["manifest"]["classes_sha256"] == y["manifest"]["classes_sha256"]
    assert report["upstream"] == {k: v for k, v in y["manifest"]["upstream"].items() if k != "note"}


# ----------------------------------------------------------------------------- synthetic mp3s


def _write_mp3(path: Path, seconds: float, sr: int, channels: int, seed: int) -> None:
    sf = pytest.importorskip("soundfile")
    if "MP3" not in sf.available_formats():
        pytest.skip("this libsndfile cannot write MP3")
    t = np.arange(int(seconds * sr)) / sr
    tone = 0.3 * np.sin(2 * np.pi * (220 + 40 * seed) * t) + 0.05 * np.random.default_rng(seed).standard_normal(t.size)
    sf.write(path, np.repeat(tone[:, None], channels, axis=1).astype(np.float32), sr, format="MP3")


class _FileStream:
    """Stand-in for ``yavih.sample.RawStream`` over a local mp3, with the header facts the census would give."""

    def __init__(self, path: Path):
        from yavih.media.info import probe_info

        self.name, self.kind, self.path, self.member = "audio", "audio", str(path), None
        self.info = probe_info(str(path), "audio")

    def bytes(self) -> bytes:
        return Path(self.path).read_bytes()

    def open(self):
        return open(self.path, "rb")


def test_bridge_template_describe_keys(template):
    from yavih import Benchmark
    from yavih.bridge import DESCRIBE_REQUIRED, validate_describe

    cls = template.FmaSmallGenreBridge
    bench = Benchmark.from_dir(HERE)
    bridge = cls(bench.view(), {})
    d = bridge.describe()
    assert set(DESCRIBE_REQUIRED) <= set(d), set(DESCRIBE_REQUIRED) - set(d)
    assert d["reading"] in READINGS and set(d["input"]) <= set(STREAMS) and d["views"] == 1
    a = d["input"]["audio"]
    assert a["temporal"] == {"rule": "segments", "n": 3, "length_s": 10.0, "span": [0.0, 30.0], "pad": "zeros"}
    assert a["decoder"]["lib"] == "pyav" and a["front_end"]["dither"] == 0.0
    validate_describe(d, bridge, bench)


@pytest.mark.parametrize("seconds,sr,channels", [(30.0, 44100, 2), (29.97, 48000, 2), (1.5, 22050, 1)])
def test_bridge_template_reads_the_declared_windows(tmp_path: Path, template, seconds, sr, channels):
    """``used`` is the declared ``segments`` rule on the clip's facts (what validate recomputes), the windows hold the
    decoded mono samples at the stored rate and zeros past the end, and N / D do not depend on the clip."""
    from yavih.media.rules import audio_ranges

    p = tmp_path / "c.mp3"
    _write_mp3(p, seconds, sr, channels, seed=1)
    st = _FileStream(p)
    bridge = template.FmaSmallGenreBridge(SimpleNamespace(name="fma_small_genre"), {})
    sample = SimpleNamespace(row=0, clip_id="000001", split="test", streams={"audio": st}, meta={"facts": {}})
    feats, pos, used = F.encode_prepared(bridge, [sample])
    ranges, (pl, pr) = audio_ranges(template.TEMPORAL, st.info)
    assert used == [{"audio": {"samples": [[int(lo), int(hi)] for lo, hi in ranges.tolist()], "pad": [int(pl), int(pr)]}}]
    assert pos is None and np.asarray(feats).shape == (1, 30, 2)
    wav = sample.prepared["wav"]
    ns = int(st.info["n_samples"])
    assert wav.shape == (3, int(round(10.0 * sr))) and wav.dtype == np.float32
    decoded = template._decode_tolerant(st)
    assert decoded.shape == (ns, channels)
    flat = wav.reshape(-1)
    assert np.allclose(flat[:ns], decoded.mean(axis=1)) and np.all(flat[ns:] == 0)


def test_reader_smoke_synthetic_raw(tmp_path: Path):
    """The reader hands over each stored mp3 byte for byte with its header facts and ``meta == {"facts": {}}``; a short
    file is handed over as stored; canaries equal their originals."""
    from yavih import Benchmark

    m = Benchmark.from_dir(HERE).manifest("test")
    media = tmp_path / "media"
    specs = [(30.0, 44100, 2), (29.97, 48000, 2), (1.5, 22050, 1), (30.0, 44100, 1)]
    for i, (sec, sr, ch) in enumerate(specs):
        p = media / m.media[i]["audio"]
        p.parent.mkdir(parents=True, exist_ok=True)
        _write_mp3(p, sec, sr, ch, seed=i)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    samples = list(b.reader("test", rows=range(4), batch_size=1, canaries=1))
    assert [s.row for s in samples[:4]] == list(range(4)) and len(samples) == 5
    for s, (sec, sr, ch) in zip(samples[:4], specs, strict=True):
        assert set(s.streams) == {"audio"} and s.meta == {"facts": {}} and s.split == "test"
        st = s.streams["audio"]
        f = media / m.media[s.row]["audio"]
        assert st.kind == "audio" and st.bytes() == f.read_bytes()
        assert all(st.info[k] is not None for k in INFO_KEYS)
        assert (st.info["sample_rate"], st.info["channels"], st.info["container"], st.info["bytes"]) == (sr, ch, "mp3", f.stat().st_size)
        assert st.info["duration_s"] == pytest.approx(sec, abs=0.1)
    c = samples[4]
    assert c._canary_of == c.row and c.streams["audio"].bytes() == samples[c.row].streams["audio"].bytes()


# ----------------------------------------------------------------------------- staged media


@pytest.mark.skipif(MEDIA_ROOT is None, reason="fma_small not staged on this machine")
def test_template_decodes_the_corrupt_short_clips(template):
    """The three short training mp3s break inside their first 1.6 s: the template's tolerant decode returns what the
    decoder can read (fewer samples than the header's n_samples) instead of raising, and `used` stays the rule's."""
    for tid in sorted(SHORT):
        st = _FileStream(MEDIA_ROOT / "fma_small" / tid[:3] / f"{tid}.mp3")
        wav = template._decode_tolerant(st)
        assert 0 < wav.shape[0] < int(st.info["n_samples"]) and wav.shape[1] == st.info["channels"]
        bridge = template.FmaSmallGenreBridge(SimpleNamespace(name="fma_small_genre"), {})
        sample = SimpleNamespace(row=0, clip_id=tid, split="training", streams={"audio": st}, meta={"facts": {}})
        feats, _, used = F.encode_prepared(bridge, [sample])
        assert np.isfinite(np.asarray(feats)).all() and used[0]["audio"]["samples"][0] == [0, int(st.info["n_samples"])]


@pytest.mark.skipif(MEDIA_ROOT is None, reason="fma_small not staged on this machine")
def test_staged_checksums_cover_the_manifest(rows: list[dict[str, str]]):
    listed = {}
    with open(MEDIA_ROOT / "fma_small" / "checksums", encoding="utf-8") as fh:
        for line in csv.reader(io.StringIO(fh.read()), delimiter=" "):
            listed[line[-1]] = line[0]
    assert {r["rel_path"].split("/", 1)[1] for r in rows} <= set(listed)
    digest = hashlib.sha256((MEDIA_ROOT / "fma_small" / "checksums").read_bytes()).hexdigest()
    assert digest == F.load_yaml(HERE)["source"]["sha256"]["fma_small/checksums"]
