"""Folder tests of the ``urbansound8k`` benchmark.

Run with ``python -m pytest "$(yavih bench path urbansound8k)/tests" -q -p no:cacheprovider``.

Three groups:

* yaml / manifest tests read the folder files and run anywhere;
* tests that use the core (``Benchmark.from_dir``, the raw ``RawStream`` reader, ``yavih.media.rules``) and the
  ``make_manifest.py --check`` re-derivation from a ``metadata/UrbanSound8K.csv`` rebuilt from the committed
  manifest always run;
* the checks against the staged archive (metadata, real-media reader smoke) skip when it is absent.

``yavih bench lint`` (run once per folder by the repository) already checks the layout, the yaml, the hashes, the
conformance fixture and the README.md / setup.md structure; nothing here repeats it.
"""

from __future__ import annotations

import hashlib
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
spec, rows, classes = F.spec, F.rows, F.classes

FOLDS = [str(f) for f in range(1, 11)]
FOLD_SIZES = {"1": 873, "2": 888, "3": 925, "4": 990, "5": 936, "6": 823, "7": 838, "8": 806, "9": 816, "10": 837}
CLASSES = ["air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling", "engine_idling", "gun_shot",
           "jackhammer", "siren", "street_music"]
CROSS_FOLD_SOURCES = {"106905", "132016", "176638", "180937", "77751"}
INFO_KEYS = ["duration_s", "sample_rate", "n_samples", "channels", "container", "bytes"]
METADATA_HEADER = "slice_file_name,fsID,start,end,salience,fold,classID,class"


@pytest.fixture()
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No site config, no site census, no media-root override."""
    monkeypatch.setenv("YAVIH_CONFIG", str(tmp_path / "_no_such_config.toml"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("YAVIH_HOME", str(tmp_path / "yavih_home"))
    monkeypatch.delenv("YAVIH_DATA__URBANSOUND8K__MEDIA_ROOT", raising=False)
    return tmp_path


def _write_wav(path: Path, n_frames: int, seed: int, *, sr: int = 44100, channels: int = 2, subtype: str = "PCM_16") -> None:
    sf = pytest.importorskip("soundfile")
    x = np.random.default_rng(seed).uniform(-0.5, 0.5, (n_frames, channels)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, x, sr, subtype=subtype)


def _load_template():
    return F.load_module(HERE / "bridge_template.py")


# ----------------------------------------------------------------------------- yaml + files


def test_sha256_matches(spec: dict):
    F.assert_manifest_hashes(HERE, spec)


def test_manifest_schema_and_charsets(rows: list[dict[str, str]]):
    assert list(rows[0]) == ["clip_id", "labels", "split", "rel_path", "fsid", "start", "end", "salience", "smoke"]
    ids = [r["clip_id"] for r in rows]
    assert len(set(ids)) == len(ids) == 8732
    key_re, media_re = re.compile(r"^[A-Za-z0-9_.#:-]+$"), re.compile(r"^[A-Za-z0-9_.#:/-]+$")
    name_re = re.compile(r"^(\d+)-(\d)-(\d+)-(\d+)$")   # fsID-classID-occurrenceID-sliceID
    for r in rows:
        assert key_re.match(r["clip_id"]) and media_re.match(r["rel_path"])
        assert r["rel_path"] == f"audio/fold{r['split']}/{r['clip_id']}.wav"
        fsid, class_id, _occ, _slice = name_re.match(r["clip_id"]).groups()
        assert fsid == r["fsid"] and CLASSES[int(class_id)] == r["labels"]   # the file name encodes source and class
        assert r["salience"] in ("1", "2") and r["smoke"] in ("", "1")
        assert 0.0 < float(r["end"]) - float(r["start"]) <= 4.0 + 1e-6


def test_splits_assigned_once(spec: dict, rows: list[dict[str, str]]):
    s = spec["splits"]
    assert F.assert_splits_assigned_once(spec, rows) == FOLD_SIZES
    assert s["folds"] == FOLDS and s["train"] == [] and s["eval"] == [] and s["floor"] == []
    assert spec["budget"]["clips"] == FOLD_SIZES


def test_classes_contiguous_sorted(classes: list[dict[str, str]], rows: list[dict[str, str]]):
    assert list(classes[0]) == ["index", "name"]
    assert [int(c["index"]) for c in classes] == list(range(10))
    assert [c["name"] for c in classes] == CLASSES == sorted({r["labels"] for r in rows})
    counts = Counter(r["labels"] for r in rows)
    assert counts == {**{c: 1000 for c in CLASSES}, "car_horn": 429, "gun_shot": 374, "siren": 929}
    assert {f for f in FOLDS if len({r["labels"] for r in rows if r["split"] == f}) == 10} == set(FOLDS)


def test_curation_sums(spec: dict, rows: list[dict[str, str]]):
    up = spec["manifest"]["upstream"]
    cur = up["curation"]
    assert sum(v["listed"] for v in cur["per_split"].values()) + sum(cur["excluded"].values()) == cur["total_upstream"] == up["rows"] == 8732
    counts = Counter(r["split"] for r in rows)
    assert sorted(cur["per_split"], key=int) == FOLDS
    for s, v in cur["per_split"].items():
        assert v["listed"] == counts[s] and v["staged"] == v["listed"] - v["missing"]
    assert cur["excluded"] == {}
    # short_clips (frames < 4.0 s at the clip's rate) equals the slices shorter than 4 s by the metadata's start/end
    assert cur["short_clips"] == 1399 == sum(float(r["end"]) - float(r["start"]) < 4.0 - 1e-3 for r in rows)
    assert cur["leakage_audit"]["excluded"] == 0 and "5 groups / 152 clips" in cur["leakage_audit"]["against"]
    assert spec["protocol"]["train_draw"] is None
    assert up["upstream_files"] == {"UrbanSound8K/metadata/UrbanSound8K.csv": up["sha256"]}
    assert up["sha256"] == spec["source"]["sha256"]["metadata/UrbanSound8K.csv"]


def test_cross_fold_sources_are_the_known_five(rows: list[dict[str, str]]):
    folds_by_src: dict[str, set[str]] = {}
    for r in rows:
        folds_by_src.setdefault(r["fsid"], set()).add(r["split"])
    assert len(folds_by_src) == 1297
    assert {s for s, f in folds_by_src.items() if len(f) > 1} == CROSS_FOLD_SOURCES
    assert sum(r["fsid"] in CROSS_FOLD_SOURCES for r in rows) == 152
    for s in CROSS_FOLD_SOURCES:  # two folds, one class each, never the same class
        pairs = {(r["split"], r["labels"]) for r in rows if r["fsid"] == s}
        assert len(pairs) == 2 and len({lab for _, lab in pairs}) == 2


def test_smoke_rows(rows: list[dict[str, str]]):
    """Every fold marks a few rows covering every class (each fold's probe trains on nine folds' smoke rows), both
    salience values and both a full 4 s slice and a shorter one."""
    for f in FOLDS:
        marked = [r for r in rows if r["split"] == f and r["smoke"] == "1"]
        assert 10 <= len(marked) <= 12
        assert {r["labels"] for r in marked} == set(CLASSES)
        assert {r["salience"] for r in marked} == {"1", "2"}
        assert {float(r["end"]) - float(r["start"]) < 4.0 - 1e-3 for r in marked} == {True, False}


def test_metric_names_resolve(spec: dict):
    F.assert_metric_names_resolve(HERE, spec)
    m = spec["metrics"]
    assert spec["scorer"] == "clf" and m["headline"] == "acc_mean"
    assert m["list"] == ["acc_mean", "acc_pstd", "acc_per_fold", "n_folds", "n_eval"]
    assert m["floors"] == ["acc_floor"] and m["controls"] == []
    assert m["chance"] == {"acc_mean": 0.1} and m["ci"] == {"acc_mean": "pooled_binomial"}
    assert m["aggregation"] == {"over": "folds", "report": ["mean", "pstd", "per_fold"]}


def test_schema_and_protocol(spec: dict):
    assert spec["schema_version"] == 3
    assert spec["protocol_version"] == 1 == spec["changelog"][-1]["version"]
    assert [c["version"] for c in spec["changelog"]] == [1] and "supersedes" not in spec["changelog"][0]
    assert spec["protocol"] == {"clip_seconds": 4.0, "train_draw": None, "views": "none", "holdout_groups": ["fsid"]}
    assert F.file_fields(spec) == {
        "audio": {"kind": "audio", "media_column": "rel_path", "root": "media_root", "layout": "dir", "layout_params": {}, "required": True}
    }
    assert spec["readout_params"] == {} and spec["targets"] is None
    assert spec["data"]["derived"] == {} and spec["data"]["tar_index"] is None


def test_input_contract(spec: dict):
    ic = spec["input_contract"]
    assert set(ic) == {"handed_over", "info", "facts", "materialize"}
    assert set(ic["handed_over"]) == set(ic["info"]) == set(F.file_fields(spec)) == {"audio"}
    assert "as stored" in ic["handed_over"]["audio"]
    assert ic["info"]["audio"] == INFO_KEYS
    assert ic["facts"] == [] and ic["materialize"] is None


def test_output_contract_and_external(spec: dict):
    assert spec["output_contract"] == {
        "shape": "fixed",
        "coordinates": "media",
        "target_frame": None,
        "requires": {"pos": [], "streams": [], "grid": None, "t_bins": None},
    }
    assert spec["external"] == []
    assert not (HERE / "eval.py").exists() and not (HERE / "reader.py").exists()


def test_yaml_parses_via_benchmark_from_dir(isolated: Path):
    from yavih import Benchmark

    b = Benchmark.from_dir(HERE)
    assert b.name == "urbansound8k" == HERE.name
    assert b.spec.readout == "clf" and b.spec.manifest.label.kind == "single"
    assert [b.n_rows(f) for f in FOLDS] == [FOLD_SIZES[f] for f in FOLDS]
    assert b.unknown_labels == 0
    assert b.roles() == {"train": [], "eval": [], "floor": [], "folds": FOLDS}
    # single-label cells parse to the sorted-name index, which is the upstream classID: dog_bark = 3
    m = b.manifest("5")
    assert m.clip_id[0] == "100032-3-0-0" and m.label_ids[0] == 3
    assert m.media[0] == {"audio": "audio/fold5/100032-3-0-0.wav"}
    assert m.extra[0] == {"rel_path": "audio/fold5/100032-3-0-0.wav", "fsid": "100032", "start": "0.0", "end": "0.317551", "salience": "1"}
    view = b.view()
    assert view.streams == {"audio": "audio"} and view.facts == {} and view.protocol_version == 1


def test_prepare_scripts_present():
    names = sorted(p.name for p in (HERE / "prepare").iterdir() if p.is_file())
    assert names == ["01_download.sh", "02_verify.sh", "03_make_manifest.sh"]
    mm = F.load_module(HERE / "make_manifest.py")
    dl = (HERE / "prepare" / "01_download.sh").read_text()
    assert "zenodo.org/records/1203745/files/UrbanSound8K.tar.gz" in dl and mm.ARCHIVE_MD5 in dl
    assert F.load_yaml(HERE)["source"]["sha256"]["UrbanSound8K.tar.gz"] in dl and mm.METADATA_SHA256 in dl
    verify = (HERE / "prepare" / "02_verify.sh").read_text()
    assert F.load_yaml(HERE)["source"]["sha256"]["audio.sha256sum"] in verify
    assert '"1": 873' in verify and '"10": 837' in verify
    freeze = (HERE / "prepare" / "03_make_manifest.sh").read_text()
    y = F.load_yaml(HERE)
    assert y["manifest"]["sha256"] in freeze and y["manifest"]["classes_sha256"] in freeze


# ----------------------------------------------------------------------------- bridge template


class _FakeRawStream:
    """Stand-in for ``yavih.sample.RawStream`` over a local wav."""

    def __init__(self, path: Path):
        import soundfile as sf

        i = sf.info(str(path))
        self.name, self.kind, self.path, self.member, self.frames = "audio", "audio", str(path), None, None
        self.info = {"duration_s": i.frames / i.samplerate, "sample_rate": i.samplerate, "n_samples": i.frames,
                     "channels": i.channels, "container": "wav", "bytes": path.stat().st_size}

    def bytes(self) -> bytes:
        return Path(self.path).read_bytes()

    def open(self):
        return open(self.path, "rb")


def test_bridge_template_describe_keys():
    pytest.importorskip("soundfile")
    from yavih import Benchmark
    from yavih.bridge import DESCRIBE_REQUIRED

    mod = _load_template()
    src = (HERE / "bridge_template.py").read_text()
    assert "Preprocessing source of the model" in src and "TODO" in src
    d = mod.Urbansound8kBridge(Benchmark.from_dir(HERE).view(), {}).describe()
    assert set(DESCRIBE_REQUIRED) <= set(d), set(DESCRIBE_REQUIRED) - set(d)
    assert d["reading"] == "a" and d["model"] == "TODO-model" and d["pos_mode"] == "none"
    assert d["views"] == 1 and d["streams"] == ["audio"] and set(d["input"]) == {"audio"}
    a = d["input"]["audio"]
    assert set(a) == {"temporal", "front_end", "norm", "decoder"}
    assert a["temporal"] == {"rule": "full", "max_s": 4.0, "pad_to_s": 4.0}
    assert a["decoder"]["lib"] == "soundfile" and a["front_end"]["channels"] == "mean"
    assert d["args"] == {"layer": -1}


def test_bridge_template_handles_every_format(tmp_path: Path):
    """The template reads clips of different rates, channel counts, sample formats and lengths (as UrbanSound8K
    stores them) and reports ``used`` = the declared rule evaluated on each clip's own facts (what validate's
    E_RULE_MISMATCH recomputes): cut at 4.0 s, zero-padded to 4.0 s at the clip's own rate."""
    pytest.importorskip("soundfile")
    from yavih.media.rules import audio_ranges

    clips = [  # (sample rate, channels, subtype, frames)
        (44100, 2, "PCM_16", 176400), (48000, 1, "PCM_24", 15242), (96000, 2, "FLOAT", 384000),
        (22050, 1, "PCM_U8", 4410), (11024, 1, "MS_ADPCM", 44500), (8000, 2, "PCM_16", 32000),
    ]
    streams = []
    for k, (sr, ch, sub, n) in enumerate(clips):
        p = tmp_path / f"c{k}.wav"
        _write_wav(p, n, k, sr=sr, channels=ch, subtype=sub)
        streams.append(_FakeRawStream(p))
    mod = _load_template()
    bridge = mod.Urbansound8kBridge(SimpleNamespace(name="urbansound8k"), {})
    samples = [SimpleNamespace(row=k, clip_id=f"c{k}", split="1", streams={"audio": s}, meta={"facts": {}}) for k, s in enumerate(streams)]
    feats, pos, used = F.encode_prepared(bridge, samples)
    assert pos is None and len(used) == len(clips) and np.asarray(feats).shape[0] == len(clips)
    for s, u in zip(streams, used, strict=True):
        sr, n = s.info["sample_rate"], s.info["n_samples"]
        ranges, (pl, pr) = audio_ranges(bridge.TEMPORAL, s.info)
        assert u == {"audio": {"samples": [[int(lo), int(hi)] for lo, hi in np.asarray(ranges).tolist()], "pad": [int(pl), int(pr)]}}
        hi = min(n, 4 * sr)
        assert u["audio"] == {"samples": [[0, hi]], "pad": [0, 4 * sr - hi]}
        wav, got_sr, _ = bridge._read(s)
        assert got_sr == sr and wav.shape == (4 * sr,) and wav.dtype == np.float32   # mono, 4 s at the clip's own rate
        assert np.all(wav[hi:] == 0) and float(np.abs(wav).max()) <= 1.0


# ----------------------------------------------------------------------------- make_manifest.py re-derivation


def _metadata_bytes(rows: list[dict[str, str]]) -> bytes:
    """``metadata/UrbanSound8K.csv`` rebuilt from the committed manifest (classID = the sorted-name index, the file
    name's second field); byte-identical to the pinned upstream file."""
    lines = [METADATA_HEADER]
    lines += [f"{r['clip_id']}.wav,{r['fsid']},{r['start']},{r['end']},{r['salience']},{r['split']},"
              f"{CLASSES.index(r['labels'])},{r['labels']}" for r in rows]
    return ("\n".join(lines) + "\n").encode()


def test_make_manifest_check(tmp_path: Path, rows: list[dict[str, str]], capsys: pytest.CaptureFixture):
    """``make_manifest.py --check`` re-derives manifest.csv.gz (smoke column included) and classes.csv
    byte-identically from the public ``metadata/UrbanSound8K.csv`` alone, and prints the committed
    ``manifest.upstream`` block."""
    mm = F.load_module(HERE / "make_manifest.py")
    meta = tmp_path / "UrbanSound8K.csv"
    meta.write_bytes(_metadata_bytes(rows))
    assert hashlib.sha256(meta.read_bytes()).hexdigest() == mm.METADATA_SHA256
    assert mm.main(["--no-media", "--metadata", str(meta), "--check"]) == 0
    report = json.loads(capsys.readouterr().out)
    y = F.load_yaml(HERE)
    assert report["manifest"]["sha256"] == y["manifest"]["sha256"] and report["manifest"]["classes_sha256"] == y["manifest"]["classes_sha256"]
    up = {k: v for k, v in y["manifest"]["upstream"].items() if k != "note"}
    assert report["upstream"] == up
    # a changed metadata file is refused (pinned sha256)
    bad = tmp_path / "bad.csv"
    bad.write_bytes(meta.read_bytes().replace(b",3,dog_bark\n", b",3,dog_barks\n", 1))
    with pytest.raises(SystemExit):
        mm.main(["--no-media", "--metadata", str(bad), "--check"])


META_ROOT = F.site_root(HERE, "media_root", needs=("metadata/UrbanSound8K.csv",))


@pytest.mark.skipif(META_ROOT is None, reason="UrbanSound8K not staged on this machine")
def test_staged_metadata_is_the_pinned_file(rows: list[dict[str, str]]):
    assert (META_ROOT / "metadata" / "UrbanSound8K.csv").read_bytes() == _metadata_bytes(rows)


# ----------------------------------------------------------------------------- reader smoke on synthetic raw files


def test_reader_smoke_synthetic_raw(isolated: Path):
    """Runs anywhere: the reader hands over each stored wav byte for byte with its own header facts (rate,
    channels, length differ per clip) and ``meta == {"facts": {}}``; nothing is resampled, down-mixed, cut or
    padded; canaries equal their originals."""
    from yavih import Benchmark

    probe = Benchmark.from_dir(HERE)
    m = probe.manifest("5")
    media = isolated / "media"
    formats = [(48000, 2, "PCM_24", 192000), (44100, 1, "PCM_16", 14003), (96000, 2, "FLOAT", 384000),
               (22050, 1, "PCM_U8", 88200), (11025, 2, "PCM_16", 2205), (44100, 2, "PCM_16", 176400)]
    for i, (sr, ch, sub, n) in enumerate(formats):
        _write_wav(media / m.media[i]["audio"], n, i, sr=sr, channels=ch, subtype=sub)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    samples = list(b.reader("5", rows=range(0, len(formats)), batch_size=1, canaries=1))
    assert [s.row for s in samples[:len(formats)]] == list(range(len(formats))) and len(samples) == len(formats) + 1
    for s, (sr, ch, _sub, n) in zip(samples, formats, strict=False):
        assert set(s.streams) == {"audio"} and s.meta == {"facts": {}} and s.split == "5"
        st = s.streams["audio"]
        f = media / m.media[s.row]["audio"]
        assert st.kind == "audio" and st.name == "audio" and Path(st.path).resolve() == f.resolve()
        assert st.bytes() == f.read_bytes()
        assert {k: st.info[k] for k in INFO_KEYS} == {
            "duration_s": pytest.approx(n / sr), "sample_rate": sr, "n_samples": n, "channels": ch,
            "container": "wav", "bytes": f.stat().st_size,
        }
    c = samples[-1]
    assert c._canary_of == c.row and c.meta == samples[c.row].meta
    assert c.streams["audio"].bytes() == samples[c.row].streams["audio"].bytes()


def test_reader_to_template_end_to_end(isolated: Path):
    """The template consumes what the reader hands over and reports ``used`` inside the media."""
    from yavih import Benchmark
    from yavih.bridge import validate_describe

    probe = Benchmark.from_dir(HERE)
    m = probe.manifest("2")
    media = isolated / "media"
    _write_wav(media / m.media[0]["audio"], 192000, 10, sr=48000, channels=2)
    _write_wav(media / m.media[1]["audio"], 4410, 11, sr=44100, channels=1)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    bridge = _load_template().Urbansound8kBridge(b.view(), {})
    validate_describe(bridge.describe(), bridge, b)
    feats, pos, used = F.encode_prepared(bridge, list(b.reader("2", rows=range(0, 2))))
    assert np.asarray(feats).shape[0] == 2 and pos is None
    assert [u["audio"] for u in used] == [{"samples": [[0, 192000]], "pad": [0, 0]}, {"samples": [[0, 4410]], "pad": [0, 171990]}]


# ----------------------------------------------------------------------------- reader smoke on local media


MEDIA_ROOT = F.site_root(HERE, "media_root", needs=("audio/fold1",))  # resolved at collection, before `isolated` hides the site config


@pytest.mark.skipif(MEDIA_ROOT is None, reason="UrbanSound8K media not staged on this machine")
def test_reader_smoke_real_media(isolated: Path):
    """The first rows of fold 5: a 0.32 s dog bark and full 4 s slices, handed over as stored."""
    from yavih import Benchmark

    b = Benchmark.from_dir(HERE, data={"media_root": str(MEDIA_ROOT)})
    samples = list(b.reader("5", rows=range(0, 4)))
    assert [s.row for s in samples] == [0, 1, 2, 3]
    for s in samples:
        st = s.streams["audio"]
        raw = st.bytes()
        assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE" and len(raw) == st.info["bytes"]
        assert st.info["duration_s"] <= 4.05 and s.meta == {"facts": {}}
    assert samples[0].clip_id == "100032-3-0-0" and samples[0].streams["audio"].info["duration_s"] == pytest.approx(0.3175, abs=1e-3)
