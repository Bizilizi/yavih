"""Folder tests of fsd18_kaggle (run: ``python -m pytest "$(yavih bench path fsd18_kaggle)/tests" -q -p no:cacheprovider``).

What nothing else checks: the frozen rows and their upstream columns, the curation sums, the class map, the copied
MAP@3 on hand-checked inputs and its floor on the frozen manifest, the ``make_manifest.py --check`` re-derivation from
the public metadata (rebuilt byte for byte from the committed manifest), the reader on synthetic media and the bridge
template. ``yavih bench lint`` (run once per folder by the repository) checks the layout, the yaml, the hashes, the
conformance fixture and the README.md / setup.md structure. Tests that need the staged data skip without it.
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

READOUT = "clf"
HEADLINE = "map_at_3"
STREAMS = {"audio": "audio"}
CLIPS = {"train": 9473, "test": 1600}
READINGS = ["a"]
EXTERNAL: list[str] = []
HAS_EVAL = True
COLUMNS = ["clip_id", "labels", "split", "rel_path", "manually_verified", "usage", "freesound_id", "license", "duration_s", "smoke"]
INFO_KEYS = ["duration_s", "sample_rate", "n_samples", "channels", "container", "bytes"]
NATIVE_SR = 44100


@pytest.fixture()
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No site config, no site census, no media-root override."""
    monkeypatch.setenv("YAVIH_CONFIG", str(tmp_path / "_no_such_config.toml"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("YAVIH_HOME", str(tmp_path / "yavih_home"))
    monkeypatch.delenv("YAVIH_DATA__FSD18_KAGGLE__MEDIA_ROOT", raising=False)
    return tmp_path


def _eval_module():
    return F.load_module(HERE / "eval.py")


# ----------------------------------------------------------------------------- yaml + files


def test_sha256_matches(spec: dict):
    F.assert_manifest_hashes(HERE, spec)


def test_splits_assigned_once(spec: dict, rows: list[dict[str, str]]):
    counts = F.assert_splits_assigned_once(spec, rows)
    assert {s: counts[s] for s in CLIPS} == CLIPS == spec["budget"]["clips"]
    assert spec["splits"]["train"] == ["train"] and spec["splits"]["eval"] == ["test"] and spec["splits"]["folds"] is None


def test_metric_names_resolve(spec: dict):
    F.assert_metric_names_resolve(HERE, spec)
    m = spec["metrics"]
    assert spec["scorer"] == READOUT and m["headline"] == HEADLINE
    assert m["list"] == ["map_at_3", "acc", "n_eval"] and m["floors"] == ["map_at_3_floor", "acc_floor"]
    assert m["ci"] == {"acc": "binomial", "map_at_3": "bootstrap_clip"}
    assert m["chance"] == {"acc": pytest.approx(1 / 41, abs=1e-4), "map_at_3": pytest.approx((1 + 1 / 2 + 1 / 3) / 41, abs=1e-4)}


def test_yaml_identity(spec: dict):
    ic = spec["input_contract"]
    assert {k: v["kind"] for k, v in spec["fields"].items() if v.get("storage", "file") == "file"} == STREAMS
    assert set(ic["handed_over"]) == set(ic["info"]) == set(STREAMS)
    assert ic["info"]["audio"] == INFO_KEYS and ic["facts"] == [] and ic["materialize"] is None
    assert [e["name"] for e in spec["external"] or []] == EXTERNAL
    assert (HERE / "eval.py").is_file() is HAS_EVAL
    assert spec["protocol"] == {"clip_seconds": None, "train_draw": None, "views": "none"}
    assert spec["manifest"]["label"]["kind"] == "single" and spec["readout_params"] == {}


# ----------------------------------------------------------------------------- the frozen rows


def test_manifest_schema_and_columns(rows: list[dict[str, str]]):
    assert list(rows[0]) == COLUMNS
    ids = [r["clip_id"] for r in rows]
    assert len(set(ids)) == len(ids) == 11073
    key_re, media_re = re.compile(r"^[0-9a-f]{8}$"), re.compile(r"^FSDKaggle2018\.audio_(train|test)/[0-9a-f]{8}\.wav$")
    for r in rows:
        assert key_re.match(r["clip_id"]) and media_re.match(r["rel_path"])
        assert r["rel_path"] == f"FSDKaggle2018.audio_{r['split']}/{r['clip_id']}.wav"
        assert 0.3 <= float(r["duration_s"]) <= 30.0
        assert r["license"] in {"Attribution", "Creative Commons 0", "Attribution Noncommercial"}
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    assert [r["split"] for r in rows] == ["train"] * 9473 + ["test"] * 1600   # train file, then test file
    assert Counter(r["manually_verified"] for r in train) == {"1": 3710, "0": 5763}
    assert {r["manually_verified"] for r in test} == {""} and {r["usage"] for r in train} == {""}
    assert Counter(r["usage"] for r in test) == {"Private": 1299, "Public": 301}
    fs_train = [r["freesound_id"] for r in train]
    assert len(set(fs_train)) == len(fs_train) and not set(fs_train) & {r["freesound_id"] for r in test}
    assert sum(r["license"] == "Attribution Noncommercial" for r in rows) == 3
    assert sum(float(r["duration_s"]) < 1.0 for r in rows) == 1582


def test_classes_sorted_and_counts(classes: list[dict[str, str]], rows: list[dict[str, str]]):
    assert list(classes[0]) == ["index", "name"]
    names = [c["name"] for c in classes]
    assert [int(c["index"]) for c in classes] == list(range(41))
    assert names == sorted({r["labels"] for r in rows})          # the DCASE baseline's class map: ascending names
    assert names[0] == "Acoustic_guitar" and names[-1] == "Writing"
    tr = Counter(r["labels"] for r in rows if r["split"] == "train")
    te = Counter(r["labels"] for r in rows if r["split"] == "test")
    assert (min(tr.values()), max(tr.values()), min(te.values()), max(te.values())) == (94, 300, 25, 110)
    assert sum(v == 300 for v in tr.values()) == 18 and set(te) == set(names)


def test_curation_sums(spec: dict, rows: list[dict[str, str]]):
    up = spec["manifest"]["upstream"]
    cur = up["curation"]
    assert sum(v["listed"] for v in cur["per_split"].values()) + sum(cur["excluded"].values()) == cur["total_upstream"] == up["rows"] == 11073
    counts = Counter(r["split"] for r in rows)
    for s, v in cur["per_split"].items():
        assert v["listed"] == counts[s] and v["staged"] == v["listed"] - v["missing"]
    assert cur["excluded"] == {} and cur["short_clips"] == 0 and cur["leakage_audit"]["excluded"] == 0
    mm = F.load_module(HERE / "make_manifest.py")
    assert up["upstream_files"] == {f"FSDKaggle2018.meta/{k}": v for k, v in mm.METADATA_SHA256.items()}
    assert up["sha256"] == mm.METADATA_SHA256["train_post_competition.csv"]


def test_smoke_rows(rows: list[dict[str, str]]):
    marked = [r for r in rows if r["smoke"] == "1"]
    assert {r["smoke"] for r in rows} == {"1", ""}
    assert Counter(r["split"] for r in marked) == {"train": 8, "test": 8}
    train = [r for r in marked if r["split"] == "train"]
    test = [r for r in marked if r["split"] == "test"]
    assert len({r["labels"] for r in train}) == 8 and {r["manually_verified"] for r in train} == {"0", "1"}
    assert {r["usage"] for r in test} == {"Public", "Private"}


# ----------------------------------------------------------------------------- MAP@3 (eval.py)


def test_map_at_3_hand_checked():
    ev = _eval_module()
    scores = np.array([
        [0.1, 0.9, 0.5, 0.2],   # true 1: rank 1 -> 1
        [0.1, 0.9, 0.5, 0.2],   # true 2: rank 2 -> 1/2
        [0.1, 0.9, 0.5, 0.2],   # true 3: rank 3 -> 1/3
        [0.1, 0.9, 0.5, 0.2],   # true 0: rank 4 -> 0
    ])
    t = np.array([1, 2, 3, 0])
    assert ev.per_clip_ap(scores, t).tolist() == pytest.approx([1.0, 0.5, 1 / 3, 0.0])
    assert ev.map_at_3(scores, t, {}, {}) == pytest.approx((1 + 0.5 + 1 / 3) / 4)
    assert ev.map_at_3(scores, t, {}, {}) == pytest.approx(float(ev.per_clip_ap(scores, t).mean()))


def test_map_at_3_ties_are_stable_higher_index_first():
    """Tied scores: the stable ascending order reversed, so the higher class index ranks first, on every CPU."""
    ev = _eval_module()
    onehot = np.zeros((1, 41))
    onehot[0, 5] = 1.0
    assert ev.get_top_predicted_classes(onehot).tolist() == [5, 40, 39]
    flat = np.zeros((1, 41))
    assert ev.get_top_predicted_classes(flat).tolist() == [40, 39, 38]
    assert ev.avg_precision(actual=3, predicted=[1, 2, 3]) == pytest.approx(1 / 3)
    assert ev.avg_precision(actual=0, predicted=[1, 2, 3]) == 0.0


def test_map_at_3_agrees_with_an_independent_count():
    ev = _eval_module()
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(500, 41))
    t = rng.integers(0, 41, size=500)
    rank = (scores > scores[np.arange(500), t][:, None]).sum(axis=1)   # no ties among continuous scores
    want = np.where(rank < 3, 1.0 / (rank + 1), 0.0).mean()
    assert ev.map_at_3(scores, t, {}, {}) == pytest.approx(want)
    with pytest.raises(ValueError):
        ev.map_at_3(scores[:, None, :], t, {}, {})


def test_floors_on_the_frozen_manifest(classes: list[dict[str, str]], rows: list[dict[str, str]]):
    """The clf floor (one-hot of the train majority, ties to the smallest index) on the 1 600 test rows."""
    from yavih.metrics.classification import acc
    from yavih.probes.floors import majority_class

    ev = _eval_module()
    idx = {c["name"]: int(c["index"]) for c in classes}
    train = np.array([idx[r["labels"]] for r in rows if r["split"] == "train"])
    test = np.array([idx[r["labels"]] for r in rows if r["split"] == "test"])
    maj = majority_class(train, 41)
    assert maj == idx["Acoustic_guitar"] == 0
    out = np.zeros((test.size, 41), dtype=np.float32)
    out[:, maj] = 1.0
    assert acc(out, test, {}, {}) == pytest.approx(45 / 1600)
    # ranks 2 and 3 of the floor are the two highest indices (Writing 29 clips, Violin_or_fiddle 108)
    assert ev.map_at_3_floor(out, test, {}, {}) == pytest.approx((45 + 29 / 2 + 108 / 3) / 1600)


# ----------------------------------------------------------------------------- prepare/


def test_prepare_scripts_present():
    names = sorted(p.name for p in (HERE / "prepare").iterdir() if p.is_file())
    assert names == ["01_download.sh", "02_extract.sh", "03_make_manifest.sh"]
    dl = (HERE / "prepare" / "01_download.sh").read_text()
    y = F.load_yaml(HERE)
    for f, sha in y["source"]["sha256"].items():
        assert f in dl and sha in dl
    ex = (HERE / "prepare" / "02_extract.sh").read_text()
    for sha in F.load_module(HERE / "make_manifest.py").METADATA_SHA256.values():
        assert sha in ex
    mk = (HERE / "prepare" / "03_make_manifest.sh").read_text()
    assert y["manifest"]["sha256"] in mk and y["manifest"]["classes_sha256"] in mk


# ----------------------------------------------------------------------------- make_manifest.py re-derivation


def _metadata(rows: list[dict[str, str]]) -> dict[str, bytes]:
    """The two FSDKaggle2018.meta CSVs rebuilt from the committed manifest (upstream line ends: CRLF in the train
    file, LF in the test file)."""
    train = ["fname,label,manually_verified,freesound_id,license"]
    train += [f"{r['clip_id']}.wav,{r['labels']},{r['manually_verified']},{r['freesound_id']},{r['license']}" for r in rows if r["split"] == "train"]
    test = ["fname,label,usage,freesound_id,license"]
    test += [f"{r['clip_id']}.wav,{r['labels']},{r['usage']},{r['freesound_id']},{r['license']}" for r in rows if r["split"] == "test"]
    return {"train_post_competition.csv": ("\r\n".join(train) + "\r\n").encode(),
            "test_post_competition_scoring_clips.csv": ("\n".join(test) + "\n").encode()}


def test_make_manifest_check(tmp_path: Path, rows: list[dict[str, str]], capsys: pytest.CaptureFixture):
    """``make_manifest.py --no-media --check`` re-derives manifest.csv.gz and classes.csv byte-identically from the
    public metadata alone, and prints the committed ``manifest.upstream`` block."""
    mm = F.load_module(HERE / "make_manifest.py")
    meta = tmp_path / "FSDKaggle2018.meta"
    meta.mkdir()
    for name, data in _metadata(rows).items():
        (meta / name).write_bytes(data)
        assert hashlib.sha256(data).hexdigest() == mm.METADATA_SHA256[name]   # byte for byte the official file
    assert mm.main(["--no-media", "--metadata", str(meta), "--check"]) == 0
    report = json.loads(capsys.readouterr().out)
    y = F.load_yaml(HERE)
    assert report["manifest"]["sha256"] == y["manifest"]["sha256"] and report["manifest"]["classes_sha256"] == y["manifest"]["classes_sha256"]
    assert report["upstream"] == {k: v for k, v in y["manifest"]["upstream"].items() if k != "note"}
    assert report["derived"]["train_majority_class"] == "Acoustic_guitar"
    # a changed metadata file is refused (pinned sha256)
    (meta / "train_post_competition.csv").write_bytes(_metadata(rows)["train_post_competition.csv"].replace(b",Hi-hat,", b",Cough,", 1))
    with pytest.raises(SystemExit):
        mm.main(["--no-media", "--metadata", str(meta), "--check"])


META_ROOT = F.site_root(HERE, "media_root", needs=("FSDKaggle2018.meta/train_post_competition.csv",))


@pytest.mark.skipif(META_ROOT is None, reason="FSDKaggle2018 not staged on this machine")
def test_staged_metadata_is_the_pinned_file(rows: list[dict[str, str]]):
    for name, data in _metadata(rows).items():
        assert (META_ROOT / "FSDKaggle2018.meta" / name).read_bytes() == data


# ----------------------------------------------------------------------------- reader smoke on synthetic raw files


def _write_wav(path: Path, n_frames: int, seed: int) -> None:
    sf = pytest.importorskip("soundfile")
    pcm = (np.random.default_rng(seed).uniform(-0.5, 0.5, n_frames) * 32767).astype(np.int16)
    sf.write(path, pcm, NATIVE_SR, subtype="PCM_16")


def test_reader_smoke_synthetic_raw(isolated: Path):
    """The reader hands over each stored wav byte for byte with its header facts and ``meta == {"facts": {}}``,
    short and long clips alike (nothing cut or padded); canaries equal their originals."""
    from yavih import Benchmark

    probe = Benchmark.from_dir(HERE)
    media = isolated / "media"
    lengths = {"train": [13230, 44100, 3 * 44100, 30 * 44100, 4 * 44100, 2 * 44100, 5 * 44100, 7 * 44100],
               "test": [20000, 10 * 44100, 44100, 44100, 44100, 44100, 44100, 44100]}
    written: dict[str, list[tuple[str, int]]] = {}
    for split, ns in lengths.items():
        m = probe.manifest(split)
        d = media / f"FSDKaggle2018.audio_{split}"
        d.mkdir(parents=True)
        written[split] = []
        for i, n in enumerate(ns):
            _write_wav(d / f"{m.clip_id[i]}.wav", n, i)
            written[split].append((m.clip_id[i], n))
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    for split, ns in lengths.items():
        samples = list(b.reader(split, rows=range(0, len(ns)), batch_size=1, canaries=1))
        assert [s.row for s in samples[: len(ns)]] == list(range(len(ns))) and len(samples) == len(ns) + 1
        for s, (cid, n) in zip(samples, written[split], strict=False):
            assert s.clip_id == cid and set(s.streams) == {"audio"} and s.meta == {"facts": {}} and s.split == split
            st = s.streams["audio"]
            f = media / f"FSDKaggle2018.audio_{split}" / f"{cid}.wav"
            assert st.kind == "audio" and st.bytes() == f.read_bytes()
            assert {k: st.info[k] for k in INFO_KEYS} == {
                "duration_s": pytest.approx(n / NATIVE_SR), "sample_rate": NATIVE_SR, "n_samples": n, "channels": 1,
                "container": "wav", "bytes": f.stat().st_size,
            }
        c = samples[-1]
        assert c._canary_of == c.row and c.streams["audio"].bytes() == samples[c.row].streams["audio"].bytes()


# ----------------------------------------------------------------------------- bridge template


def test_bridge_template_describe_keys():
    from yavih import Benchmark
    from yavih.bridge import DESCRIBE_REQUIRED, Bridge

    mod = F.load_module(HERE / "bridge_template.py")
    (cls,) = [v for v in vars(mod).values()
              if isinstance(v, type) and issubclass(v, Bridge) and v.__module__ == mod.__name__]
    d = cls(Benchmark.from_dir(HERE).view(), {}).describe()
    assert set(DESCRIBE_REQUIRED) <= set(d), set(DESCRIBE_REQUIRED) - set(d)
    assert d["reading"] in READINGS and set(d["input"]) <= set(STREAMS)
    assert d["model"] == "TODO-model" and d["views"] == 1
    assert d["input"]["audio"]["temporal"] == {"rule": "span", "start_s": 0.0, "length_s": 10.0, "pad": "zeros"}


def test_reader_to_template_end_to_end(isolated: Path):
    """The template consumes what the reader hands over: a short clip is zero-padded and a long one cut to the
    declared 10 s span, and ``used`` reports both in native samples."""
    from yavih import Benchmark
    from yavih.bridge import validate_describe

    probe = Benchmark.from_dir(HERE)
    m = probe.manifest("test")
    d = isolated / "media" / "FSDKaggle2018.audio_test"
    d.mkdir(parents=True)
    lengths = [13230, 12 * NATIVE_SR]
    for i, n in enumerate(lengths):
        _write_wav(d / f"{m.clip_id[i]}.wav", n, 10 + i)
    b = Benchmark.from_dir(HERE, data={"media_root": str(isolated / "media")})
    mod = F.load_module(HERE / "bridge_template.py")
    bridge = mod.Fsd18KaggleBridge(b.view(), {})
    validate_describe(bridge.describe(), bridge, b)
    samples = list(b.reader("test", rows=range(0, 2)))
    feats, pos, used = F.encode_prepared(bridge, samples)
    assert np.asarray(feats).shape[:2] == (2, mod.N_TOKENS) and pos is None
    span = int(round(mod.LENGTH_S * NATIVE_SR))
    assert [u["audio"] for u in used] == [
        {"samples": [[0, 13230]], "pad": [0, span - 13230]},
        {"samples": [[0, span]], "pad": [0, 0]},
    ]
