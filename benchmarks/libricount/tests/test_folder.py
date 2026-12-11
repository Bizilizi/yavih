"""Folder tests of the ``libricount`` benchmark (run: ``python -m pytest "$(yavih bench path libricount)/tests" -q -p no:cacheprovider``).

Three groups:

* yaml / manifest / classes facts, the copied HEAR scorer against the core's fold accuracy, the copied CountNet MAE
  on hand-checked counts, and the copied HEAR fold derivation (``hear_split.py``): run anywhere;
* ``make_manifest.py --check`` from a stand-in archive rebuilt from the committed manifest, ``--hear-archive`` on
  stand-in fold files, the reader and the bridge template on synthetic wavs: run anywhere (soundfile for the wavs);
* checks against the staged copy (the pinned archive, the real re-derivation, HEAR's archive, the reader on real
  wavs): skip when it is absent.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from yavih.testing import folder as F

HERE = F.folder_of(__file__)
_isolated_yavih_home = F.isolated_yavih_home
spec, rows, classes = F.spec, F.rows, F.classes

FOLDS = ["fold00", "fold01", "fold02", "fold03", "fold04"]
CLIPS = {f: 1144 for f in FOLDS}
LABELS = [str(k) for k in range(11)]
NATIVE_SR = 16000
N_SAMPLES = 80000
INFO_KEYS = ["duration_s", "sample_rate", "n_samples", "channels", "container", "bytes"]


@pytest.fixture()
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No site config, no site census, no media-root override."""
    monkeypatch.setenv("YAVIH_CONFIG", str(tmp_path / "_no_such_config.toml"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("YAVIH_HOME", str(tmp_path / "yavih_home"))
    monkeypatch.delenv("YAVIH_DATA__LIBRICOUNT__MEDIA_ROOT", raising=False)
    return tmp_path


def _write_wav(path: Path, n_frames: int, seed: int) -> None:
    sf = pytest.importorskip("soundfile")
    pcm = (np.random.default_rng(seed).uniform(-0.5, 0.5, n_frames) * 32767).astype(np.int16)
    sf.write(path, pcm, NATIVE_SR, subtype="PCM_16")


def _eval():
    return F.load_module(HERE / "eval.py")


# ----------------------------------------------------------------------------- yaml + files


def test_sha256_matches(spec: dict):
    F.assert_manifest_hashes(HERE, spec)


def test_manifest_schema_and_names(rows: list[dict[str, str]]):
    assert list(rows[0]) == ["clip_id", "labels", "split", "rel_path", "speaker_ids", "sexes", "smoke"]
    ids = [r["clip_id"] for r in rows]
    assert len(set(ids)) == len(ids) == 5720
    name_re = re.compile(r"^(10|[0-9])_[0-9a-f]{6}$")
    speakers: set[str] = set()
    for r in rows:
        assert name_re.match(r["clip_id"]) and r["labels"] == r["clip_id"].split("_")[0]
        assert r["rel_path"] == f"test/{r['clip_id']}.wav"
        ids_ = [s for s in r["speaker_ids"].split(";") if s]
        sexes = [s for s in r["sexes"].split(";") if s]
        assert len(ids_) == len(sexes) == int(r["labels"]) == len(set(ids_))  # the annotation agrees with the label
        assert set(sexes) <= {"F", "M"}
        speakers.update(ids_)
    assert len(speakers) == 40


def test_splits_assigned_once(spec: dict, rows: list[dict[str, str]]):
    s = spec["splits"]
    assert F.assert_splits_assigned_once(spec, rows) == CLIPS == spec["budget"]["clips"]
    assert s["folds"] == FOLDS and s["train"] == [] and s["eval"] == [] and s["unused"] == []


def test_classes_are_the_counts(classes: list[dict[str, str]], rows: list[dict[str, str]]):
    """The class index IS the count (eval.py's count_mae reads the argmax index as the count)."""
    assert [c["name"] for c in classes] == LABELS and [int(c["index"]) for c in classes] == list(range(11))
    assert dict(Counter(r["labels"] for r in rows)) == {lab: 520 for lab in LABELS}
    for f in FOLDS:  # HEAR's split_k_folds keeps every label in every fold
        assert {r["labels"] for r in rows if r["split"] == f} == set(LABELS)


def test_folds_are_not_speaker_independent(rows: list[dict[str, str]]):
    folds_of: dict[str, set[str]] = {}
    for r in rows:
        for s in filter(None, r["speaker_ids"].split(";")):
            folds_of.setdefault(s, set()).add(r["split"])
    assert len(folds_of) == 40 and all(v == set(FOLDS) for v in folds_of.values())


def test_smoke_rows(rows: list[dict[str, str]]):
    """The first clip of each count in each fold (yavih.freeze.smoke_marks), 11 per fold."""
    from yavih.freeze import smoke_marks

    assert [r["smoke"] for r in rows] == smoke_marks([r["split"] for r in rows], [[r["labels"]] for r in rows])
    for f in FOLDS:
        marked = [r["labels"] for r in rows if r["split"] == f and r["smoke"] == "1"]
        assert sorted(marked, key=int) == LABELS


def test_curation_sums(spec: dict, rows: list[dict[str, str]]):
    up = spec["manifest"]["upstream"]
    cur = up["curation"]
    assert sum(v["listed"] for v in cur["per_split"].values()) + sum(cur["excluded"].values()) == cur["total_upstream"] == up["rows"] == 5720
    counts = Counter(r["split"] for r in rows)
    assert sorted(cur["per_split"]) == FOLDS
    for s, v in cur["per_split"].items():
        assert v["listed"] == counts[s] and v["staged"] == v["listed"] - v["missing"]
    assert cur["excluded"] == {} and cur["leakage_audit"]["excluded"] == 0 and cur["short_clips"] == 0
    assert spec["protocol"]["train_draw"] is None and spec["protocol"]["clip_seconds"] == 5.0
    mm = F.load_module(HERE / "make_manifest.py")
    assert up["sha256"] == spec["source"]["sha256"]["LibriCount10-0dB.zip"] == mm.ARCHIVE_SHA256
    assert up["upstream_files"] == {"zenodo/1216072/LibriCount10-0dB.zip": mm.ARCHIVE_SHA256, **mm.HEAR_UPSTREAM_FILES}
    assert spec["source"]["bytes"] == mm.ARCHIVE_BYTES


def test_metric_names_resolve(spec: dict):
    F.assert_metric_names_resolve(HERE, spec)
    m = spec["metrics"]
    assert spec["scorer"] == "clf" and m["headline"] == "top1_acc_mean"
    assert m["list"] == ["top1_acc_mean", "top1_acc_std", "top1_acc_per_fold", "count_mae", "count_mae_per_count", "n_folds", "n_eval"]
    assert m["floors"] == ["top1_acc_floor"] and m["controls"] == []
    assert m["ci"] == {"top1_acc_mean": "pooled_binomial", "count_mae": "bootstrap_clip"}
    assert m["chance"] == {"top1_acc_mean": pytest.approx(1 / 11, abs=1e-4)}
    assert m["aggregation"] == {"over": "folds", "report": ["mean", "pstd", "per_fold"]}


def test_yaml_identity(spec: dict):
    ic = spec["input_contract"]
    assert {k: v["kind"] for k, v in spec["fields"].items()} == {"audio": "audio"}
    assert set(ic["handed_over"]) == set(ic["info"]) == {"audio"} and ic["info"]["audio"] == INFO_KEYS
    assert ic["facts"] == [] and ic["materialize"] is None and spec["external"] == []
    assert spec["protocol_version"] == 1 == spec["changelog"][-1]["version"] and len(spec["changelog"]) == 1


def test_prepare_scripts_present():
    names = sorted(p.name for p in (HERE / "prepare").iterdir() if p.is_file())
    assert names == ["01_download.sh", "02_verify.sh", "03_make_manifest.sh"]


# ----------------------------------------------------------------------------- the copied HEAR scorer


def _fold_population(seed: int, sizes=(40, 41, 39, 40, 42), c: int = 11):
    rng = np.random.default_rng(seed)
    folds, outs, tgts = {}, [], []
    for k, n in enumerate(sizes):
        t = rng.integers(0, c, n)
        o = rng.normal(size=(n, c)).astype(np.float32)
        o[np.arange(n), t] += rng.uniform(0, 2)  # some signal
        folds[f"fold{k:02d}"] = {"outputs": o, "targets": t}
        outs.append(o)
        tgts.append(t)
    return np.concatenate(outs), np.concatenate(tgts), {"folds": folds, "num_classes": c}


def test_hear_top1_equals_core_fold_accuracy():
    """HEAR's Top1Accuracy + aggregate mean is the core's acc_mean / acc_per_fold; the std is the sample std."""
    from yavih.metrics import classification as core

    ev = _eval()
    for seed in range(5):
        o, t, meta = _fold_population(seed)
        per_fold = ev.top1_acc_per_fold(o, t, {}, meta)
        assert per_fold == pytest.approx(core.acc_per_fold(o, t, {}, meta), abs=1e-12)
        assert ev.top1_acc_mean(o, t, {}, meta) == pytest.approx(core.acc_mean(o, t, {}, meta), abs=1e-12)
        assert ev.top1_acc_std(o, t, {}, meta) == pytest.approx(float(np.std(per_fold, ddof=1)), abs=1e-12)
        assert ev.top1_correct(o, t, {}, meta).mean() == pytest.approx(core.acc(o, t, {}, meta), abs=1e-12)


def test_hear_floor_takes_class_indices():
    ev = _eval()
    o, t, meta = _fold_population(7)
    floor = np.concatenate([np.full(len(f["targets"]), 2, dtype=np.int64) for f in meta["folds"].values()])
    expected = np.mean([np.mean(np.asarray(f["targets"]) == 2) for f in meta["folds"].values()])
    assert ev.top1_acc_floor(floor, t, {}, meta) == pytest.approx(expected)
    with pytest.raises(ValueError):
        ev.top1_acc_mean(o[:-1], t[:-1], {}, meta)  # pooled rows must equal the folds' rows


def test_hear_top1_hand_checked():
    hs = F.load_module(HERE / "hear_score.py")
    pred = np.array([[0.1, 0.9], [0.8, 0.2], [0.5, 0.5]])
    onehot = np.array([[0, 1], [0, 1], [1, 0]])
    assert hs.Top1Accuracy(label_to_idx={})(pred, onehot) == pytest.approx(2 / 3)  # a tie is argmax's first index
    agg = hs.aggregate_test_results({"fold00": {"top1_acc": 0.5}, "fold01": {"top1_acc": 0.7}})
    assert agg == {"top1_acc_mean": pytest.approx(0.6), "top1_acc_std": pytest.approx(0.1414213562)}


# ----------------------------------------------------------------------------- the copied CountNet MAE


def test_count_mae_hand_checked():
    """Argmax counts 0, 2, 2, 10 against true 0, 1, 3, 7: errors 0, 1, 1, 3 (MAE 1.25); per count with every count
    0..10 present the list has 11 entries; a count with no clip is an EmptyGroup."""
    from yavih.metrics import EmptyGroup

    ev = _eval()
    t = np.array([0, 1, 3, 7])
    o = np.zeros((4, 11), dtype=np.float32)
    o[np.arange(4), [0, 2, 2, 10]] = 1.0
    meta = {"num_classes": 11}
    assert ev.count_mae(o, t, {}, meta) == pytest.approx(1.25)
    assert ev.count_abs_error(o, t, {}, meta).tolist() == [0.0, 1.0, 1.0, 3.0]
    with pytest.raises(EmptyGroup):
        ev.count_mae_per_count(o, t, {}, meta)
    t_all = np.arange(11)
    pred = np.clip(t_all + np.array([0, 1, -1, 0, 2, 0, 0, -3, 0, 0, -10]), 0, 10)
    o_all = np.eye(11, dtype=np.float32)[pred]
    per = ev.count_mae_per_count(o_all, t_all, {}, meta)
    assert per == pytest.approx([0, 1, 1, 0, 2, 0, 0, 3, 0, 0, 10])
    assert ev.count_mae(o_all, t_all, {}, meta) == pytest.approx(17 / 11)
    floor = np.full(11, 5, dtype=np.int64)  # a floor's constant class index
    assert ev.count_mae(floor, t_all, {}, meta) == pytest.approx(30 / 11)


def test_count_mae_matches_countnet():
    cn = F.load_module(HERE / "countnet_mae.py")
    y = np.array([0, 0, 1, 2, 2, 2])
    p = np.array([0, 1, 1, 0, 2, 4])
    assert cn.mae(y, p) == pytest.approx(5 / 6)
    assert cn.mae_by_count(y, p) == pytest.approx([0.5, 0.0, 4 / 3])


# ----------------------------------------------------------------------------- the copied HEAR fold derivation


def test_split_k_folds_hand_checked():
    import random

    hs = F.load_module(HERE / "hear_split.py")
    keys = [(f"k{i:02d}", "AB"[i % 2]) for i in range(11)]
    folds = hs.split_k_folds(keys, k_folds=5)
    shuffled = sorted(k for k, _ in keys)
    random.Random("split_k_folds").shuffle(shuffled)
    expected = {k: f"fold{j:02d}" for j, part in enumerate(np.array_split(shuffled, 5)) for k in part.tolist()}
    if all({lab for k, lab in keys if expected[k] == f} == {"A", "B"} for f in set(expected.values())):
        assert folds == expected  # the first seed already puts both labels in every fold
    assert sorted(Counter(folds.values()).values()) == [2, 2, 2, 2, 3]
    assert hs.label_of("test/10_abc123.wav") == "10" and hs.relpath_to_unique_filestem("test/10_abc123.wav") == "10_abc123"
    assert hs.generic_task_config["nfolds"] == 5 and hs.generic_task_config["split_mode"] == "new_split_kfold"


def test_folds_rederive_from_names(rows: list[dict[str, str]]):
    """The committed folds are HEAR's split_k_folds of the sorted stems with the first seed (order-independent)."""
    hs = F.load_module(HERE / "hear_split.py")
    derived = hs.derive([r["rel_path"] for r in rows][::-1])
    fold_of = {d["stem"]: (d["fold"], d["label"]) for d in derived}
    assert all(fold_of[r["clip_id"]] == (r["split"], r["labels"]) for r in rows)


# ----------------------------------------------------------------------------- make_manifest.py --check


def _stand_in_archive(path: Path, rows: list[dict[str, str]]) -> None:
    """The archive's layout rebuilt from the manifest: test/<stem>.wav (empty) and test/<stem>.json in manifest order,
    README.md and a __MACOSX/ stray, as LibriCount10-0dB.zip holds them."""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("test/", b"")
        for r in rows:
            ann = [{"sex": s, "activity": [[0, N_SAMPLES]], "speaker_id": int(i)}
                   for i, s in zip(filter(None, r["speaker_ids"].split(";")), filter(None, r["sexes"].split(";")), strict=True)]
            z.writestr(f"test/{r['clip_id']}.wav", b"")
            z.writestr(f"test/{r['clip_id']}.json", json.dumps(ann))
        z.writestr("__MACOSX/test/._0_a0e573.json", b"")
        z.writestr("README.md", b"# LibriCount10 0dB Dataset\n")


def test_make_manifest_check(tmp_path: Path, rows: list[dict[str, str]], capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch):
    """``make_manifest.py --no-media --check`` re-derives manifest.csv.gz and classes.csv byte-identically from the
    archive's names and annotations, and prints the committed ``manifest.upstream`` block. The stand-in archive
    holds empty wavs, so its digest is substituted for the pinned one."""
    mm = F.load_module(HERE / "make_manifest.py")
    archive = tmp_path / "LibriCount10-0dB.zip"
    _stand_in_archive(archive, rows)
    with pytest.raises(SystemExit):  # not the pinned upstream file
        mm.main(["--no-media", "--metadata", str(archive), "--check"])
    pinned = mm.ARCHIVE_SHA256
    monkeypatch.setattr(mm, "ARCHIVE_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    capsys.readouterr()
    assert mm.main(["--no-media", "--metadata", str(archive), "--check"]) == 0
    report = json.loads(capsys.readouterr().out)
    y = F.load_yaml(HERE)
    assert report["manifest"]["sha256"] == y["manifest"]["sha256"] and report["manifest"]["classes_sha256"] == y["manifest"]["classes_sha256"]
    up = {k: v for k, v in y["manifest"]["upstream"].items() if k != "note"}
    up["sha256"] = report["upstream"]["sha256"]
    up["upstream_files"] = {**up["upstream_files"], "zenodo/1216072/LibriCount10-0dB.zip": report["upstream"]["sha256"]}
    assert report["upstream"] == up
    assert y["manifest"]["upstream"]["sha256"] == pinned
    # a renamed clip (another stem sorts elsewhere) moves clips between HEAR folds: --check fails
    moved = [dict(r) for r in rows]
    moved[0]["clip_id"] = moved[0]["labels"] + "_ffffff"
    _stand_in_archive(archive, moved)
    monkeypatch.setattr(mm, "ARCHIVE_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    assert mm.main(["--no-media", "--metadata", str(archive), "--check"]) == 1


def _hear_task_files(rows: list[dict[str, str]]) -> dict[str, bytes]:
    """HEAR's fold files as hear-preprocess writes them (``{"<stem>.wav": [label]}``, integer labels), built from ``rows``."""
    folds: dict[str, dict[str, list[int]]] = {f: {} for f in FOLDS}
    for r in rows:
        folds[r["split"]][f"{r['clip_id']}.wav"] = [int(r["labels"])]
    files = {f"{f}.json": json.dumps(v, indent=True).encode() for f, v in folds.items()}
    files["labelvocabulary.csv"] = ("idx,label\n" + "".join(f"{i},{lab}\n" for i, lab in enumerate(LABELS))).encode()
    files["task_metadata.json"] = json.dumps({"task_name": "libricount", "version": "v1.0.0-hear2021", "mode": "full",
                                              "split_mode": "new_split_kfold", "nfolds": 5}).encode()
    return files


def _write_hear_tar(path: Path, files: dict[str, bytes]) -> None:
    import io
    import tarfile

    with tarfile.open(path, "w:gz") as tar:
        for name, data in [*files.items(), ("48000/fold00/x.wav", b"RIFF")]:
            info = tarfile.TarInfo(f"tasks/libricount-v1.0.0-hear2021-full/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_hear_archive_cross_check(tmp_path: Path, rows: list[dict[str, str]], capsys: pytest.CaptureFixture):
    """``--hear-archive`` passes on fold files that agree with the manifest (a tar.gz or an extracted directory) and
    fails on one clip in another fold, one relabelled clip, a clip missing from HEAR, or another vocabulary order."""
    mm = F.load_module(HERE / "make_manifest.py")
    files = _hear_task_files(rows)
    tar = tmp_path / "hear-libricount.tar.gz"
    _write_hear_tar(tar, files)
    assert mm.main(["--hear-archive", str(tar)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["cross_check"]["same_fold_and_label"] == 5720 and out["cross_check"]["hear_per_fold"] == CLIPS
    assert out["cross_check"]["labelvocabulary"] == LABELS and out["archive"]["md5"]
    task = tmp_path / "x" / "tasks" / "libricount-v1.0.0-hear2021-full"
    task.mkdir(parents=True)
    for n, data in files.items():
        (task / n).write_bytes(data)
    assert mm.main(["--hear-archive", str(tmp_path / "x")]) == 0
    capsys.readouterr()

    def mutated(edit, vocab: bytes | None = None) -> tuple[int, dict]:
        f = {k: json.loads(v) for k, v in files.items() if k.endswith(".json") and k.startswith("fold")}
        edit(f)
        bad = tmp_path / "bad.tar.gz"
        bad.unlink(missing_ok=True)
        extra = {"labelvocabulary.csv": vocab} if vocab else {}
        _write_hear_tar(bad, {**files, **{k: json.dumps(v).encode() for k, v in f.items()}, **extra})
        rc = mm.main(["--hear-archive", str(bad)])
        return rc, json.loads(capsys.readouterr().out)["cross_check"]

    key = next(iter(json.loads(files["fold00.json"])))
    rc, cc = mutated(lambda f: f["fold01.json"].__setitem__(key, f["fold00.json"].pop(key)))
    assert rc == 1 and cc["fold_mismatch"] == 1 and cc["label_mismatch"] == 0
    rc, cc = mutated(lambda f: f["fold00.json"].__setitem__(key, [(f["fold00.json"][key][0] + 1) % 11]))
    assert rc == 1 and cc["label_mismatch"] == 1 and cc["fold_mismatch"] == 0
    rc, cc = mutated(lambda f: f["fold00.json"].pop(key))
    assert rc == 1 and cc["missing_from_hear"] == 1
    string_order = sorted(LABELS)  # "0", "1", "10", "2", ...: not classes.csv's order
    rc, cc = mutated(lambda f: None, ("idx,label\n" + "".join(f"{i},{lab}\n" for i, lab in enumerate(string_order))).encode())
    assert rc == 1 and cc["same_fold_and_label"] == 5720


# ----------------------------------------------------------------------------- reader + template on synthetic wavs


def test_reader_smoke_synthetic_raw(isolated: Path):
    """The reader hands over each stored wav byte for byte with its header facts and ``meta == {"facts": {}}``;
    canaries equal their originals."""
    from yavih import Benchmark

    probe = Benchmark.from_dir(HERE)
    m = probe.manifest("fold02")
    media = isolated / "media"
    (media / "test").mkdir(parents=True)
    lengths = [N_SAMPLES] * 5 + [N_SAMPLES - 37]  # one short file is handed over as stored
    for i, n in enumerate(lengths):
        _write_wav(media / "test" / f"{m.clip_id[i]}.wav", n, i)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    samples = list(b.reader("fold02", rows=range(0, 6), batch_size=1, canaries=1))
    assert [s.row for s in samples[:6]] == list(range(6)) and len(samples) == 7
    for s, n in zip(samples[:6], lengths, strict=True):
        assert set(s.streams) == {"audio"} and s.meta == {"facts": {}} and s.split == "fold02"
        st = s.streams["audio"]
        f = media / "test" / f"{s.clip_id}.wav"
        assert st.bytes() == f.read_bytes()
        assert {k: st.info[k] for k in INFO_KEYS} == {
            "duration_s": pytest.approx(n / NATIVE_SR), "sample_rate": NATIVE_SR, "n_samples": n, "channels": 1,
            "container": "wav", "bytes": f.stat().st_size,
        }
    c = samples[6]
    assert c._canary_of == c.row and c.streams["audio"].bytes() == samples[c.row].streams["audio"].bytes()


def test_reader_to_template_end_to_end(isolated: Path):
    """The template reads HEAR's 5.0 s (the whole clip) and reports ``used`` inside the media."""
    from yavih import Benchmark
    from yavih.bridge import validate_describe

    probe = Benchmark.from_dir(HERE)
    m = probe.manifest("fold00")
    media = isolated / "media"
    (media / "test").mkdir(parents=True)
    for i in range(2):
        _write_wav(media / "test" / f"{m.clip_id[i]}.wav", N_SAMPLES, 10 + i)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    mod = F.load_module(HERE / "bridge_template.py")
    bridge = mod.LibriCountBridge(b.view(), {})
    d = bridge.describe()
    validate_describe(d, bridge, b)
    assert d["reading"] == "a" and d["input"]["audio"]["temporal"] == {"rule": "full", "max_s": 5.0, "pad_to_s": 5.0}
    samples = list(b.reader("fold00", rows=range(0, 2)))
    feats, pos, used = F.encode_prepared(bridge, samples)
    assert np.asarray(feats).shape[0] == 2 and pos is None
    assert [u["audio"] for u in used] == [{"samples": [[0, N_SAMPLES]], "pad": [0, 0]}] * 2


# ----------------------------------------------------------------------------- the staged copy

MEDIA_ROOT = F.site_root(HERE, "media_root", needs=("LibriCount10-0dB.zip", "test"))


@pytest.mark.skipif(MEDIA_ROOT is None, reason="LibriCount not staged on this machine")
def test_make_manifest_check_staged(capsys: pytest.CaptureFixture):
    """On the staged copy: the pinned archive, every unpacked wav present with the 5.0 s 16 kHz mono header."""
    mm = F.load_module(HERE / "make_manifest.py")
    assert mm.main(["--media-root", str(MEDIA_ROOT), "--check"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["derived"]["wavs_not_5s"] == 0 and report["derived"]["speakers"] == 40


def _hear_archive() -> Path | None:
    if MEDIA_ROOT is None:
        return None
    p = Path(MEDIA_ROOT) / "hear" / "hear2021-libricount-v1.0.0-hear2021-full-48000.tar.gz"
    return p if p.is_file() else None


HEAR_ARCHIVE = _hear_archive()


@pytest.mark.skipif(HEAR_ARCHIVE is None, reason="HEAR's libricount archive (Zenodo 6332517) not staged on this machine")
def test_hear_archive_staged(capsys: pytest.CaptureFixture):
    """HEAR's published fold files put every clip of the manifest in the same fold with the same label."""
    mm = F.load_module(HERE / "make_manifest.py")
    rc = mm.main(["--hear-archive", str(HEAR_ARCHIVE)])
    out = json.loads(capsys.readouterr().out)
    assert out["problems"] == [] and out["cross_check"]["same_fold_and_label"] == 5720, out["cross_check"]
    assert rc == 0


@pytest.mark.skipif(MEDIA_ROOT is None, reason="LibriCount not staged on this machine")
def test_reader_smoke_real_media(isolated: Path):
    from yavih import Benchmark

    b = Benchmark.from_dir(HERE, data={"media_root": str(MEDIA_ROOT)})
    samples = list(b.reader("fold01", rows=range(0, 4)))
    for s in samples:
        st = s.streams["audio"]
        assert st.info["sample_rate"] == NATIVE_SR and st.info["channels"] == 1 and st.info["n_samples"] == N_SAMPLES
        raw = st.bytes()
        assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE" and s.meta == {"facts": {}}
