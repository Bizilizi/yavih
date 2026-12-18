"""Folder tests of the ``beijing_opera`` benchmark (run: ``python -m pytest "$(yavih bench path beijing_opera)/tests" -q -p no:cacheprovider``).

Three groups:

* yaml / manifest / classes facts, the copied HEAR scorer against the core's fold accuracy, and the copied HEAR
  fold derivation (``hear_split.py``): run anywhere;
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
CLIPS = {"fold00": 48, "fold01": 47, "fold02": 47, "fold03": 47, "fold04": 47}
LABELS = ["bangu", "daluo", "naobo", "xiaoluo"]
PER_CLASS = {"bangu": 59, "daluo": 50, "naobo": 62, "xiaoluo": 65}
TOP = "beijing_opera_percussion_instrument_1.0"
NATIVE_SR = 44100
HEAR_S = 4.77
INFO_KEYS = ["duration_s", "sample_rate", "n_samples", "channels", "container", "bytes"]


@pytest.fixture()
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No site config, no site census, no media-root override."""
    monkeypatch.setenv("YAVIH_CONFIG", str(tmp_path / "_no_such_config.toml"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("YAVIH_HOME", str(tmp_path / "yavih_home"))
    monkeypatch.delenv("YAVIH_DATA__BEIJING_OPERA__MEDIA_ROOT", raising=False)
    return tmp_path


def _write_wav(path: Path, n_frames: int, seed: int) -> None:
    """A 44.1 kHz mono 32-bit float wav, as the archive stores its strokes."""
    sf = pytest.importorskip("soundfile")
    x = np.random.default_rng(seed).uniform(-0.5, 0.5, n_frames).astype(np.float32)
    sf.write(path, x, NATIVE_SR, subtype="FLOAT")


def _eval():
    return F.load_module(HERE / "eval.py")


# ----------------------------------------------------------------------------- yaml + files


def test_sha256_matches(spec: dict):
    F.assert_manifest_hashes(HERE, spec)


def test_manifest_schema_and_names(rows: list[dict[str, str]]):
    assert list(rows[0]) == ["clip_id", "labels", "split", "rel_path", "freesound_id", "smoke"]
    ids = [r["clip_id"] for r in rows]
    assert len(set(ids)) == len(ids) == 236
    name_re = re.compile(r"^(\d+)__ajaysm__(bangu|daluo|naobo|xiaoluo)-\d+$")
    for r in rows:
        m = name_re.match(r["clip_id"])
        assert m and r["labels"] == m.group(2) and r["freesound_id"] == m.group(1)
        assert r["rel_path"] == f"{TOP}/{r['clip_id']}.wav"


def test_splits_assigned_once(spec: dict, rows: list[dict[str, str]]):
    s = spec["splits"]
    assert F.assert_splits_assigned_once(spec, rows) == CLIPS == spec["budget"]["clips"]
    assert s["folds"] == FOLDS and s["train"] == [] and s["eval"] == [] and s["unused"] == []


def test_classes_are_hears_vocabulary(classes: list[dict[str, str]], rows: list[dict[str, str]]):
    """classes.csv is HEAR's labelvocabulary.csv (sorted names); every fold holds every class."""
    assert [c["name"] for c in classes] == LABELS and [int(c["index"]) for c in classes] == list(range(4))
    assert dict(Counter(r["labels"] for r in rows)) == PER_CLASS
    for f in FOLDS:  # HEAR's split_k_folds keeps every label in every fold
        assert {r["labels"] for r in rows if r["split"] == f} == set(LABELS)
    assert Counter(r["labels"] for r in rows if r["split"] == "fold04")["daluo"] == 5  # the smallest group


def test_smoke_rows(rows: list[dict[str, str]]):
    """The first stroke of each class and the first stroke longer than 4.77 s in each fold (yavih.freeze.smoke_marks),
    5 per fold."""
    from yavih.freeze import smoke_marks

    long_ = F.load_module(HERE / "make_manifest.py").LONG_STROKES
    assert len(long_) == 12 and long_ <= {r["clip_id"] for r in rows}
    groups = [[r["labels"], *(["long"] if r["clip_id"] in long_ else [])] for r in rows]
    assert [r["smoke"] for r in rows] == smoke_marks([r["split"] for r in rows], groups)
    for f in FOLDS:
        marked = [r for r in rows if r["split"] == f and r["smoke"] == "1"]
        assert {r["labels"] for r in marked} == set(LABELS)
        assert any(r["clip_id"] in long_ for r in marked)
        assert len(marked) == 5


def test_curation_sums(spec: dict, rows: list[dict[str, str]]):
    up = spec["manifest"]["upstream"]
    cur = up["curation"]
    assert sum(v["listed"] for v in cur["per_split"].values()) + sum(cur["excluded"].values()) == cur["total_upstream"] == up["rows"] == 236
    counts = Counter(r["split"] for r in rows)
    assert sorted(cur["per_split"]) == FOLDS
    for s, v in cur["per_split"].items():
        assert v["listed"] == counts[s] and v["staged"] == v["listed"] - v["missing"]
    assert cur["excluded"] == {} and cur["leakage_audit"]["excluded"] == 0 and cur["short_clips"] == 0
    assert spec["protocol"]["train_draw"] is None and spec["protocol"]["clip_seconds"] is None
    mm = F.load_module(HERE / "make_manifest.py")
    assert up["sha256"] == spec["source"]["sha256"]["beijing_opera_percussion_instrument_1.0.zip"] == mm.ARCHIVE_SHA256
    assert up["upstream_files"] == {"zenodo/1285212/beijing_opera_percussion_instrument_1.0.zip": mm.ARCHIVE_SHA256, **mm.HEAR_UPSTREAM_FILES}
    assert spec["source"]["bytes"] == mm.ARCHIVE_BYTES
    fold_of = {r["clip_id"]: r["split"] for r in rows}
    assert fold_of[mm.DUPLICATE_AUDIO[0]] == fold_of[mm.DUPLICATE_AUDIO[1]]  # the identical pair is held out together


def test_duplicate_strokes_are_the_waived_rows(rows: list[dict[str, str]]):
    """The identical pair make_manifest.py checks is fold03 rows 28-29, the rows the template's waiver names."""
    mm = F.load_module(HERE / "make_manifest.py")
    fold03 = [r["clip_id"] for r in rows if r["split"] == "fold03"]
    assert sorted(fold03.index(c) for c in mm.DUPLICATE_AUDIO) == [28, 29]
    src = (HERE / "bridge_template.py").read_text(encoding="utf-8")
    assert '"waive": {"E_DUPLICATE_CLIPS":' in src and "fold03 rows 28-29" in src
    assert all(c in src for c in mm.DUPLICATE_AUDIO)


def test_metric_names_resolve(spec: dict):
    """Every listed metric is the folder's (``eval.py`` ``METRICS``) or a core metric of the scorer's families
    (``beijing_opera``, ``clf``): ``yavih.testing.folder``'s ``assert_metric_names_resolve`` checks the scorer's own
    name only, so the family is checked here."""
    from yavih.metrics.registry import REGISTRY, allows

    ev = _eval()
    families = ev.SCORER.families()
    assert families == {"beijing_opera", "clf"}
    m = spec["metrics"]
    for name in [*m["list"], *m["floors"], *m["controls"]]:
        assert name in ev.METRICS or (name in REGISTRY and allows(REGISTRY[name], families)), name
    assert spec["scorer"] == "beijing_opera" and m["headline"] == "top1_acc_mean"
    assert m["list"] == ["top1_acc_mean", "top1_acc_std", "top1_acc_per_fold", "n_folds", "n_eval"]
    assert m["floors"] == ["top1_acc_floor"] and m["controls"] == []
    assert m["ci"] == {"top1_acc_mean": "pooled_binomial"}
    assert m["chance"] == {"top1_acc_mean": pytest.approx(0.25)}
    assert m["aggregation"] == {"over": "folds", "report": ["mean", "pstd", "per_fold"]}


def test_scorer_training_block():
    """The folder scorer's pinned block (``eval.py`` ``TRAIN``): batches of 32, up to 100 epochs, patience 20, lr 1e-4."""
    from yavih import Benchmark
    from yavih.readouts.base import pinned_config

    cfg = pinned_config("beijing_opera", Benchmark.load(str(HERE)))
    assert (cfg.batch_size, cfg.max_epochs, cfg.patience, cfg.lr) == (32, 100, 20, 1e-4)
    assert tuple(cfg.lr_grid) == ()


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


def _fold_population(seed: int, sizes=(48, 47, 47, 47, 47), c: int = 4):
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
    """The floor's constant class index per fold: the train-majority classes of the real folds score 0.212."""
    ev = _eval()
    o, t, meta = _fold_population(7)
    floor = np.concatenate([np.full(len(f["targets"]), 2, dtype=np.int64) for f in meta["folds"].values()])
    expected = np.mean([np.mean(np.asarray(f["targets"]) == 2) for f in meta["folds"].values()])
    assert ev.top1_acc_floor(floor, t, {}, meta) == pytest.approx(expected)
    with pytest.raises(ValueError):
        ev.top1_acc_mean(o[:-1], t[:-1], {}, meta)  # pooled rows must equal the folds' rows


def test_floor_value_on_the_real_folds(rows: list[dict[str, str]]):
    """metrics.notes' floor: each fold's train-majority class (xiaoluo, naobo, naobo, xiaoluo, xiaoluo) on the held-out
    fold gives 0.250 / 0.128 / 0.191 / 0.255 / 0.234, mean 0.212."""
    from yavih.metrics import EmptyGroup

    ev = _eval()
    idx = {c: i for i, c in enumerate(LABELS)}
    folds, outs, tgts = {}, [], []
    for f in FOLDS:
        train = Counter(idx[r["labels"]] for r in rows if r["split"] != f)
        top = max(sorted(train), key=lambda k: train[k])
        t = np.array([idx[r["labels"]] for r in rows if r["split"] == f])
        o = np.full(len(t), top, dtype=np.int64)
        folds[f] = {"outputs": o, "targets": t}
        outs.append(o)
        tgts.append(t)
    meta = {"folds": folds, "num_classes": 4}
    per = ev.top1_acc_per_fold(np.concatenate(outs), np.concatenate(tgts), {}, meta)
    assert per == pytest.approx([12 / 48, 6 / 47, 9 / 47, 12 / 47, 11 / 47])
    assert ev.top1_acc_floor(np.concatenate(outs), np.concatenate(tgts), {}, meta) == pytest.approx(0.2117, abs=1e-4)
    empty = {"folds": {**folds, "fold04": {"outputs": np.zeros(0, np.int64), "targets": np.zeros(0, np.int64)}}, "num_classes": 4}
    n = sum(len(v["targets"]) for v in empty["folds"].values())
    with pytest.raises(EmptyGroup):
        ev.top1_acc_mean(np.concatenate(outs)[:n], np.concatenate(tgts)[:n], {}, empty)


def test_hear_top1_hand_checked():
    hs = F.load_module(HERE / "hear_score.py")
    pred = np.array([[0.1, 0.9], [0.8, 0.2], [0.5, 0.5]])
    onehot = np.array([[0, 1], [0, 1], [1, 0]])
    assert hs.Top1Accuracy(label_to_idx={})(pred, onehot) == pytest.approx(2 / 3)  # a tie is argmax's first index
    agg = hs.aggregate_test_results({"fold00": {"top1_acc": 0.5}, "fold01": {"top1_acc": 0.7}})
    assert agg == {"top1_acc_mean": pytest.approx(0.6), "top1_acc_std": pytest.approx(0.1414213562)}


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
    rel = f"{TOP}/222361__ajaysm__xiaoluo-65.wav"
    assert hs.label_of(rel) == "xiaoluo" and hs.relpath_to_unique_filestem(rel) == "222361__ajaysm__xiaoluo-65"
    assert hs.generic_task_config["nfolds"] == 5 and hs.generic_task_config["split_mode"] == "new_split_kfold"
    assert hs.generic_task_config["sample_duration"] == HEAR_S


def test_folds_rederive_from_names(rows: list[dict[str, str]]):
    """The committed folds are HEAR's split_k_folds of the sorted stems with the first seed (order-independent)."""
    hs = F.load_module(HERE / "hear_split.py")
    derived = hs.derive([r["rel_path"] for r in rows][::-1])
    fold_of = {d["stem"]: (d["fold"], d["label"]) for d in derived}
    assert all(fold_of[r["clip_id"]] == (r["split"], r["labels"]) for r in rows)


# ----------------------------------------------------------------------------- make_manifest.py --check


def _stand_in_archive(path: Path, rows: list[dict[str, str]]) -> None:
    """The archive's layout rebuilt from the manifest: the top folder, _readme_and_license.txt and
    <stem>.wav (empty) in manifest order, as beijing_opera_percussion_instrument_1.0.zip holds them."""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{TOP}/", b"")
        z.writestr(f"{TOP}/_readme_and_license.txt", b"Sound pack downloaded from Freesound\n")
        for r in rows:
            z.writestr(f"{TOP}/{r['clip_id']}.wav", b"")


def test_make_manifest_check(tmp_path: Path, rows: list[dict[str, str]], capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch):
    """``make_manifest.py --no-media --check`` re-derives manifest.csv.gz and classes.csv byte-identically from the
    archive's names, and prints the committed ``manifest.upstream`` block. The stand-in archive holds empty wavs, so
    its digest is substituted for the pinned one."""
    mm = F.load_module(HERE / "make_manifest.py")
    archive = tmp_path / "beijing_opera_percussion_instrument_1.0.zip"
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
    up["upstream_files"] = {**up["upstream_files"], "zenodo/1285212/beijing_opera_percussion_instrument_1.0.zip": report["upstream"]["sha256"]}
    assert report["upstream"] == up
    assert y["manifest"]["upstream"]["sha256"] == pinned
    # a renamed stroke (another stem sorts elsewhere) moves strokes between HEAR folds: --check fails
    moved = [dict(r) for r in rows]
    moved[0]["clip_id"] = "999999__ajaysm__" + moved[0]["labels"] + "-99"
    _stand_in_archive(archive, moved)
    monkeypatch.setattr(mm, "ARCHIVE_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    assert mm.main(["--no-media", "--metadata", str(archive), "--check"]) == 1


def _hear_task_files(rows: list[dict[str, str]]) -> dict[str, bytes]:
    """HEAR's fold files as hear-preprocess writes them (``{"<stem>.wav": [label]}``, class names), built from ``rows``."""
    folds: dict[str, dict[str, list[str]]] = {f: {} for f in FOLDS}
    for r in rows:
        folds[r["split"]][f"{r['clip_id']}.wav"] = [r["labels"]]
    files = {f"{f}.json": json.dumps(v, indent=True).encode() for f, v in folds.items()}
    files["labelvocabulary.csv"] = ("idx,label\n" + "".join(f"{i},{lab}\n" for i, lab in enumerate(LABELS))).encode()
    files["task_metadata.json"] = json.dumps({"task_name": "beijing_opera", "version": "v1.0-hear2021", "mode": "full",
                                              "split_mode": "new_split_kfold", "nfolds": 5}).encode()
    return files


def _write_hear_tar(path: Path, files: dict[str, bytes]) -> None:
    import io
    import tarfile

    with tarfile.open(path, "w:gz") as tar:
        for name, data in [*files.items(), ("48000/fold00/x.wav", b"RIFF")]:
            info = tarfile.TarInfo(f"tasks/beijing_opera-v1.0-hear2021-full/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_hear_archive_cross_check(tmp_path: Path, rows: list[dict[str, str]], capsys: pytest.CaptureFixture):
    """``--hear-archive`` passes on fold files that agree with the manifest (a tar.gz or an extracted directory) and
    fails on one clip in another fold, one relabelled clip, a clip missing from HEAR, or another vocabulary order."""
    mm = F.load_module(HERE / "make_manifest.py")
    files = _hear_task_files(rows)
    tar = tmp_path / "hear-beijing_opera.tar.gz"
    _write_hear_tar(tar, files)
    assert mm.main(["--hear-archive", str(tar)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["cross_check"]["same_fold_and_label"] == 236 and out["cross_check"]["hear_per_fold"] == CLIPS
    assert out["cross_check"]["labelvocabulary"] == LABELS and out["archive"]["md5"]
    task = tmp_path / "x" / "tasks" / "beijing_opera-v1.0-hear2021-full"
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
    other = lambda lab: LABELS[(LABELS.index(lab) + 1) % 4]  # noqa: E731
    rc, cc = mutated(lambda f: f["fold00.json"].__setitem__(key, [other(f["fold00.json"][key][0])]))
    assert rc == 1 and cc["label_mismatch"] == 1 and cc["fold_mismatch"] == 0
    rc, cc = mutated(lambda f: f["fold00.json"].pop(key))
    assert rc == 1 and cc["missing_from_hear"] == 1
    reversed_order = LABELS[::-1]
    rc, cc = mutated(lambda f: None, ("idx,label\n" + "".join(f"{i},{lab}\n" for i, lab in enumerate(reversed_order))).encode())
    assert rc == 1 and cc["same_fold_and_label"] == 236


# ----------------------------------------------------------------------------- reader + template on synthetic wavs


def test_reader_smoke_synthetic_raw(isolated: Path):
    """The reader hands over each stored wav byte for byte with its header facts and ``meta == {"facts": {}}``;
    canaries equal their originals."""
    from yavih import Benchmark

    probe = Benchmark.from_dir(HERE)
    m = probe.manifest("fold02")
    media = isolated / "media"
    (media / TOP).mkdir(parents=True)
    lengths = [3072, 9261, 44100, 113400, 210000, 394240]  # 0.07 s (the shortest stroke) to 8.94 s (the longest)
    for i, n in enumerate(lengths):
        _write_wav(media / TOP / f"{m.clip_id[i]}.wav", n, i)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    samples = list(b.reader("fold02", rows=range(0, 6), batch_size=1, canaries=1))
    assert [s.row for s in samples[:6]] == list(range(6)) and len(samples) == 7
    for s, n in zip(samples[:6], lengths, strict=True):
        assert set(s.streams) == {"audio"} and s.meta == {"facts": {}} and s.split == "fold02"
        st = s.streams["audio"]
        f = media / TOP / f"{s.clip_id}.wav"
        assert st.bytes() == f.read_bytes()
        assert {k: st.info[k] for k in INFO_KEYS} == {
            "duration_s": pytest.approx(n / NATIVE_SR), "sample_rate": NATIVE_SR, "n_samples": n, "channels": 1,
            "container": "wav", "bytes": f.stat().st_size,
        }
    c = samples[6]
    assert c._canary_of == c.row and c.streams["audio"].bytes() == samples[c.row].streams["audio"].bytes()


def test_reader_to_template_end_to_end(isolated: Path):
    """The template reads HEAR's 4.77 s: a short stroke whole plus zeros, a long one cut at 4.77 s."""
    from yavih import Benchmark
    from yavih.bridge import validate_describe

    probe = Benchmark.from_dir(HERE)
    m = probe.manifest("fold00")
    media = isolated / "media"
    (media / TOP).mkdir(parents=True)
    lengths = [3072, 394240]
    for i, n in enumerate(lengths):
        _write_wav(media / TOP / f"{m.clip_id[i]}.wav", n, 10 + i)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    mod = F.load_module(HERE / "bridge_template.py")
    bridge = mod.BeijingOperaBridge(b.view(), {})
    d = bridge.describe()
    validate_describe(d, bridge, b)
    assert d["reading"] == "a" and d["input"]["audio"]["temporal"] == {"rule": "full", "max_s": HEAR_S, "pad_to_s": HEAR_S}
    samples = list(b.reader("fold00", rows=range(0, 2)))
    feats, pos, used = F.encode_prepared(bridge, samples)
    assert np.asarray(feats).shape[0] == 2 and pos is None
    full = round(HEAR_S * NATIVE_SR)  # 210 357 samples
    assert [u["audio"] for u in used] == [{"samples": [[0, 3072]], "pad": [0, full - 3072]},
                                          {"samples": [[0, full]], "pad": [0, 0]}]


# ----------------------------------------------------------------------------- the staged copy

MEDIA_ROOT = F.site_root(HERE, "media_root", needs=("beijing_opera_percussion_instrument_1.0.zip", TOP))


@pytest.mark.skipif(MEDIA_ROOT is None, reason="Beijing Opera not staged on this machine")
def test_make_manifest_check_staged(capsys: pytest.CaptureFixture):
    """On the staged copy: the pinned archive, every unpacked wav present with the 44.1 kHz mono float header, and
    the identical daluo pair."""
    mm = F.load_module(HERE / "make_manifest.py")
    assert mm.main(["--media-root", str(MEDIA_ROOT), "--check"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["derived"]["per_class"] == PER_CLASS


def _hear_archive() -> Path | None:
    if MEDIA_ROOT is None:
        return None
    p = Path(MEDIA_ROOT) / "hear" / "hear2021-beijing_opera-v1.0-hear2021-full-48000.tar.gz"
    return p if p.is_file() else None


HEAR_ARCHIVE = _hear_archive()


@pytest.mark.skipif(HEAR_ARCHIVE is None, reason="HEAR's beijing_opera archive (Zenodo 6332517) not staged on this machine")
def test_hear_archive_staged(capsys: pytest.CaptureFixture):
    """HEAR's published fold files put every clip of the manifest in the same fold with the same label."""
    mm = F.load_module(HERE / "make_manifest.py")
    rc = mm.main(["--hear-archive", str(HEAR_ARCHIVE)])
    out = json.loads(capsys.readouterr().out)
    assert out["problems"] == [] and out["cross_check"]["same_fold_and_label"] == 236, out["cross_check"]
    assert rc == 0


@pytest.mark.skipif(MEDIA_ROOT is None, reason="Beijing Opera not staged on this machine")
def test_reader_smoke_real_media(isolated: Path):
    from yavih import Benchmark

    b = Benchmark.from_dir(HERE, data={"media_root": str(MEDIA_ROOT)})
    samples = list(b.reader("fold01", rows=range(0, 4)))
    for s in samples:
        st = s.streams["audio"]
        assert st.info["sample_rate"] == NATIVE_SR and st.info["channels"] == 1
        assert 0.06 < st.info["duration_s"] < 9.0
        raw = st.bytes()
        assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE" and s.meta == {"facts": {}}
