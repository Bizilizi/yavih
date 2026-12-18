"""Folder tests of the ``vocal_imitations`` benchmark (run: ``python -m pytest "$(yavih bench path vocal_imitations)/tests" -q -p no:cacheprovider``).

Three groups:

* yaml / manifest / classes facts, the copied HEAR scorer (mAP against scikit-learn's and the core's AP, top-1
  against the core's fold accuracy, the softmax) and the copied hear-preprocess task derivation (``hear_split.py``)
  on hand-checked inputs: run anywhere;
* ``make_manifest.py --check`` from a stand-in member list and ``vocal_imitations.txt`` rebuilt from the committed
  manifest, ``--hear-archive`` on fold files built from it, the reader and the bridge template on synthetic wavs: run
  anywhere (soundfile for the wavs);
* checks against the staged copy (the pinned member list and metadata, the re-derivation with the wav headers, the
  reader on real wavs, HEAR's archive): skip when it is absent.
"""

from __future__ import annotations

import csv
import io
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

FOLDS = ["fold00", "fold01", "fold02"]
CLIPS = {"fold00": 1867, "fold01": 1867, "fold02": 1867}
N_CLASSES = 302
RATES = {48000: 3944, 44100: 1456, 192000: 197, 8000: 4}
INFO_KEYS = ["duration_s", "sample_rate", "n_samples", "channels", "container", "bytes"]
CLIP_ID_RE = re.compile(r"^(\d{3})-(\d{16})$")
INCLUDED = "VocalImitationSet/vocal_imitations/included/"
HEAR_S = 11.26


@pytest.fixture()
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No site config, no site census, no media-root override."""
    monkeypatch.setenv("YAVIH_CONFIG", str(tmp_path / "_no_such_config.toml"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("YAVIH_HOME", str(tmp_path / "yavih_home"))
    monkeypatch.delenv("YAVIH_DATA__VOCAL_IMITATIONS__MEDIA_ROOT", raising=False)
    return tmp_path


def _write_wav(path: Path, n_frames: int, sr: int, seed: int) -> None:
    sf = pytest.importorskip("soundfile")
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.random.default_rng(seed).uniform(-0.5, 0.5, n_frames) * 32767).astype(np.int16)
    sf.write(path, pcm, sr, subtype="PCM_16")


def _hear_split():
    return F.load_module(HERE / "hear_split.py")


def _eval():
    return F.load_module(HERE / "eval.py")


def _hear_score():
    return F.load_module(HERE / "hear_score.py")


def _archive_name(r: dict[str, str]) -> str:
    """The archive member of a manifest row: the reference name without ``_reference.wav``, ``-``, the imitation id."""
    return f"{INCLUDED}{r['labels'].removesuffix('_reference.wav')}-{r['clip_id'].split('-')[1]}.wav"


# ----------------------------------------------------------------------------- yaml + files


def test_sha256_matches(spec: dict):
    F.assert_manifest_hashes(HERE, spec)


def test_manifest_schema_and_names(rows: list[dict[str, str]]):
    assert list(rows[0]) == ["clip_id", "labels", "split", "rel_path", "participant_id", "smoke"]
    ids = [r["clip_id"] for r in rows]
    assert len(set(ids)) == len(ids) == 5601
    for r in rows:
        m = CLIP_ID_RE.match(r["clip_id"])
        assert m and r["labels"].startswith(m.group(1)) and r["labels"].endswith("_reference.wav"), r["clip_id"]
        assert r["rel_path"] == f"included/{r['clip_id']}.wav"
        assert re.match(r"^\d+\.0$", r["participant_id"]), r["participant_id"]
    names = [_archive_name(r) for r in rows]
    assert names == sorted(names)  # the archive's order: sorted by path
    assert len({r["clip_id"].split("-")[1] for r in rows}) < 5601  # the imitation id alone repeats across classes


def test_splits_assigned_once(spec: dict, rows: list[dict[str, str]]):
    s = spec["splits"]
    assert F.assert_splits_assigned_once(spec, rows) == CLIPS == spec["budget"]["clips"]
    assert s["folds"] == FOLDS and s["train"] == [] and s["eval"] == [] and s["unused"] == []


def test_classes_and_balance(classes: list[dict[str, str]], rows: list[dict[str, str]]):
    names = [c["name"] for c in classes]
    assert names == sorted({r["labels"] for r in rows}) and len(names) == N_CLASSES  # HEAR's labelvocabulary order
    assert [int(c["index"]) for c in classes] == list(range(N_CLASSES))
    assert [n[:3] for n in names] == [f"{i:03d}" for i in range(N_CLASSES)]  # the dataset's class ids, 000 … 301
    per_class = Counter(r["labels"] for r in rows)
    assert (min(per_class.values()), max(per_class.values())) == (13, 23)
    for f in FOLDS:  # HEAR's split_k_folds keeps every label in every fold
        assert {r["labels"] for r in rows if r["split"] == f} == set(names)


def test_smoke_rows(rows: list[dict[str, str]]):
    """Per fold: the first clip of each of four classes in manifest order (``smoke_marks``) and the fold's first clip
    longer than HEAR's 11.26 s (``SMOKE_LONG``: it fills the template's padded input, so that no token position is zero
    padding in every smoke clip of the fold, ``E_DEAD_ROWS``)."""
    mm = F.load_module(HERE / "make_manifest.py")
    smoke = [r for r in rows if r["smoke"]]
    assert {r["smoke"] for r in rows} == {"", "1"}
    assert dict(Counter(r["split"] for r in smoke)) == {f: 5 for f in FOLDS}
    first_classes = sorted({r["labels"] for r in rows})[:4]
    for f in FOLDS:
        fold = [r for r in rows if r["split"] == f]
        first: dict[str, str] = {}
        for r in fold:
            first.setdefault(r["labels"], r["clip_id"])
        want = {first[lab] for lab in first_classes} | {mm.SMOKE_LONG[f]}
        marked = [r for r in smoke if r["split"] == f]
        assert {r["clip_id"] for r in marked} == want
        assert len({r["labels"] for r in marked}) >= 2


def test_participant_leakage_is_recorded(spec: dict, rows: list[dict[str, str]]):
    folds_of: dict[str, set[str]] = {}
    for r in rows:
        folds_of.setdefault(r["participant_id"], set()).add(r["split"])
    multi = sum(len(v) > 1 for v in folds_of.values())
    assert (multi, len(folds_of)) == (434, 470)  # HEAR draws its folds over files, not participants
    assert f"{multi} of {len(folds_of)} participant ids" in spec["manifest"]["upstream"]["curation"]["leakage_audit"]["against"]


def test_curation_sums(spec: dict, rows: list[dict[str, str]]):
    up = spec["manifest"]["upstream"]
    cur = up["curation"]
    assert sum(v["listed"] for v in cur["per_split"].values()) + sum(cur["excluded"].values()) == cur["total_upstream"] == up["rows"] == 11243
    counts = Counter(r["split"] for r in rows)
    assert sorted(cur["per_split"]) == FOLDS
    for s, v in cur["per_split"].items():
        assert v["listed"] == counts[s] and v["staged"] == v["listed"] - v["missing"]
    assert cur["leakage_audit"]["excluded"] == 0
    assert spec["protocol"]["train_draw"] is None and spec["protocol"]["clip_seconds"] is None
    mm = F.load_module(HERE / "make_manifest.py")
    src = spec["source"]["sha256"]
    assert up["sha256"] == src["VocalImitationSet_v1.1.3.zip"] == mm.ZIP_SHA256
    assert up["upstream_files"]["vocal_imitation_set/VocalImitationSet_v1.1.3.zip"] == mm.ZIP_SHA256
    assert up["upstream_files"]["vocal_imitation_set/VocalImitationSet.members"] == src["VocalImitationSet.members"] == mm.MEMBERS_SHA256
    assert up["upstream_files"]["vocal_imitation_set/VocalImitationSet/vocal_imitations.txt"] == src["vocal_imitations.txt"] == mm.TXT_SHA256
    assert {k: v for k, v in up["upstream_files"].items() if not k.startswith("vocal_imitation_set/")} == mm.HEAR_UPSTREAM_FILES
    assert spec["source"]["bytes"] == mm.ZIP_BYTES
    step1 = F.load_module(HERE / "prepare" / "01_download.py")
    assert (step1.ZIP_BYTES, step1.ZIP_MD5, step1.ZIP_SHA256, step1.MEMBERS_SHA256, step1.TXT_SHA256) == (
        mm.ZIP_BYTES, mm.ZIP_MD5, mm.ZIP_SHA256, mm.MEMBERS_SHA256, mm.TXT_SHA256)
    assert src["included.sha256sum"] in (HERE / "prepare" / "02_verify.sh").read_text(encoding="utf-8")


def test_metric_names_resolve(spec: dict):
    F.assert_metric_names_resolve(HERE, spec)
    m = spec["metrics"]
    assert spec["scorer"] == "clf" and m["headline"] == "map_mean"
    assert m["list"] == ["map_mean", "map_std", "map_per_fold", "top1_acc_mean", "top1_acc_std", "top1_acc_per_fold", "n_folds", "n_eval"]
    assert m["floors"] == ["map_mean_floor", "top1_acc_floor"] and m["controls"] == []
    assert m["ci"] == {"top1_acc_mean": "pooled_binomial"}
    assert m["aggregation"] == {"over": "folds", "report": ["mean", "pstd", "per_fold"]}


def _fold_meta(rows):
    idx = {c: i for i, c in enumerate(sorted({r["labels"] for r in rows}))}
    t = np.concatenate([[idx[r["labels"]] for r in rows if r["split"] == f] for f in FOLDS])
    meta = {"folds": {f: {"targets": np.array([idx[r["labels"]] for r in rows if r["split"] == f])} for f in FOLDS},
            "num_classes": N_CLASSES}
    return idx, t, meta


def test_floor_values_in_notes(spec: dict, rows: list[dict[str, str]]):
    """The floors the notes quote: each fold's train-majority class (ties to the lowest index), as the core clf floor
    builds it (one-hot logits), through this folder's metrics: mAP 1/302, top-1 0.0011."""
    ev = _eval()
    idx, t, meta = _fold_meta(rows)
    outs = []
    for f in FOLDS:
        train = np.array([idx[r["labels"]] for r in rows if r["split"] != f])
        o = np.zeros((CLIPS[f], N_CLASSES), np.float32)
        o[:, np.bincount(train, minlength=N_CLASSES).argmax()] = 1.0
        outs.append(o)
    floor = np.concatenate(outs)
    assert ev.map_mean_floor(floor, t, {}, meta) == pytest.approx(1 / N_CLASSES, abs=1e-12)
    assert round(ev.top1_acc_floor(floor, t, {}, meta), 4) == 0.0011
    notes = " ".join(spec["metrics"]["notes"])
    assert "1/302 = 0.0033" in notes and "is 0.0011" in notes
    assert spec["metrics"]["chance"] == {"map_mean": 0.0071, "top1_acc_mean": 0.0033}
    # The chance value in closed form: a random ranking of N rows with P positives has expected AP
    # H_N/N + (P-1)/(N-1) * (1 - H_N/N), H_N the N-th harmonic number; mean over the classes, then over the folds.
    per_fold = []
    for f in FOLDS:
        counts = Counter(r["labels"] for r in rows if r["split"] == f)
        n = sum(counts.values())
        h = float(np.sum(1.0 / np.arange(1, n + 1))) / n
        per_fold.append(np.mean([h + (p - 1) / (n - 1) * (1 - h) for p in counts.values()]))
    value = float(np.mean(per_fold))
    assert round(value, 4) == 0.0071


def test_yaml_identity(spec: dict):
    ic = spec["input_contract"]
    assert {k: v["kind"] for k, v in spec["fields"].items()} == {"audio": "audio"}
    assert set(ic["handed_over"]) == set(ic["info"]) == {"audio"} and ic["info"]["audio"] == INFO_KEYS
    assert ic["facts"] == [] and ic["materialize"] is None and spec["external"] == []
    assert spec["protocol_version"] == 1 == spec["changelog"][-1]["version"] and len(spec["changelog"]) == 1


def test_prepare_scripts_present():
    names = sorted(p.name for p in (HERE / "prepare").iterdir() if p.is_file())
    assert names == ["01_download.py", "02_verify.sh", "03_make_manifest.sh"]


def test_step01_staged_names(rows: list[dict[str, str]]):
    """Step 01 stages each archive member under the manifest's rel_path."""
    import zipfile

    step1 = F.load_module(HERE / "prepare" / "01_download.py")
    for r in rows[:50]:
        info = zipfile.ZipInfo(_archive_name(r))
        assert step1.staged_path(Path("root"), info) == Path("root") / r["rel_path"]


def test_step01_range_read_retries_truncated_body(monkeypatch: pytest.MonkeyPatch):
    """A range read whose body ends early (``http.client.IncompleteRead``, which is not an ``OSError``) is retried."""
    import http.client

    step1 = F.load_module(HERE / "prepare" / "01_download.py")
    calls: list[tuple[int, int]] = []

    class Resp:
        def __init__(self, lo: int, hi: int):
            self.lo, self.hi = lo, hi

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self) -> bytes:
            calls.append((self.lo, self.hi))
            if len(calls) == 1:
                raise http.client.IncompleteRead(b"x")
            return bytes(self.hi - self.lo + 1)

    monkeypatch.setattr(step1, "_open", lambda lo, hi=None: Resp(lo, hi))
    monkeypatch.setattr(step1.time, "sleep", lambda s: None)
    assert step1.RangeFile(100, block=10).read(5) == bytes(5)
    assert calls == [(0, 9), (0, 9)]


# ----------------------------------------------------------------------------- the copied HEAR scorer


def _fold_population(seed: int, sizes=(40, 41, 39), c: int = 6):
    rng = np.random.default_rng(seed)
    folds, outs, tgts = {}, [], []
    for k, n in enumerate(sizes):
        t = rng.integers(0, c, n)
        o = (rng.normal(size=(n, c)) * 3).astype(np.float32)
        o[np.arange(n), t] += rng.uniform(0, 3)  # some signal
        folds[f"fold{k:02d}"] = {"outputs": o, "targets": t}
        outs.append(o)
        tgts.append(t)
    return np.concatenate(outs), np.concatenate(tgts), {"folds": folds, "num_classes": c}


def test_hear_map_equals_sklearn():
    """The stand-in for scikit-learn's ``average_precision_score(average="macro")``, including a class without a
    positive (scikit-learn >= 1.1 scores it 0, with a warning) and tied scores."""
    import warnings

    sk = pytest.importorskip("sklearn.metrics")
    hs = _hear_score()
    rng = np.random.default_rng(0)
    for trial in range(20):
        n, c = 30, 5
        t = rng.integers(0, c - (trial % 2), n)  # odd trials: the last class has no positive
        y = np.eye(c)[t]
        s = rng.normal(size=(n, c))
        if trial % 3 == 0:
            s = np.round(s, 1)  # ties
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "No positive class found in y_true"
            want = sk.average_precision_score(y, s, average="macro")
        assert hs.average_precision_score(y, s, average="macro") == pytest.approx(want, abs=1e-12)
        assert hs.MeanAveragePrecision(label_to_idx={})(s, y) == pytest.approx(want, abs=1e-12)


def test_hear_map_hand_checked():
    hs = _hear_score()
    y = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    s = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.2, 0.8]])
    # class 0: ranks 1 (+), 2 (-), 3 (+), 4 (-) -> AP = (1 + 2/3) / 2; class 1: ranks 1 (+), 2 (-), 3 (+) -> same
    assert hs.MeanAveragePrecision(label_to_idx={})(s, y) == pytest.approx(5 / 6)
    with pytest.raises(ValueError):
        hs.average_precision_score(y, s, average="micro")


def test_softmax_is_hears_and_moves_map():
    """HEAR scores softmax probabilities; on the same logits the mAP of the probabilities differs from that of the
    logits (softmax re-ranks a class column), and top-1 does not."""
    ev, hs = _eval(), _hear_score()
    o, t, meta = _fold_population(3)
    p = hs.softmax(o)
    assert p.dtype == np.float32 and np.allclose(p.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(p, np.exp(o) / np.exp(o).sum(axis=1, keepdims=True), atol=1e-6)
    onehot = np.eye(meta["num_classes"])[t]
    sizes = [len(f["targets"]) for f in meta["folds"].values()]
    lo, by_logits = 0, []
    for n in sizes:
        by_logits.append(hs.MeanAveragePrecision(label_to_idx={})(o[lo:lo + n], onehot[lo:lo + n]))
        lo += n
    assert ev.map_per_fold(o, t, {}, meta) != pytest.approx(by_logits, abs=1e-6)
    assert ev.map_mean(o, t, {}, meta) == pytest.approx(float(np.mean(ev.map_per_fold(o, t, {}, meta))))
    assert ev.map_std(o, t, {}, meta) == pytest.approx(float(np.std(ev.map_per_fold(o, t, {}, meta), ddof=1)))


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


def test_map_matches_core_map_per_fold():
    """Per fold, HEAR's mAP of the softmax equals the core's macro AP of the same probabilities."""
    from yavih.metrics.classification import macro_average_precision

    ev, hs = _eval(), _hear_score()
    o, t, meta = _fold_population(11)
    lo, want = 0, []
    for f in meta["folds"].values():
        n = len(f["targets"])
        want.append(macro_average_precision(hs.softmax(o[lo:lo + n]), np.eye(meta["num_classes"])[t[lo:lo + n]]))
        lo += n
    assert ev.map_per_fold(o, t, {}, meta) == pytest.approx(want, abs=1e-12)
    with pytest.raises(ValueError):
        ev.map_mean(o[:-1], t[:-1], {}, meta)  # pooled rows must equal the folds' rows


def test_hear_aggregate_hand_checked():
    hs = _hear_score()
    agg = hs.aggregate_test_results({"fold00": {"mAP": 0.5, "top1_acc": 0.2}, "fold01": {"mAP": 0.7, "top1_acc": 0.4}})
    assert agg == {"mAP_mean": pytest.approx(0.6), "mAP_std": pytest.approx(0.1414213562),
                   "top1_acc_mean": pytest.approx(0.3), "top1_acc_std": pytest.approx(0.1414213562)}
    assert hs.data_splits_from_folds(FOLDS)[0] == {"train": ["fold02"], "valid": ["fold01"], "test": ["fold00"]}


# ----------------------------------------------------------------------------- the copied hear-preprocess derivation


def test_task_config_is_hears():
    hs = _hear_split()
    assert {k: hs.TASK_CONFIG[k] for k in ("split_mode", "nfolds", "prediction_type", "sample_duration")} == {
        "split_mode": "new_split_kfold", "nfolds": 3, "prediction_type": "multiclass", "sample_duration": 11.26}
    assert hs.TASK_CONFIG["evaluation"][0] == "mAP"  # HEAR's primary score is the first


def test_get_requires_metadata_hand_checked():
    hs = _hear_split()
    inc = "VocalImitationSet/vocal_imitations/included/"
    paths = [f"{inc}a-1.wav", f"{inc}b-2.wav", "VocalImitationSet/vocal_imitations/excluded/c-3.wav", f"{inc}.DS_Store"]
    meta = [{"imitation_filename": "a-1.wav", "reference_filename": "a_reference.wav", "included": "True"},
            {"imitation_filename": "b-2.wav", "reference_filename": "b_reference.wav", "included": "True"},
            {"imitation_filename": "c-3.wav", "reference_filename": "c_reference.wav", "included": "False"}]
    assert hs.get_requires_metadata(paths, meta) == [{"relpath": f"{inc}a-1.wav", "label": "a_reference.wav"},
                                                     {"relpath": f"{inc}b-2.wav", "label": "b_reference.wav"}]
    with pytest.raises(AssertionError, match="corresponding metadata"):  # an included wav without its row
        hs.get_requires_metadata(paths, [meta[0], {**meta[1], "included": "False"}, meta[2]])
    with pytest.raises(AssertionError, match="1:1"):  # a repeated merge key
        hs.get_requires_metadata(paths, [*meta, meta[0]])
    with pytest.raises(AssertionError, match="included"):
        hs.get_requires_metadata(paths, [{**meta[0], "included": "yes"}])


def test_split_k_folds_retries_seeds():
    """With a rare label the first seeds leave it out of a fold; the returned seed is the first that does not."""
    import random

    hs = _hear_split()
    keys = [(f"k{i:02d}", "A") for i in range(12)] + [("r0", "B"), ("r1", "B"), ("r2", "B")]
    folds, seed = hs.split_k_folds(keys, k_folds=3)
    assert all({lab for k, lab in keys if folds[k] == f} == {"A", "B"} for f in FOLDS)
    seeds = ["split_k_folds"] + [f"split_k_folds_retry_{i}" for i in range(999)]
    for s in seeds[:seeds.index(seed)]:  # every earlier seed fails the label check
        shuffled = sorted(k for k, _ in keys)
        random.Random(s).shuffle(shuffled)
        parts = [set(p.tolist()) for p in np.array_split(shuffled, 3)]
        assert not all({"r0", "r1", "r2"} & p for p in parts)
    assert sorted(Counter(folds.values()).values()) == [5, 5, 5]


# ----------------------------------------------------------------------------- make_manifest.py --check


def _standin_inputs(rows: list[dict[str, str]]) -> tuple[list[str], bytes]:
    """A stand-in member list and ``vocal_imitations.txt`` rebuilt from the committed manifest: the included wavs
    under their archive names plus 5 642 stand-in excluded imitations (rows marked not included)."""
    names = ["VocalImitationSet/", *(_archive_name(r) for r in rows)]
    names += [f"VocalImitationSet/vocal_imitations/excluded/999x-{i:016d}.wav" for i in range(5642)]
    out = io.StringIO()
    w = csv.writer(out, delimiter="\t", lineterminator="\n")
    w.writerow(["", "imitation_filename", "reference_filename", "included", "participant_id"])
    for i, r in enumerate(rows):
        w.writerow([i, Path(_archive_name(r)).name, r["labels"], "True", r["participant_id"]])
    for i in range(5642):
        w.writerow([5601 + i, f"999x-{i:016d}.wav", "999x_reference.wav", "False", "1.0"])
    return names, out.getvalue().encode("utf-8")


def test_make_manifest_check(tmp_path: Path, rows: list[dict[str, str]], capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch):
    """``make_manifest.py --no-media --check`` re-derives manifest.csv.gz and classes.csv byte-identically (included
    filter, HEAR's folds and seed, clip ids, smoke rows) and prints the committed ``manifest.upstream`` block. The
    stand-in inputs differ from the pinned ones, so their digests are substituted."""
    mm = F.load_module(HERE / "make_manifest.py")
    names, txt = _standin_inputs(rows)
    members, meta = tmp_path / "VocalImitationSet.members", tmp_path / "vocal_imitations.txt"
    members.write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
    meta.write_bytes(txt)
    argv = ["--no-media", "--metadata", str(meta), "--members", str(members), "--check"]
    with pytest.raises(SystemExit):  # not the pinned member list
        mm.main(argv)
    monkeypatch.setattr(mm, "MEMBERS_SHA256", mm.members_digest(names))
    with pytest.raises(SystemExit):  # not the pinned vocal_imitations.txt
        mm.main(argv)
    import hashlib

    monkeypatch.setattr(mm, "TXT_SHA256", hashlib.sha256(txt).hexdigest())
    capsys.readouterr()
    assert mm.main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    y = F.load_yaml(HERE)
    assert report["manifest"]["sha256"] == y["manifest"]["sha256"] and report["manifest"]["classes_sha256"] == y["manifest"]["classes_sha256"]
    up = {k: v for k, v in y["manifest"]["upstream"].items() if k != "note"}
    up["upstream_files"] = {**up["upstream_files"], "vocal_imitation_set/VocalImitationSet.members": mm.MEMBERS_SHA256,
                            "vocal_imitation_set/VocalImitationSet/vocal_imitations.txt": mm.TXT_SHA256}
    assert report["upstream"] == up
    assert report["derived"]["seed"] == "split_k_folds_retry_2" == mm.FOLD_SEED
    # one included imitation relabelled moves HEAR's folds: --check fails
    bad = txt.decode("utf-8").split("\n")
    first = bad[1].split("\t")
    first[2] = rows[-1]["labels"]
    bad[1] = "\t".join(first)
    meta.write_text("\n".join(bad), encoding="utf-8")
    monkeypatch.setattr(mm, "TXT_SHA256", hashlib.sha256(meta.read_bytes()).hexdigest())
    assert mm.main(argv) == 1


MEDIA_ROOT = F.site_root(HERE, "media_root", needs=("included",))


@pytest.mark.skipif(MEDIA_ROOT is None or not (Path(MEDIA_ROOT) / "VocalImitationSet.members").is_file(),
                    reason="the Vocal Imitation Set wavs and member list are not staged on this machine")
def test_make_manifest_check_staged(capsys: pytest.CaptureFixture):
    """On the staged copy: the pinned member list and vocal_imitations.txt, and the 5 601 wavs' headers."""
    mm = F.load_module(HERE / "make_manifest.py")
    assert mm.main(["--media-root", str(MEDIA_ROOT), "--check", "--workers", "8"]) == 0
    derived = json.loads(capsys.readouterr().out)["derived"]
    assert derived["media_bytes"] == 3375981228 and derived["longer_than_hear_s"] == 8
    assert {int(k): v for k, v in derived["sample_rates"].items()} == RATES
    assert (round(derived["shortest_s"], 2), round(derived["longest_s"], 2)) == (0.6, 11.7)


# ----------------------------------------------------------------------------- make_manifest.py --hear-archive


def _hear_task_files(rows: list[dict[str, str]]) -> dict[str, bytes]:
    """HEAR's fold files as hear-preprocess writes them (``{"<stem>.wav": [label]}``), built from ``rows``."""
    folds: dict[str, dict[str, list[str]]] = {f: {} for f in FOLDS}
    for r in rows:
        folds[r["split"]][Path(_archive_name(r)).name] = [r["labels"]]
    files = {f"{f}.json": json.dumps(v, indent=True).encode() for f, v in folds.items()}
    labels = sorted({r["labels"] for r in rows})
    files["labelvocabulary.csv"] = ("idx,label\n" + "".join(f"{i},{lab}\n" for i, lab in enumerate(labels))).encode()
    files["task_metadata.json"] = json.dumps({"task_name": "vocal_imitation", "version": "v1.1.3", "mode": "full",
                                              "split_mode": "new_split_kfold", "nfolds": 3}).encode()
    return files


def _write_hear_tar(path: Path, files: dict[str, bytes]) -> None:
    import tarfile

    with tarfile.open(path, "w:gz") as tar:
        for name, data in [*files.items(), ("48000/fold00/x.wav", b"RIFF")]:
            info = tarfile.TarInfo(f"tasks/vocal_imitation-v1.1.3-full/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_hear_archive_cross_check(tmp_path: Path, rows: list[dict[str, str]], capsys: pytest.CaptureFixture):
    """``--hear-archive`` passes on fold files that agree with the manifest (a tar.gz or an extracted directory) and
    fails on one clip in another fold, one relabelled clip, or a clip missing from HEAR."""
    mm = F.load_module(HERE / "make_manifest.py")
    files = _hear_task_files(rows)
    tar = tmp_path / "hear-vocal_imitation.tar.gz"
    _write_hear_tar(tar, files)
    assert mm.main(["--hear-archive", str(tar)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["cross_check"]["same_fold_and_label"] == 5601 and out["cross_check"]["hear_per_fold"] == CLIPS
    assert out["cross_check"]["labelvocabulary_order_equals_classes"] is True and out["archive"]["md5"]
    task = tmp_path / "x" / "tasks" / "vocal_imitation-v1.1.3-full"
    task.mkdir(parents=True)
    for n, data in files.items():
        (task / n).write_bytes(data)
    assert mm.main(["--hear-archive", str(tmp_path / "x")]) == 0
    capsys.readouterr()

    def mutated(edit) -> tuple[int, dict]:
        f = {k: json.loads(v) for k, v in files.items() if k.endswith(".json") and k.startswith("fold")}
        edit(f)
        bad = tmp_path / "bad.tar.gz"
        bad.unlink(missing_ok=True)
        _write_hear_tar(bad, {**files, **{k: json.dumps(v).encode() for k, v in f.items()}})
        rc = mm.main(["--hear-archive", str(bad)])
        return rc, json.loads(capsys.readouterr().out)["cross_check"]

    key = next(iter(json.loads(files["fold00.json"])))
    other = rows[-1]["labels"]
    rc, cc = mutated(lambda f: f["fold01.json"].__setitem__(key, f["fold00.json"].pop(key)))
    assert rc == 1 and cc["fold_mismatch"] == 1 and cc["label_mismatch"] == 0
    rc, cc = mutated(lambda f: f["fold00.json"].__setitem__(key, [other]))
    assert rc == 1 and cc["label_mismatch"] == 1 and cc["fold_mismatch"] == 0
    rc, cc = mutated(lambda f: f["fold00.json"].pop(key))
    assert rc == 1 and cc["missing_from_hear"] == 1


def _hear_archive() -> Path | None:
    import os

    env = os.environ.get("YAVIH_VOCAL_IMITATIONS_HEAR_ARCHIVE")
    if env:
        return Path(env)
    if MEDIA_ROOT is not None:
        p = Path(MEDIA_ROOT) / "hear" / "hear2021-vocal_imitation-v1.1.3-full-48000.tar.gz"
        return p if p.is_file() else None
    return None


HEAR_ARCHIVE = _hear_archive()


@pytest.mark.skipif(HEAR_ARCHIVE is None, reason="HEAR's vocal_imitation archive (Zenodo 6332517) not staged on this machine")
def test_hear_archive_staged(capsys: pytest.CaptureFixture):
    """HEAR's published fold files put every clip of the manifest in the same fold with the same label."""
    mm = F.load_module(HERE / "make_manifest.py")
    rc = mm.main(["--hear-archive", str(HEAR_ARCHIVE)])
    out = json.loads(capsys.readouterr().out)
    assert out["problems"] == [] and out["cross_check"]["same_fold_and_label"] == 5601, out["cross_check"]
    assert out["cross_check"]["labelvocabulary_order_equals_classes"] is True
    assert rc == 0


# ----------------------------------------------------------------------------- reader + template on synthetic wavs


def test_reader_smoke_synthetic_raw(isolated: Path):
    """The reader hands over each stored wav byte for byte with its header facts (whatever its rate and length) and
    ``meta == {"facts": {}}``; canaries equal their originals."""
    from yavih import Benchmark

    probe = Benchmark.from_dir(HERE)
    m = probe.manifest("fold02")
    media = isolated / "media"
    specs = [(48000, 2 * 48000 + 37), (44100, 44100), (192000, 3 * 192000), (8000, 8000 // 2), (48000, 561735), (44100, 99)]
    rels = [m.media[i]["audio"] for i in range(len(specs))]
    for i, (sr, n) in enumerate(specs):
        _write_wav(media / rels[i], n, sr, i)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    samples = list(b.reader("fold02", rows=range(0, len(specs)), batch_size=1, canaries=1))
    assert [s.row for s in samples[:len(specs)]] == list(range(len(specs))) and len(samples) == len(specs) + 1
    for s, (sr, n), rel in zip(samples[:len(specs)], specs, rels, strict=True):
        assert set(s.streams) == {"audio"} and s.meta == {"facts": {}} and s.split == "fold02"
        st = s.streams["audio"]
        f = media / rel
        assert st.bytes() == f.read_bytes()
        assert {k: st.info[k] for k in INFO_KEYS} == {
            "duration_s": pytest.approx(n / sr), "sample_rate": sr, "n_samples": n, "channels": 1,
            "container": "wav", "bytes": f.stat().st_size,
        }
    c = samples[len(specs)]
    assert c._canary_of == c.row and c.streams["audio"].bytes() == samples[c.row].streams["audio"].bytes()


def test_reader_to_template_end_to_end(isolated: Path):
    """The template trims or pads every clip to HEAR's 11.26 s at the clip's own rate and reports ``used`` inside the
    media, in native-rate samples."""
    from yavih import Benchmark
    from yavih.bridge import validate_describe

    probe = Benchmark.from_dir(HERE)
    m = probe.manifest("fold00")
    media = isolated / "media"
    specs = [(48000, 30000), (44100, int(11.7 * 44100)), (192000, 192000)]
    for i, (sr, n) in enumerate(specs):
        _write_wav(media / m.media[i]["audio"], n, sr, 10 + i)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    mod = F.load_module(HERE / "bridge_template.py")
    bridge = mod.VocalImitationsBridge(b.view(), {})
    d = bridge.describe()
    validate_describe(d, bridge, b)
    assert d["reading"] == "a" and d["input"]["audio"]["temporal"] == {"rule": "full", "max_s": HEAR_S, "pad_to_s": HEAR_S}
    samples = list(b.reader("fold00", rows=range(0, len(specs))))
    feats, pos, used = F.encode_prepared(bridge, samples)
    assert np.asarray(feats).shape[0] == len(specs) and pos is None
    want = []
    for sr, n in specs:
        full = round(HEAR_S * sr)
        want.append({"samples": [[0, min(n, full)]], "pad": [0, max(0, full - n)]})
    assert [u["audio"] for u in used] == want


# ----------------------------------------------------------------------------- the staged copy


@pytest.mark.skipif(MEDIA_ROOT is None, reason="the Vocal Imitation Set media is not staged on this machine")
def test_reader_smoke_real_media(isolated: Path):
    from yavih import Benchmark

    b = Benchmark.from_dir(HERE, data={"media_root": str(MEDIA_ROOT)})
    samples = list(b.reader("fold01", rows=range(0, 4)))
    for s in samples:
        st = s.streams["audio"]
        assert st.info["sample_rate"] in RATES and st.info["channels"] == 1 and 0.59 < st.info["duration_s"] <= 11.71
        raw = st.bytes()
        assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE" and s.meta == {"facts": {}}
