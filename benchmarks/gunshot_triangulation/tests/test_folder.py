"""Folder tests of the ``gunshot_triangulation`` benchmark (run: ``python -m pytest "$(yavih bench path gunshot_triangulation)/tests" -q -p no:cacheprovider``).

Three groups:

* yaml / manifest / classes facts, the copied HEAR scorer against the core's fold accuracy, and the copied HEAR
  segmentation and fold derivation (``hear_split.py``) on hand-checked and synthetic inputs: run anywhere;
* ``make_manifest.py --check`` from a stand-in of HEAR's archive rebuilt from the committed manifest, the reader and
  the bridge template on synthetic wavs: run anywhere (soundfile for the wavs);
* checks against the staged copy (the real re-derivation, the clips' samples, the reader on real clips): skip when it
  is absent.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from yavih.testing import folder as F

HERE = F.folder_of(__file__)
_isolated_yavih_home = F.isolated_yavih_home
spec, rows, classes = F.spec, F.rows, F.classes

FOLDS = ["fold00", "fold01", "fold02", "fold03", "fold04", "fold05", "fold06"]
CLIPS = {"fold00": 12, "fold01": 12, "fold02": 12, "fold03": 12, "fold04": 16, "fold05": 12, "fold06": 12}
FOLD_FIREARM = {"fold00": "fid3", "fold01": "fid2", "fold02": "fid5", "fold03": "fid4", "fold04": "fid1",
                "fold05": "fid7", "fold06": "fid6"}
LABELS = ["mic1", "mic2", "mic3", "mic4"]
NATIVE_SR = 48000
N_SAMPLES = 72000
INFO_KEYS = ["duration_s", "sample_rate", "n_samples", "channels", "container", "bytes"]


@pytest.fixture()
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No site config, no site census, no media-root override."""
    monkeypatch.setenv("YAVIH_CONFIG", str(tmp_path / "_no_such_config.toml"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("YAVIH_HOME", str(tmp_path / "yavih_home"))
    monkeypatch.delenv("YAVIH_DATA__GUNSHOT_TRIANGULATION__MEDIA_ROOT", raising=False)
    return tmp_path


def _write_wav(path: Path, n_frames: int, seed: int) -> None:
    sf = pytest.importorskip("soundfile")
    pcm = (np.random.default_rng(seed).uniform(-0.5, 0.5, n_frames) * 32767).astype(np.int16)
    sf.write(path, pcm, NATIVE_SR, subtype="PCM_16")


def _eval():
    return F.load_module(HERE / "eval.py")


def _hs():
    return F.load_module(HERE / "hear_split.py")


# ----------------------------------------------------------------------------- yaml + files


def test_sha256_matches(spec: dict):
    F.assert_manifest_hashes(HERE, spec)


def test_manifest_schema_and_names(rows: list[dict[str, str]]):
    assert list(rows[0]) == ["clip_id", "labels", "split", "rel_path", "firearm_id", "shot", "source_file", "source_start", "smoke"]
    ids = [r["clip_id"] for r in rows]
    assert len(set(ids)) == len(ids) == 88
    name_re = re.compile(r"^mic([1-4])_shot([0-9]|1[0-9]|2[01])_fid([1-7])$")
    recordings = {"mic1": "mic1raw.wav", "mic2": "mic2raw16b.wav", "mic3": "mic3raw.wav", "mic4": "mic4raw.wav"}
    for i, r in enumerate(rows):
        m = name_re.match(r["clip_id"])
        assert m and r["labels"] == f"mic{m.group(1)}" and r["shot"] == m.group(2) and r["firearm_id"] == f"fid{m.group(3)}"
        assert (int(r["shot"]), int(m.group(1)) - 1) == divmod(i, 4)  # HEAR's writing order: shot by shot, mics 1..4
        assert r["rel_path"] == f"clips/{r['clip_id']}.wav" and r["source_file"] == recordings[r["labels"]]
    # the readme's firearm table: 4 shots of firearm 1, then 3 of each of firearms 2..7
    assert Counter(r["firearm_id"] for r in rows if r["labels"] == "mic1") == {"fid1": 4, **{f"fid{k}": 3 for k in range(2, 8)}}


def test_source_start_is_hear_cut(rows: list[dict[str, str]]):
    """``source_start = micoffsets[m] - 48000 + onset - 6000``: the four microphones of a shot share the onset."""
    hs = _hs()
    for r in rows:
        m, s = int(r["labels"][3:]) - 1, int(r["shot"])
        assert int(r["source_start"]) == hs.micoffsets[m] - 48000 + hs.SHOT_ONSETS[s] - 6000
    assert len(hs.SHOT_ONSETS) == 22 and bool(np.all(np.diff(hs.SHOT_ONSETS) > 25001))


def test_splits_assigned_once(spec: dict, rows: list[dict[str, str]]):
    s = spec["splits"]
    assert F.assert_splits_assigned_once(spec, rows) == CLIPS == spec["budget"]["clips"]
    assert s["folds"] == FOLDS and s["train"] == [] and s["eval"] == [] and s["unused"] == []


def test_classes_are_hear_vocabulary(classes: list[dict[str, str]], rows: list[dict[str, str]]):
    assert [c["name"] for c in classes] == LABELS and [int(c["index"]) for c in classes] == list(range(4))
    assert dict(Counter(r["labels"] for r in rows)) == {lab: 22 for lab in LABELS}
    for f in FOLDS:  # every fold holds every microphone equally often (so the train-majority floor is 0.25)
        assert len(set(Counter(r["labels"] for r in rows if r["split"] == f).values())) == 1
        assert {r["labels"] for r in rows if r["split"] == f} == set(LABELS)


def test_folds_leave_one_firearm_out(spec: dict, rows: list[dict[str, str]]):
    """HEAR's split key is the firearm: each fold is one firearm, and a shot's four clips share it."""
    assert {f: {r["firearm_id"] for r in rows if r["split"] == f} for f in FOLDS} == {f: {g} for f, g in FOLD_FIREARM.items()}
    assert spec["protocol"]["holdout_groups"] == ["firearm_id"]


def test_smoke_rows(rows: list[dict[str, str]]):
    """The first clip of each microphone in each fold (yavih.freeze.smoke_marks): the fold's first shot, 4 per fold."""
    from yavih.freeze import smoke_marks

    assert [r["smoke"] for r in rows] == smoke_marks([r["split"] for r in rows], [[r["labels"]] for r in rows])
    for f in FOLDS:
        marked = [r for r in rows if r["split"] == f and r["smoke"] == "1"]
        assert sorted(r["labels"] for r in marked) == LABELS and len({r["shot"] for r in marked}) == 1


def test_curation_sums(spec: dict, rows: list[dict[str, str]]):
    up = spec["manifest"]["upstream"]
    cur = up["curation"]
    assert sum(v["listed"] for v in cur["per_split"].values()) + sum(cur["excluded"].values()) == cur["total_upstream"] == up["rows"] == 88
    counts = Counter(r["split"] for r in rows)
    assert sorted(cur["per_split"]) == FOLDS
    for s, v in cur["per_split"].items():
        assert v["listed"] == counts[s] and v["staged"] == v["listed"] - v["missing"]
    assert cur["excluded"] == {} and cur["leakage_audit"]["excluded"] == 0 and cur["short_clips"] == 0
    assert spec["protocol"]["train_draw"] is None and spec["protocol"]["clip_seconds"] == 1.5
    mm = F.load_module(HERE / "make_manifest.py")
    src = spec["source"]["sha256"]
    assert up["sha256"] == src[mm.HEAR_ARCHIVE_NAME] == mm.HEAR_ARCHIVE_SHA256
    assert all(src[n] == s for n, s in mm.RAW_SHA256.items())
    seg = F.load_module(HERE / "prepare" / "02_segment.py")
    assert {f"{k}.wav": v for k, v in seg.RAW_SHA256.items()} == mm.RAW_SHA256
    assert src["clips.pcm.sha256"] == seg.CLIPS_PCM_SHA256


def test_metric_names_resolve(spec: dict):
    """Every listed metric is the folder's or a core metric of the scorer's families (itself and ``clf``):
    ``yavih.testing.folder``'s ``assert_metric_names_resolve`` checks the scorer's own name only."""
    from yavih.metrics.registry import REGISTRY, allows

    ev = _eval()
    families = ev.SCORER.families()
    assert families == {"gunshot_triangulation", "clf"}
    m = spec["metrics"]
    for name in [*m["list"], *m["floors"], *m["controls"]]:
        assert name in ev.METRICS or (name in REGISTRY and allows(REGISTRY[name], families)), name
    assert spec["scorer"] == "gunshot_triangulation" and m["headline"] == "top1_acc_mean"
    assert m["list"] == ["top1_acc_mean", "top1_acc_std", "top1_acc_per_fold", "n_folds", "n_eval"]
    assert m["floors"] == ["top1_acc_floor"] and m["controls"] == []
    assert m["ci"] == {"top1_acc_mean": "pooled_binomial"} and m["chance"] == {"top1_acc_mean": 0.25}
    assert m["aggregation"] == {"over": "folds", "report": ["mean", "pstd", "per_fold"]}


def test_scorer_is_clf_with_hear_schedule(spec: dict):
    """The folder's scorer is the core ``clf`` driver with hear-eval-kit's PARAM_GRID schedule (500 epochs,
    patience 60 epochs (HEAR's 20 validation checks, one every third epoch), batch 1024: one full-batch step per
    epoch) at yavih's lr 1e-4 without a grid."""
    import yavih.readouts.clf

    sc = _eval().SCORER
    assert sc.train == dict(lr=1e-4, lr_grid=(), weight_decay=1e-4, max_epochs=500, batch_size=1024, patience=60, warmup_fraction=0.0)
    assert sc.driver() is yavih.readouts.clf.run_clf
    assert sc.family == "clf"
    assert list(spec["budget"]["probe_minutes_ref"]) == ["gunshot_triangulation"]


def test_yaml_identity(spec: dict):
    ic = spec["input_contract"]
    assert {k: v["kind"] for k, v in spec["fields"].items()} == {"audio": "audio"}
    assert set(ic["handed_over"]) == set(ic["info"]) == {"audio"} and ic["info"]["audio"] == INFO_KEYS
    assert ic["facts"] == [] and ic["materialize"] is None and spec["external"] == []
    assert spec["protocol_version"] == 1 == spec["changelog"][-1]["version"] and len(spec["changelog"]) == 1


def test_prepare_scripts_present():
    names = sorted(p.name for p in (HERE / "prepare").iterdir() if p.is_file())
    assert names == ["01_download.sh", "02_segment.py", "03_make_manifest.sh"]


# ----------------------------------------------------------------------------- the copied HEAR scorer


def _fold_population(seed: int, sizes=(12, 12, 12, 12, 16, 12, 12), c: int = 4):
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
        assert len(per_fold) == 7
        assert per_fold == pytest.approx(core.acc_per_fold(o, t, {}, meta), abs=1e-12)
        assert ev.top1_acc_mean(o, t, {}, meta) == pytest.approx(core.acc_mean(o, t, {}, meta), abs=1e-12)
        assert ev.top1_acc_std(o, t, {}, meta) == pytest.approx(float(np.std(per_fold, ddof=1)), abs=1e-12)
        assert ev.top1_correct(o, t, {}, meta).mean() == pytest.approx(core.acc(o, t, {}, meta), abs=1e-12)


def test_hear_floor_takes_class_indices():
    """The floor hands constant class indices; with every microphone equally frequent per fold it scores 0.25."""
    ev = _eval()
    o, t, meta = _fold_population(7)
    floor = np.concatenate([np.full(len(f["targets"]), 2, dtype=np.int64) for f in meta["folds"].values()])
    expected = np.mean([np.mean(np.asarray(f["targets"]) == 2) for f in meta["folds"].values()])
    assert ev.top1_acc_floor(floor, t, {}, meta) == pytest.approx(expected)
    balanced = {f"fold{k:02d}": {"targets": np.tile(np.arange(4), n // 4)} for k, n in enumerate((12, 12, 12, 12, 16, 12, 12))}
    tb = np.concatenate([v["targets"] for v in balanced.values()])
    assert ev.top1_acc_floor(np.zeros(88, dtype=np.int64), tb, {}, {"folds": balanced, "num_classes": 4}) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        ev.top1_acc_mean(o[:-1], t[:-1], {}, meta)  # pooled rows must equal the folds' rows


def test_empty_fold_is_an_empty_group():
    from yavih.metrics import EmptyGroup

    ev = _eval()
    meta = {"folds": {"fold00": {"targets": np.array([0, 1])}, "fold01": {"targets": np.array([], dtype=np.int64)}}, "num_classes": 4}
    with pytest.raises(EmptyGroup):
        ev.top1_acc_mean(np.eye(4, dtype=np.float32)[[0, 1]], np.array([0, 1]), {}, meta)


def test_hear_top1_hand_checked():
    hs = F.load_module(HERE / "hear_score.py")
    pred = np.array([[0.1, 0.9], [0.8, 0.2], [0.5, 0.5]])
    onehot = np.array([[0, 1], [0, 1], [1, 0]])
    assert hs.Top1Accuracy(label_to_idx={})(pred, onehot) == pytest.approx(2 / 3)  # a tie is argmax's first index
    agg = hs.aggregate_test_results({"fold00": {"top1_acc": 0.5}, "fold01": {"top1_acc": 0.7}})
    assert agg == {"top1_acc_mean": pytest.approx(0.6), "top1_acc_std": pytest.approx(0.1414213562)}


# ----------------------------------------------------------------------------- the copied HEAR segmentation and folds


def test_split_k_folds_is_hears_firearm_folds():
    """The seven sorted firearm ids, shuffled with random.Random("split_k_folds") and split into seven: one each."""
    import random

    hs = _hs()
    pairs = [(f"fid{k}", lab) for k in range(1, 8) for lab in LABELS]
    folds = hs.split_k_folds(pairs, k_folds=7)
    shuffled = [f"fid{k}" for k in range(1, 8)]
    random.Random("split_k_folds").shuffle(shuffled)
    assert folds == {fid: f"fold{j:02d}" for j, fid in enumerate(shuffled)}
    assert {v: k for k, v in folds.items()} == FOLD_FIREARM
    assert hs.generic_task_config["nfolds"] == 7 and hs.generic_task_config["sample_duration"] == 1.5


def test_names_labels_and_firearms():
    hs = _hs()
    assert hs.shot_firearm_ids == [1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7]
    stems = hs.clip_stems()
    assert len(stems) == 88 and stems[:5] == ["mic1_shot0_fid1", "mic2_shot0_fid1", "mic3_shot0_fid1", "mic4_shot0_fid1", "mic1_shot1_fid1"]
    assert hs.label_of("mic3_shot12_fid4.wav") == "mic3" and hs.firearm_of("mic3_shot12_fid4.wav") == "fid4"
    assert hs.relpath_to_unique_filestem("48000/fold03/mic3_shot12_fid4.wav") == "mic3_shot12_fid4"


def test_find_shots_hand_checked():
    """|x| >= 0.8 starts a shot; the next one can start only after the hold-off (i - start > min, then one more
    sample); at most num_shots."""
    hs = _hs()
    x = np.zeros(60, dtype=np.float32)
    x[[3, 5, 13, 14, 15, 40, 51, 52]] = [0.8, 0.9, -0.85, 0.95, 0.81, 0.9, 0.9, -0.9]
    # 5, 13 inside the hold-off of 3; at 14 = 3 + 10 + 1 the shot ends after that sample's own test, so 15 starts one;
    # 51 is the end of 40's hold-off, 52 starts the next
    assert hs.find_shots(x, 10, 22) == [3, 15, 40, 52]
    assert hs.find_shots(x, 10, 2) == [3, 15]
    assert hs.find_shots(np.full(5, 0.79, dtype=np.float32), 1, 22) == []
    assert hs.as_librosa_float(np.array([26214, 26215, -32768], dtype=np.int16)).tolist() == pytest.approx([0.79998779, 0.80001831, -1.0])


def test_cut_clips_on_synthetic_recordings(monkeypatch: pytest.MonkeyPatch):
    """Onsets come from microphone 1 alone; every microphone is cut at the same aligned position, 1/8 s before the
    onset, for 1.5 s, from its own offset; the clips are the recordings' own int16 samples in HEAR's order."""
    hs = _hs()
    offsets = [48000 + 7, 48000 + 1000, 48000 + 3, 48000 + 50]
    monkeypatch.setattr(hs, "micoffsets", offsets)
    rng = np.random.default_rng(0)
    onsets = [10000 + 30000 * j for j in range(22)]
    n_aligned = onsets[-1] + 80000
    recs = []
    for m in range(4):
        r = rng.integers(-2000, 2000, offsets[m] - 48000 + n_aligned).astype(np.int16)
        if m == 0:
            for o in onsets:
                r[offsets[0] - 48000 + o] = 30000          # 0.9155 >= 0.8
                r[offsets[0] - 48000 + o + 500] = -31000   # inside the hold-off: ignored
        else:
            r[offsets[m] - 48000 + 5] = 32000              # loud on another microphone only: never an onset
        recs.append(r)
    found, clips = hs.cut_clips(recs)
    assert found == onsets and list(clips) == hs.clip_stems()
    for stem, c in clips.items():
        m, s = int(stem[3]) - 1, int(stem.split("_")[1][4:])
        lo = offsets[m] - 48000 + onsets[s] - 6000
        assert c.dtype == np.int16 and c.shape == (N_SAMPLES,) and np.array_equal(c, recs[m][lo:lo + N_SAMPLES])
        assert hs.clip_start(stem, onsets) == lo


def test_derive_matches_manifest(rows: list[dict[str, str]]):
    """The committed folds are hear_split.derive over the 88 stems (in any order)."""
    hs = _hs()
    derived = hs.derive([r["clip_id"] for r in rows][::-1])
    got = {d["stem"]: (d["fold"], d["label"], d["firearm_id"], d["shot"]) for d in derived}
    assert all(got[r["clip_id"]] == (r["split"], r["labels"], r["firearm_id"], r["shot"]) for r in rows)


# ----------------------------------------------------------------------------- make_manifest.py --check


def _hear_task_files(rows: list[dict[str, str]]) -> dict[str, bytes]:
    """HEAR's task files as hear-preprocess writes them (``{"<stem>.wav": [label]}``), built from ``rows``."""
    folds: dict[str, dict[str, list[str]]] = {f: {} for f in FOLDS}
    for r in rows:
        folds[r["split"]][f"{r['clip_id']}.wav"] = [r["labels"]]
    files = {f"{f}.json": json.dumps(v, indent=True).encode() for f, v in folds.items()}
    files["labelvocabulary.csv"] = ("idx,label\n" + "".join(f"{i},{lab}\n" for i, lab in enumerate(LABELS))).encode()
    files["task_metadata.json"] = json.dumps({
        "task_name": "gunshot_triangulation", "version": "v1.0", "embedding_type": "scene", "prediction_type": "multiclass",
        "split_mode": "new_split_kfold", "nfolds": 7, "sample_duration": 1.5, "mode": "full"}).encode()
    return files


def _write_hear_tar(path: Path, files: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in [*files.items(), ("48000/fold00/x.wav", b"RIFF")]:
            info = tarfile.TarInfo(f"tasks/gunshot_triangulation-v1.0-full/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def _pin(monkeypatch: pytest.MonkeyPatch, mm, tar: Path, files: dict[str, bytes]) -> None:
    monkeypatch.setattr(mm, "HEAR_ARCHIVE_SHA256", hashlib.sha256(tar.read_bytes()).hexdigest())
    monkeypatch.setattr(mm, "HEAR_TASK_SHA256", {n: hashlib.sha256(d).hexdigest() for n, d in files.items()})


def test_make_manifest_check(tmp_path: Path, rows: list[dict[str, str]], capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch):
    """``make_manifest.py --no-media --check`` re-derives manifest.csv.gz and classes.csv byte-identically from HEAR's
    fold files (a stand-in archive rebuilt from the committed manifest, its digests substituted for the pinned ones)
    and prints the committed ``manifest.upstream`` block; a clip moved to another fold, a relabelled clip or a
    missing clip is refused."""
    mm = F.load_module(HERE / "make_manifest.py")
    files = _hear_task_files(rows)
    tar = tmp_path / mm.HEAR_ARCHIVE_NAME
    _write_hear_tar(tar, files)
    with pytest.raises(SystemExit):  # not the pinned upstream file
        mm.main(["--no-media", "--metadata", str(tar), "--check"])
    pinned_archive, pinned_files = mm.HEAR_ARCHIVE_SHA256, dict(mm.HEAR_TASK_SHA256)
    _pin(monkeypatch, mm, tar, files)
    capsys.readouterr()
    assert mm.main(["--no-media", "--metadata", str(tar), "--check"]) == 0
    report = json.loads(capsys.readouterr().out)
    y = F.load_yaml(HERE)
    assert report["manifest"]["sha256"] == y["manifest"]["sha256"] and report["manifest"]["classes_sha256"] == y["manifest"]["classes_sha256"]
    assert report["derived"]["fold_firearm"] == FOLD_FIREARM
    up = {k: v for k, v in y["manifest"]["upstream"].items() if k != "note"}
    sub = {"sha256": pinned_archive, **{f"hear2021/gunshot_triangulation-v1.0-full/{n}": s for n, s in pinned_files.items()},
           f"zenodo/6332517/{mm.HEAR_ARCHIVE_NAME}": pinned_archive}
    got = dict(report["upstream"])
    got["sha256"] = sub["sha256"]
    got["upstream_files"] = {k: sub.get(k, v) for k, v in got["upstream_files"].items()}
    assert got == up
    # an extracted copy of the task directory works too
    task = tmp_path / "x" / "tasks" / "gunshot_triangulation-v1.0-full"
    task.mkdir(parents=True)
    for n, data in files.items():
        (task / n).write_bytes(data)
    assert mm.main(["--no-media", "--metadata", str(tmp_path / "x"), "--check"]) == 0
    capsys.readouterr()

    def mutated(edit) -> None:
        f = {k: json.loads(v) for k, v in files.items() if k.startswith("fold")}
        edit(f)
        bad_files = {**files, **{k: json.dumps(v).encode() for k, v in f.items()}}
        bad = tmp_path / "bad" / mm.HEAR_ARCHIVE_NAME
        bad.parent.mkdir(exist_ok=True)
        bad.unlink(missing_ok=True)
        _write_hear_tar(bad, bad_files)
        _pin(monkeypatch, mm, bad, bad_files)
        with pytest.raises(SystemExit):
            mm.main(["--no-media", "--metadata", str(bad), "--check"])

    key = next(iter(json.loads(files["fold00.json"])))
    mutated(lambda f: f["fold01.json"].__setitem__(key, f["fold00.json"].pop(key)))   # another fold
    mutated(lambda f: f["fold00.json"].__setitem__(key, ["mic2" if f["fold00.json"][key] != ["mic2"] else "mic3"]))
    mutated(lambda f: f["fold00.json"].pop(key))                                       # missing


# ----------------------------------------------------------------------------- reader + template on synthetic wavs


def test_reader_smoke_synthetic_raw(isolated: Path):
    """The reader hands over each stored clip byte for byte with its header facts and ``meta == {"facts": {}}``;
    canaries equal their originals."""
    from yavih import Benchmark

    probe = Benchmark.from_dir(HERE)
    m = probe.manifest("fold04")
    media = isolated / "media"
    (media / "clips").mkdir(parents=True)
    lengths = [N_SAMPLES] * 5 + [N_SAMPLES - 37]  # one short file is handed over as stored
    for i, n in enumerate(lengths):
        _write_wav(media / "clips" / f"{m.clip_id[i]}.wav", n, i)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    samples = list(b.reader("fold04", rows=range(0, 6), batch_size=1, canaries=1))
    assert [s.row for s in samples[:6]] == list(range(6)) and len(samples) == 7
    for s, n in zip(samples[:6], lengths, strict=True):
        assert set(s.streams) == {"audio"} and s.meta == {"facts": {}} and s.split == "fold04"
        st = s.streams["audio"]
        f = media / "clips" / f"{s.clip_id}.wav"
        assert st.bytes() == f.read_bytes()
        assert {k: st.info[k] for k in INFO_KEYS} == {
            "duration_s": pytest.approx(n / NATIVE_SR), "sample_rate": NATIVE_SR, "n_samples": n, "channels": 1,
            "container": "wav", "bytes": f.stat().st_size,
        }
    c = samples[6]
    assert c._canary_of == c.row and c.streams["audio"].bytes() == samples[c.row].streams["audio"].bytes()


def test_reader_to_template_end_to_end(isolated: Path):
    """The template reads HEAR's 1.5 s (the whole clip) and reports ``used`` inside the media."""
    from yavih import Benchmark
    from yavih.bridge import validate_describe

    probe = Benchmark.from_dir(HERE)
    m = probe.manifest("fold00")
    media = isolated / "media"
    (media / "clips").mkdir(parents=True)
    for i in range(2):
        _write_wav(media / "clips" / f"{m.clip_id[i]}.wav", N_SAMPLES, 10 + i)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    mod = F.load_module(HERE / "bridge_template.py")
    bridge = mod.GunshotTriangulationBridge(b.view(), {})
    d = bridge.describe()
    validate_describe(d, bridge, b)
    assert d["reading"] == "a" and d["input"]["audio"]["temporal"] == {"rule": "full", "max_s": 1.5, "pad_to_s": 1.5}
    samples = list(b.reader("fold00", rows=range(0, 2)))
    feats, pos, used = F.encode_prepared(bridge, samples)
    assert np.asarray(feats).shape[0] == 2 and pos is None
    assert [u["audio"] for u in used] == [{"samples": [[0, N_SAMPLES]], "pad": [0, 0]}] * 2


# ----------------------------------------------------------------------------- the staged copy

MEDIA_ROOT = F.site_root(HERE, "media_root", needs=("clips", "hear"))


@pytest.mark.skipif(MEDIA_ROOT is None, reason="Gunshot Triangulation not staged on this machine")
def test_make_manifest_check_staged(capsys: pytest.CaptureFixture):
    """On the staged copy: HEAR's pinned archive, every clip present with the 1.5 s 48 kHz mono header."""
    mm = F.load_module(HERE / "make_manifest.py")
    assert mm.main(["--media-root", str(MEDIA_ROOT), "--check"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["derived"]["fold_firearm"] == FOLD_FIREARM


@pytest.mark.skipif(MEDIA_ROOT is None, reason="Gunshot Triangulation not staged on this machine")
def test_staged_clips_are_the_pinned_samples(rows: list[dict[str, str]]):
    """The staged clips' samples, in manifest order, have the digest prepare/02_segment.py pins."""
    sf = pytest.importorskip("soundfile")
    seg = F.load_module(HERE / "prepare" / "02_segment.py")
    clips = {r["clip_id"]: sf.read(str(Path(MEDIA_ROOT) / r["rel_path"]), dtype="int16")[0] for r in rows}
    assert seg.pcm_digest([r["clip_id"] for r in rows], clips) == seg.CLIPS_PCM_SHA256


@pytest.mark.skipif(MEDIA_ROOT is None, reason="Gunshot Triangulation not staged on this machine")
def test_reader_smoke_real_media(isolated: Path):
    from yavih import Benchmark

    b = Benchmark.from_dir(HERE, data={"media_root": str(MEDIA_ROOT)})
    samples = list(b.reader("fold01", rows=range(0, 4)))
    for s in samples:
        st = s.streams["audio"]
        assert st.info["sample_rate"] == NATIVE_SR and st.info["channels"] == 1 and st.info["n_samples"] == N_SAMPLES
        raw = st.bytes()
        assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE" and s.meta == {"facts": {}}
