"""Folder tests of the ``voxlingua107`` benchmark (run: ``python -m pytest "$(yavih bench path voxlingua107)/tests" -q -p no:cacheprovider``).

Three groups:

* yaml / manifest / classes facts, the copied HEAR scorer against the core's fold accuracy, and the copied
  hear-preprocess task derivation (``hear_split.py``) on hand-checked inputs: run anywhere;
* ``make_manifest.py --check`` from a stand-in member list of ``dev.zip`` rebuilt from the committed manifest,
  ``--hear-archive`` on fold files built from it, the reader and the bridge template on synthetic wavs: run anywhere
  (soundfile for the wavs);
* checks against the staged copy (the pinned ``dev.zip``, the re-derivation with the wav headers, the reader on real
  wavs, HEAR's archive): skip when it is absent.
"""

from __future__ import annotations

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

FOLDS = ["fold00", "fold01", "fold02", "fold03", "fold04"]
CLIPS = {"fold00": 195, "fold01": 195, "fold02": 194, "fold03": 194, "fold04": 194}
LABELS = ["ar", "da", "et", "fa", "fi", "fr", "hy", "lv", "nl", "sv"]
PER_CLASS = {"ar": 100, "da": 99, "et": 85, "fa": 100, "fi": 93, "fr": 100, "hy": 100, "lv": 95, "nl": 100, "sv": 100}
# the 23 other dev languages and their clip counts (dev.zip), which the top-10 cut leaves out
OTHER_LANGUAGES = {"de": 82, "en": 80, "tr": 72, "es": 55, "ur": 52, "it": 49, "ja": 42, "az": 34, "ru": 29, "is": 26,
                   "no": 24, "zh": 23, "uk": 17, "lt": 13, "sl": 9, "sr": 7, "el": 5, "hr": 4, "hu": 4, "mk": 4,
                   "nn": 3, "pl": 2, "pt": 1}
NATIVE_SR = 16000
INFO_KEYS = ["duration_s", "sample_rate", "n_samples", "channels", "container", "bytes"]
STEM_RE = re.compile(r"^([A-Za-z0-9_-]{11})__U__S\d+---\d{4}\.\d{3}-\d{4}\.\d{3}$")


@pytest.fixture()
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No site config, no site census, no media-root override."""
    monkeypatch.setenv("YAVIH_CONFIG", str(tmp_path / "_no_such_config.toml"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("YAVIH_HOME", str(tmp_path / "yavih_home"))
    monkeypatch.delenv("YAVIH_DATA__VOXLINGUA107__MEDIA_ROOT", raising=False)
    return tmp_path


def _write_wav(path: Path, n_frames: int, seed: int) -> None:
    sf = pytest.importorskip("soundfile")
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.random.default_rng(seed).uniform(-0.5, 0.5, n_frames) * 32767).astype(np.int16)
    sf.write(path, pcm, NATIVE_SR, subtype="PCM_16")


def _hear_split():
    return F.load_module(HERE / "hear_split.py")


def _eval():
    return F.load_module(HERE / "eval.py")


# ----------------------------------------------------------------------------- yaml + files


def test_sha256_matches(spec: dict):
    F.assert_manifest_hashes(HERE, spec)


def test_manifest_schema_and_names(rows: list[dict[str, str]]):
    assert list(rows[0]) == ["clip_id", "labels", "split", "rel_path", "video_id", "smoke"]
    ids = [r["clip_id"] for r in rows]
    assert len(set(ids)) == len(ids) == 972
    for r in rows:
        m = STEM_RE.match(r["clip_id"])
        assert m and m.group(1) == r["video_id"], r["clip_id"]
        assert r["rel_path"] == f"dev/{r['labels']}/{r['clip_id']}.wav"
    assert [r["rel_path"] for r in rows] == sorted(r["rel_path"] for r in rows)  # dev.zip's order: sorted by path
    videos: dict[str, set[str]] = {}
    for r in rows:
        videos.setdefault(r["video_id"], set()).add(r["labels"])
    assert len(videos) == 758 and all(len(v) == 1 for v in videos.values())  # a video has one language


def test_splits_assigned_once(spec: dict, rows: list[dict[str, str]]):
    s = spec["splits"]
    assert F.assert_splits_assigned_once(spec, rows) == CLIPS == spec["budget"]["clips"]
    assert s["folds"] == FOLDS and s["train"] == [] and s["eval"] == [] and s["unused"] == []


def test_classes_and_balance(classes: list[dict[str, str]], rows: list[dict[str, str]]):
    assert [c["name"] for c in classes] == LABELS == sorted({r["labels"] for r in rows})  # HEAR's labelvocabulary order
    assert [int(c["index"]) for c in classes] == list(range(10))
    assert dict(Counter(r["labels"] for r in rows)) == PER_CLASS
    for f in FOLDS:  # HEAR's split_k_folds keeps every label in every fold
        assert {r["labels"] for r in rows if r["split"] == f} == set(LABELS)


def test_smoke_rows(rows: list[dict[str, str]]):
    """Per fold: the first clip of each of four languages in manifest order (``smoke_marks``) and, where none of those
    is longer than HEAR's 18.64 s, the fold's first clip that is (a clip that fills the template's padded input, so
    that no token position is zero padding in every smoke clip of the fold: ``E_DEAD_ROWS``)."""

    def seconds(r: dict[str, str]) -> float:
        start, end = r["clip_id"].rsplit("---", 1)[1].split("-")
        return float(end) - float(start)

    smoke = [r for r in rows if r["smoke"]]
    assert {r["smoke"] for r in rows} == {"", "1"}
    assert dict(Counter(r["split"] for r in smoke)) == {"fold00": 5, "fold01": 5, "fold02": 4, "fold03": 5, "fold04": 5}
    for f in FOLDS:
        fold = [r for r in rows if r["split"] == f]
        first: dict[str, str] = {}
        for r in fold:
            first.setdefault(r["labels"], r["clip_id"])
        want = {first[lab] for lab in ("ar", "da", "et", "fa")}
        if not any(seconds(r) > 18.64 for r in fold if r["clip_id"] in want):
            want.add(next(r["clip_id"] for r in fold if seconds(r) > 18.64))
        marked = [r for r in smoke if r["split"] == f]
        assert {r["clip_id"] for r in marked} == want
        assert any(seconds(r) > 18.64 for r in marked)
        assert len({r["labels"] for r in marked}) >= 2


def test_video_leakage_is_recorded(spec: dict, rows: list[dict[str, str]]):
    folds_of: dict[str, set[str]] = {}
    for r in rows:
        folds_of.setdefault(r["video_id"], set()).add(r["split"])
    multi = sum(len(v) > 1 for v in folds_of.values())
    assert multi == 131  # HEAR draws its folds over files, not videos
    assert f"{multi} of {len(folds_of)} videos" in spec["manifest"]["upstream"]["curation"]["leakage_audit"]["against"]


def test_curation_sums(spec: dict, rows: list[dict[str, str]]):
    up = spec["manifest"]["upstream"]
    cur = up["curation"]
    assert sum(v["listed"] for v in cur["per_split"].values()) + sum(cur["excluded"].values()) == cur["total_upstream"] == up["rows"] == 1609
    assert sum(OTHER_LANGUAGES.values()) == 637 == list(cur["excluded"].values())[0]
    counts = Counter(r["split"] for r in rows)
    assert sorted(cur["per_split"]) == FOLDS
    for s, v in cur["per_split"].items():
        assert v["listed"] == counts[s] and v["staged"] == v["listed"] - v["missing"]
    assert cur["leakage_audit"]["excluded"] == 0
    assert spec["protocol"]["train_draw"] is None and spec["protocol"]["clip_seconds"] is None
    mm = F.load_module(HERE / "make_manifest.py")
    assert up["sha256"] == spec["source"]["sha256"]["dev.zip"] == mm.DEV_ZIP_SHA256
    assert up["upstream_files"]["voxlingua107/dev.zip"] == mm.DEV_ZIP_SHA256
    assert up["upstream_files"]["voxlingua107/dev.zip.members"] == spec["source"]["sha256"]["dev.zip.members"] == mm.MEMBERS_SHA256
    assert {k: v for k, v in up["upstream_files"].items() if not k.startswith("voxlingua107/")} == mm.HEAR_UPSTREAM_FILES
    assert spec["source"]["bytes"] == mm.DEV_ZIP_BYTES


def test_metric_names_resolve(spec: dict):
    F.assert_metric_names_resolve(HERE, spec)
    m = spec["metrics"]
    assert spec["scorer"] == "clf" and m["headline"] == "top1_acc_mean"
    assert m["list"] == ["top1_acc_mean", "top1_acc_std", "top1_acc_per_fold", "n_folds", "n_eval"]
    assert m["floors"] == ["top1_acc_floor"] and m["controls"] == []
    assert m["ci"] == {"top1_acc_mean": "pooled_binomial"} and m["chance"] == {"top1_acc_mean": 0.1}
    assert m["aggregation"] == {"over": "folds", "report": ["mean", "pstd", "per_fold"]}


def test_floor_value_in_notes(spec: dict, rows: list[dict[str, str]]):
    """The floor the notes quote: each fold's train-majority language (ties to the lowest index) on its rows."""
    idx = {c: i for i, c in enumerate(LABELS)}
    accs = []
    for f in FOLDS:
        train = np.array([idx[r["labels"]] for r in rows if r["split"] != f])
        held = np.array([idx[r["labels"]] for r in rows if r["split"] == f])
        accs.append(float(np.mean(held == np.bincount(train, minlength=10).argmax())))
    assert round(float(np.mean(accs)), 3) == 0.083
    assert any("is 0.083 on the full set" in n for n in spec["metrics"]["notes"])


def test_yaml_identity(spec: dict):
    ic = spec["input_contract"]
    assert {k: v["kind"] for k, v in spec["fields"].items()} == {"audio": "audio"}
    assert set(ic["handed_over"]) == set(ic["info"]) == {"audio"} and ic["info"]["audio"] == INFO_KEYS
    assert ic["facts"] == [] and ic["materialize"] is None and spec["external"] == []
    assert spec["protocol_version"] == 1 == spec["changelog"][-1]["version"] and len(spec["changelog"]) == 1


def test_prepare_scripts_present():
    names = sorted(p.name for p in (HERE / "prepare").iterdir() if p.is_file())
    assert names == ["01_download.sh", "02_verify.sh", "03_make_manifest.sh"]
    mm = F.load_module(HERE / "make_manifest.py")
    step1 = (HERE / "prepare" / "01_download.sh").read_text(encoding="utf-8")
    assert mm.DEV_ZIP_SHA256 in step1 and mm.DEV_ZIP_MD5 in step1 and str(mm.DEV_ZIP_BYTES) in step1 and mm.DEV_ZIP_URL in step1
    # step 01 leaves the archive's member names next to it, and step 03 derives the manifest from them when dev.zip is gone
    step3 = (HERE / "prepare" / "03_make_manifest.sh").read_text(encoding="utf-8")
    assert '"dev.zip.members"' in step1 and '--metadata "$MEDIA_ROOT/dev.zip.members"' in step3


# ----------------------------------------------------------------------------- the copied HEAR scorer


def _fold_population(seed: int, sizes=(40, 41, 39, 40, 42), c: int = 10):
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
    assert hs.data_splits_from_folds(FOLDS)[0] == {"train": ["fold02", "fold03", "fold04"], "valid": ["fold01"], "test": ["fold00"]}


# ----------------------------------------------------------------------------- the copied hear-preprocess derivation


def test_task_config_is_hears():
    hs = _hear_split()
    assert hs.NUMBER_OF_LANGUAGES == 10
    assert {k: hs.TASK_CONFIG[k] for k in ("split_mode", "nfolds", "prediction_type", "sample_duration")} == {
        "split_mode": "new_split_kfold", "nfolds": 5, "prediction_type": "multiclass", "sample_duration": 18.64}
    assert hs.TASK_CONFIG["evaluation"][0] == "top1_acc"  # HEAR's primary score is the first


def test_top_k_hand_checked():
    hs = _hear_split()
    paths = [f"{lab}/x{i}.wav" for lab, n in (("a", 3), ("b", 5), ("c", 2), ("d", 1)) for i in range(n)]
    assert hs.select_top_k_categories(paths, 2) == ["b", "a"]
    assert hs.label_of("fr/abc.wav") == "fr" and hs.relpath_to_unique_filestem("fr/abc.wav") == "abc"
    with pytest.raises(AssertionError):  # a tie across the cut is refused
        hs.select_top_k_categories([*paths, "d/y.wav"], 3)
    with pytest.raises(AssertionError):  # HEAR's unique file stems
        hs.check_unique_filestems(["a/x.wav", "b/x.wav"])


def test_split_k_folds_hand_checked():
    import random

    hs = _hear_split()
    keys = [(f"k{i:02d}", "AB"[i % 2]) for i in range(11)]
    folds = hs.split_k_folds(keys, k_folds=5)
    shuffled = sorted(k for k, _ in keys)
    random.Random("split_k_folds").shuffle(shuffled)
    expected = {k: f"fold{j:02d}" for j, part in enumerate(np.array_split(shuffled, 5)) for k in part.tolist()}
    if all({lab for k, lab in keys if expected[k] == f} == {"A", "B"} for f in set(expected.values())):
        assert folds == expected  # the first seed already puts both labels in every fold
    assert sorted(Counter(folds.values()).values()) == [2, 2, 2, 2, 3]


# ----------------------------------------------------------------------------- make_manifest.py --check


def _member_list(rows: list[dict[str, str]]) -> list[str]:
    """A stand-in member list of dev.zip: the manifest's wavs plus stand-in clips of the 23 other languages (their
    real counts), sorted by path like the archive."""
    names = [r["rel_path"][len("dev/"):] for r in rows]
    names += [f"{lab}/zzzzzzzzzzz__U__S{i}---0000.000-0001.000.wav" for lab, n in OTHER_LANGUAGES.items() for i in range(n)]
    return sorted(names)


def test_make_manifest_check(tmp_path: Path, rows: list[dict[str, str]], capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch):
    """``make_manifest.py --no-media --check`` re-derives manifest.csv.gz and classes.csv byte-identically (top-10
    cut, HEAR's folds, smoke rows) and prints the committed ``manifest.upstream`` block. The stand-in list differs
    from the pinned one in the 637 names of the other languages only, so its digest is substituted."""
    mm = F.load_module(HERE / "make_manifest.py")
    meta = tmp_path / "names.txt"
    names = _member_list(rows)
    meta.write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
    with pytest.raises(SystemExit):  # not the pinned member list
        mm.main(["--no-media", "--metadata", str(meta), "--check"])
    monkeypatch.setattr(mm, "MEMBERS_SHA256", mm.members_digest(names))
    capsys.readouterr()
    assert mm.main(["--no-media", "--metadata", str(meta), "--check"]) == 0
    report = json.loads(capsys.readouterr().out)
    y = F.load_yaml(HERE)
    assert report["manifest"]["sha256"] == y["manifest"]["sha256"] and report["manifest"]["classes_sha256"] == y["manifest"]["classes_sha256"]
    up = {k: v for k, v in y["manifest"]["upstream"].items() if k != "note"}
    up["upstream_files"] = {**up["upstream_files"], "voxlingua107/dev.zip.members": mm.MEMBERS_SHA256}
    assert report["upstream"] == up
    assert report["derived"]["per_class"] == PER_CLASS
    # one clip moved to another language changes the stems' labels: --check fails
    moved = [n.replace("ar/", "da/", 1) if i == 0 else n for i, n in enumerate(names)]
    meta.write_text("".join(f"{n}\n" for n in moved), encoding="utf-8")
    monkeypatch.setattr(mm, "MEMBERS_SHA256", mm.members_digest(moved))
    assert mm.main(["--no-media", "--metadata", str(meta), "--check"]) == 1


def test_make_manifest_refuses_a_tie_at_the_cut(tmp_path: Path, rows: list[dict[str, str]], monkeypatch: pytest.MonkeyPatch):
    mm = F.load_module(HERE / "make_manifest.py")
    names = [n for n in _member_list(rows) if not n.startswith(("pl/", "pt/"))]  # 3 clips out ...
    names = sorted(names + [f"de/yyyyyyyyyyy__U__S{i}---0000.000-0001.000.wav" for i in range(3)])  # ... de: 85, as many as et
    assert len(names) == 1609
    meta = tmp_path / "names.txt"
    meta.write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
    monkeypatch.setattr(mm, "MEMBERS_SHA256", mm.members_digest(names))
    with pytest.raises(AssertionError, match="tie at the top-10 cut"):
        mm.main(["--no-media", "--metadata", str(meta), "--check"])


MEDIA_ROOT = F.site_root(HERE, "media_root", needs=("dev",))


@pytest.mark.skipif(MEDIA_ROOT is None or not (Path(MEDIA_ROOT) / "dev.zip").is_file(), reason="VoxLingua107 dev.zip and wavs not staged on this machine")
def test_make_manifest_check_staged(capsys: pytest.CaptureFixture):
    """On the staged copy: the pinned dev.zip (sha256, member list) and the 972 wavs' headers."""
    mm = F.load_module(HERE / "make_manifest.py")
    assert mm.main(["--media-root", str(MEDIA_ROOT), "--check"]) == 0
    derived = json.loads(capsys.readouterr().out)["derived"]
    assert derived["media_bytes"] == 308319562 and derived["longer_than_hear_s"] == 47
    assert (derived["shortest_s"], derived["longest_s"]) == (1.7, 19.93)


# ----------------------------------------------------------------------------- make_manifest.py --hear-archive


def _hear_task_files(rows: list[dict[str, str]]) -> dict[str, bytes]:
    """HEAR's fold files as hear-preprocess writes them (``{"<stem>.wav": [label]}``), built from ``rows``."""
    folds: dict[str, dict[str, list[str]]] = {f: {} for f in FOLDS}
    for r in rows:
        folds[r["split"]][f"{r['clip_id']}.wav"] = [r["labels"]]
    files = {f"{f}.json": json.dumps(v, indent=True).encode() for f, v in folds.items()}
    files["labelvocabulary.csv"] = ("idx,label\n" + "".join(f"{i},{lab}\n" for i, lab in enumerate(LABELS))).encode()
    files["task_metadata.json"] = json.dumps({"task_name": "vox_lingua_top10", "version": "hear2021", "mode": "full",
                                              "split_mode": "new_split_kfold", "nfolds": 5}).encode()
    return files


def _write_hear_tar(path: Path, files: dict[str, bytes]) -> None:
    import io
    import tarfile

    with tarfile.open(path, "w:gz") as tar:
        for name, data in [*files.items(), ("48000/fold00/x.wav", b"RIFF")]:
            info = tarfile.TarInfo(f"tasks/vox_lingua_top10-hear2021-full/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_hear_archive_cross_check(tmp_path: Path, rows: list[dict[str, str]], capsys: pytest.CaptureFixture):
    """``--hear-archive`` passes on fold files that agree with the manifest (a tar.gz or an extracted directory) and
    fails on one clip in another fold, one relabelled clip, or a clip missing from HEAR."""
    mm = F.load_module(HERE / "make_manifest.py")
    files = _hear_task_files(rows)
    tar = tmp_path / "hear-vox_lingua_top10.tar.gz"
    _write_hear_tar(tar, files)
    assert mm.main(["--hear-archive", str(tar)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["cross_check"]["same_fold_and_label"] == 972 and out["cross_check"]["hear_per_fold"] == CLIPS
    assert out["cross_check"]["labelvocabulary"] == LABELS and out["archive"]["md5"]
    assert set(out["upstream_files_to_pin"]) == {f"zenodo/6332517/{tar.name}"} | {
        f"hear2021/vox_lingua_top10-hear2021-full/{n}" for n in files}
    task = tmp_path / "x" / "tasks" / "vox_lingua_top10-hear2021-full"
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
    rc, cc = mutated(lambda f: f["fold01.json"].__setitem__(key, f["fold00.json"].pop(key)))
    assert rc == 1 and cc["fold_mismatch"] == 1 and cc["label_mismatch"] == 0
    rc, cc = mutated(lambda f: f["fold00.json"].__setitem__(key, ["sv" if f["fold00.json"][key] != ["sv"] else "ar"]))
    assert rc == 1 and cc["label_mismatch"] == 1 and cc["fold_mismatch"] == 0
    rc, cc = mutated(lambda f: f["fold00.json"].pop(key))
    assert rc == 1 and cc["missing_from_hear"] == 1


def _hear_archive() -> Path | None:
    import os

    env = os.environ.get("YAVIH_VOXLINGUA107_HEAR_ARCHIVE")
    if env:
        return Path(env)
    if MEDIA_ROOT is not None:
        p = Path(MEDIA_ROOT) / "hear" / "hear2021-vox_lingua_top10-hear2021-full-48000.tar.gz"
        return p if p.is_file() else None
    return None


HEAR_ARCHIVE = _hear_archive()


@pytest.mark.skipif(HEAR_ARCHIVE is None, reason="HEAR's vox_lingua_top10 archive (Zenodo 6332517) not staged on this machine")
def test_hear_archive_staged(capsys: pytest.CaptureFixture):
    """HEAR's published fold files put every clip of the manifest in the same fold with the same label."""
    mm = F.load_module(HERE / "make_manifest.py")
    rc = mm.main(["--hear-archive", str(HEAR_ARCHIVE)])
    out = json.loads(capsys.readouterr().out)
    assert out["problems"] == [] and out["cross_check"]["same_fold_and_label"] == 972, out["cross_check"]
    assert rc == 0


# ----------------------------------------------------------------------------- reader + template on synthetic wavs


def test_reader_smoke_synthetic_raw(isolated: Path):
    """The reader hands over each stored wav byte for byte with its header facts and ``meta == {"facts": {}}``,
    whatever its length; canaries equal their originals."""
    from yavih import Benchmark

    probe = Benchmark.from_dir(HERE)
    m = probe.manifest("fold02")
    media = isolated / "media"
    lengths = [16000 * 2 + 37 * i for i in range(6)]
    lengths[1] = 318880  # 19.93 s, the longest dev clip
    rels = [m.media[i]["audio"] for i in range(6)]
    for i, n in enumerate(lengths):
        _write_wav(media / rels[i], n, i)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    samples = list(b.reader("fold02", rows=range(0, 6), batch_size=1, canaries=1))
    assert [s.row for s in samples[:6]] == list(range(6)) and len(samples) == 7
    for s, n, rel in zip(samples[:6], lengths, rels, strict=True):
        assert set(s.streams) == {"audio"} and s.meta == {"facts": {}} and s.split == "fold02"
        st = s.streams["audio"]
        f = media / rel
        assert st.bytes() == f.read_bytes()
        assert {k: st.info[k] for k in INFO_KEYS} == {
            "duration_s": pytest.approx(n / NATIVE_SR), "sample_rate": NATIVE_SR, "n_samples": n, "channels": 1,
            "container": "wav", "bytes": f.stat().st_size,
        }
    c = samples[6]
    assert c._canary_of == c.row and c.streams["audio"].bytes() == samples[c.row].streams["audio"].bytes()


def test_reader_to_template_end_to_end(isolated: Path):
    """The template trims or pads every clip to HEAR's 18.64 s and reports ``used`` inside the media."""
    from yavih import Benchmark
    from yavih.bridge import validate_describe

    probe = Benchmark.from_dir(HERE)
    m = probe.manifest("fold00")
    media = isolated / "media"
    lengths = [30000, 318880]
    for i, n in enumerate(lengths):
        _write_wav(media / m.media[i]["audio"], n, 10 + i)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    mod = F.load_module(HERE / "bridge_template.py")
    bridge = mod.VoxLingua107Bridge(b.view(), {})
    d = bridge.describe()
    validate_describe(d, bridge, b)
    assert d["reading"] == "a" and d["input"]["audio"]["temporal"] == {"rule": "full", "max_s": 18.64, "pad_to_s": 18.64}
    samples = list(b.reader("fold00", rows=range(0, 2)))
    feats, pos, used = F.encode_prepared(bridge, samples)
    assert np.asarray(feats).shape[0] == 2 and pos is None
    assert [u["audio"] for u in used] == [{"samples": [[0, 30000]], "pad": [0, 268240]}, {"samples": [[0, 298240]], "pad": [0, 0]}]


# ----------------------------------------------------------------------------- the staged copy


@pytest.mark.skipif(MEDIA_ROOT is None, reason="VoxLingua107 media not staged on this machine")
def test_reader_smoke_real_media(isolated: Path):
    from yavih import Benchmark

    b = Benchmark.from_dir(HERE, data={"media_root": str(MEDIA_ROOT)})
    samples = list(b.reader("fold01", rows=range(0, 4)))
    for s in samples:
        st = s.streams["audio"]
        assert st.info["sample_rate"] == NATIVE_SR and st.info["channels"] == 1 and 1.6 < st.info["duration_s"] <= 19.94
        raw = st.bytes()
        assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE" and s.meta == {"facts": {}}
