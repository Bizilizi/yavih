"""Folder tests of dcase2016_sed (run: ``python -m pytest "$(yavih bench path dcase2016_sed)/tests" -q -p no:cacheprovider``).

What nothing else checks: the frozen manifest re-derived from the annotation files (rebuilt from the committed
events cells, which keep the files' strings), HEAR's split and grid order, the copied decoder against scipy, the
scores on hand-checked events, the floor, the frame and label rules, the reader on synthetic wavs and the
bridge template. ``yavih bench lint`` covers the layout, the yaml, the hashes, the conformance fixture and the docs.
"""

from __future__ import annotations

import json
import re
import types
from pathlib import Path

import numpy as np
import pytest

from yavih.testing import folder as F

HERE = F.folder_of(__file__)
_isolated_yavih_home = F.isolated_yavih_home
spec, rows = F.spec, F.rows

READOUT = "dcase2016_sed"
HEADLINE = "event_onset_200ms_fms"
STREAMS = {"audio": "audio"}
CLIPS = {"train": 44, "valid": 14, "test": 14}
READINGS = ["a"]
EXTERNAL: list[str] = []
MEDIA = F.site_root(HERE, "media_root", needs=("annotation",))


def _sed():
    return F.load_module(HERE / "sed.py", "dcase2016_sed_sed_under_test")


def _hp():
    return _sed()._hp()


# ----------------------------------------------------------------------------- yaml + files


def test_sha256_matches(spec: dict):
    F.assert_manifest_hashes(HERE, spec)


def test_splits_assigned_once(spec: dict, rows: list[dict[str, str]]):
    counts = F.assert_splits_assigned_once(spec, rows)
    assert {s: counts[s] for s in CLIPS} == CLIPS == spec["budget"]["clips"]


def test_metric_names_resolve(spec: dict):
    F.assert_metric_names_resolve(HERE, spec)
    assert spec["scorer"] == READOUT and spec["metrics"]["headline"] == HEADLINE


def test_yaml_identity(spec: dict):
    ic = spec["input_contract"]
    assert {k: v["kind"] for k, v in spec["fields"].items() if v.get("storage", "file") == "file"} == STREAMS
    assert set(ic["handed_over"]) == set(ic["info"]) == set(STREAMS)
    assert [e["name"] for e in spec["external"] or []] == EXTERNAL
    assert spec["splits"]["train"] == ["train", "valid"] and spec["splits"]["eval"] == ["test"]


def test_classes_are_hears_vocabulary(rows: list[dict[str, str]]):
    sed = _sed()
    names = [r["name"] for r in F.read_classes(HERE)]
    assert names == sorted(names) == list(sed.LABELS)
    assert {t.split(":")[2] for r in rows for t in r["events"].split(";")} == set(names)


# ----------------------------------------------------------------------------- the manifest


def _annotations_from_manifest(rows: list[dict[str, str]], root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for r in rows:
        text = "".join(f"{on}\t{off}\t{lab}\n" for on, off, lab in (t.split(":") for t in r["events"].split(";")))
        (root / f"{r['clip_id']}.txt").write_text(text, encoding="utf-8")
    return root


def test_make_manifest_check(rows: list[dict[str, str]], tmp_path: Path, capsys: pytest.CaptureFixture, spec: dict):
    """The 72 annotation files, rebuilt from the events cells (their digest is the pinned one, so they are the
    upstream bytes), re-derive manifest.csv.gz and classes.csv byte for byte, and the printed upstream block is
    benchmark.yaml's."""
    mm = F.load_module(HERE / "make_manifest.py")
    ann = _annotations_from_manifest(rows, tmp_path / "annotation")
    assert mm.main(["--no-media", "--metadata", str(ann), "--check"]) == 0
    printed = json.loads(capsys.readouterr().out)
    up = spec["manifest"]["upstream"]
    for key in ("source", "sha256", "rows", "upstream_files"):
        assert printed["upstream"][key] == up[key], key
    assert printed["derived"]["events"] == 2376 and set(printed["derived"]["events_per_class"].values()) == {216}
    assert printed["derived"]["max_offset_s"] < 120.0


def test_make_manifest_refuses_other_annotations(rows: list[dict[str, str]], tmp_path: Path):
    mm = F.load_module(HERE / "make_manifest.py")
    ann = _annotations_from_manifest(rows, tmp_path / "annotation")
    first = sorted(ann.glob("*.txt"))[0]
    first.write_text(first.read_text(encoding="utf-8").replace("\t", "\t ", 1), encoding="utf-8")
    with pytest.raises(SystemExit, match="digest"):
        mm.main(["--no-media", "--metadata", str(ann), "--check"])


@pytest.mark.skipif(MEDIA is None, reason="dcase2016_sed media_root (annotation/) not staged on this machine")
def test_make_manifest_check_on_staged_files():
    mm = F.load_module(HERE / "make_manifest.py")
    assert mm.main(["--media-root", str(MEDIA), "--check"]) == 0


def test_hear_split_order():
    """HEAR's split from the sorted stems and ``random.Random("split_train_test_val")``: pinned on its first files."""
    hs = F.load_module(HERE / "hear_split.py")
    stems = [r["clip_id"] for r in F.read_rows(HERE)]
    split = hs.split_train_test_val(stems)
    assert [s for s, v in sorted(split.items()) if v == "valid"][:2] == ["dev_1_ebr_0_nec_2_poly_0", "dev_1_ebr_0_nec_3_poly_0"]
    assert [s for s, v in sorted(split.items()) if v == "test"][:2] == ["dev_1_ebr_-6_nec_1_poly_0", "dev_1_ebr_-6_nec_5_poly_1"]


def test_smoke_rows(rows: list[dict[str, str]]):
    marked = [r for r in rows if r["smoke"] == "1"]
    assert {s: sum(1 for r in marked if r["split"] == s) for s in CLIPS} == {s: 2 for s in CLIPS}
    for s in CLIPS:
        backgrounds = {r["clip_id"].split("_ebr_")[0] for r in marked if r["split"] == s}
        assert len(backgrounds) == 2, (s, backgrounds)  # files of one background share their samples outside events


def test_scenes_shared_across_splits(rows: list[dict[str, str]]):
    """24 scenes of three files (the same events at -6, 0, +6 dB); HEAR splits by file, so 10 test files (341
    events) have a train file of their scene and the other 4 a valid file."""
    scenes: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        scenes.setdefault(re.sub(r"_ebr_-?\d+", "", r["clip_id"]), []).append(r)
    assert len(scenes) == 24 and all(len(v) == 3 and len({r["events"] for r in v}) == 1 for v in scenes.values())
    test = [r for r in rows if r["split"] == "test"]

    def has(r: dict[str, str], split: str) -> bool:
        return any(o["split"] == split for o in scenes[re.sub(r"_ebr_-?\d+", "", r["clip_id"])])

    in_train = [r for r in test if has(r, "train")]
    assert len(in_train) == 10 and sum(len(r["events"].split(";")) for r in in_train) == 341
    others = [r for r in test if not has(r, "train")]
    assert len(others) == 4 and all(has(r, "valid") for r in others)


# ----------------------------------------------------------------------------- HEAR's readout and decoding


def test_grid_is_hears_first_eight():
    hp = _hp()
    got = [(c["hidden_layers"], c["initialization"].rsplit(".", 1)[1], c["lr"], c["check_val_every_n_epoch"]) for c in hp.grid_confs()]
    assert got == [(1, "xavier_normal_", 1e-4, 10), (2, "xavier_uniform_", 1e-3, 10), (1, "xavier_normal_", 1e-3, 10), (1, "xavier_normal_", 3.2e-4, 10),
                   (2, "xavier_normal_", 3.2e-4, 10), (2, "xavier_uniform_", 3.2e-4, 10), (2, "xavier_normal_", 3.2e-3, 10),
                   (2, "xavier_uniform_", 3.2e-3, 10)]
    assert all(c["batch_size"] == 1024 and c["max_epochs"] == 500 and c["patience"] == 20 for c in hp.grid_confs())


def test_train_file_order_is_hears(rows: list[dict[str, str]]):
    """``random.Random(0)`` shuffles the sorted train file names (HEAR's train.json keys) first."""
    hp = _hp()
    files = [f"{r['clip_id']}.wav" for r in rows if r["split"] == "train"]
    order = hp.train_file_order(files)
    assert sorted(order) == sorted(files) and order == hp.train_file_order(list(reversed(files)))
    assert order[:3] == ["test_2_ebr_6_nec_5_poly_1.wav", "test_1_ebr_-6_nec_3_poly_0.wav", "test_3_ebr_6_nec_2_poly_0.wav"]  # from train.json of HEAR's task


def test_fit_grid_point_validation_cadence_and_patience():
    """HEAR's loop without Lightning (``fit_grid_point``): a validation after every 10th epoch; the first one is the
    checkpoint; 20 validations without a strict gain end the grid point (epoch 210); ``max_epochs`` ends it otherwise."""
    torch = pytest.importorskip("torch")
    sed = _sed()
    conf = _hp().grid_confs()[0]
    assert (conf["check_val_every_n_epoch"], conf["patience"], conf["max_epochs"]) == (10, 20, 500)
    ts = np.arange(40) * 50.0
    torch.manual_seed(0)
    xtr, ytr, xva = torch.zeros(64, 3), torch.zeros(64, sed.C), torch.zeros(len(ts), 3)  # nothing to learn: the score stays 0
    va_targets = sed.target_events(sed.pack_targets([[(1000.0, 1500.0, 0)]]))
    ctx = types.SimpleNamespace(device="cpu", check_interrupt=lambda: None)

    def fit(c: dict) -> dict:
        return sed.fit_grid_point(ctx, c, xtr, ytr, xva, [len(ts)], [ts], va_targets, state=None, save=lambda snap: None)["st"]

    st = fit(conf)
    assert [h["epoch"] for h in st["history"]] == list(range(10, 211, 10))
    assert (st["epoch"], st["best_epoch"], st["best"], st["stop"]) == (210, 10, 0.0, "early_stopping")
    short = fit({**conf, "max_epochs": 30})
    assert (short["epoch"], short["best_epoch"], short["stop"]) == (30, 10, "max_epochs")


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 6, 9, 40])
def test_median_filter_matches_scipy(width: int):
    ndimage = pytest.importorskip("scipy.ndimage")
    x = np.random.default_rng(width).random((37, 3)).astype(np.float32)
    x[5:9] = 0.5  # ties
    np.testing.assert_array_equal(_hp().median_filter(x, width), ndimage.median_filter(x, size=(width, 1)))


def test_create_events_from_prediction():
    """Threshold > 0.5, consecutive frames joined, start / end the first / last frame time, short events dropped."""
    hp = _hp()
    ts = np.arange(10) * 50.0
    p = np.zeros((10, 2), dtype=np.float32)
    p[2:6, 0] = 0.9
    p[8, 1] = 0.9
    p[9, 0] = 0.5  # not above the threshold
    ev = hp.create_events_from_prediction(ts[::-1], p[::-1], {0: "a", 1: "b"}, median_filter_ms=0, min_duration=0)
    assert ev == [{"label": "a", "start": 100.0, "end": 250.0}, {"label": "b", "start": 400.0, "end": 400.0}]
    ev = hp.create_events_from_prediction(ts, p, {0: "a", 1: "b"}, median_filter_ms=150, min_duration=125)  # width 3: the lone frame goes
    assert ev == [{"label": "a", "start": 100.0, "end": 250.0}]


def test_frame_labels_rule():
    hp = _hp()
    y = hp.get_labels_for_timestamps([(100.0, 200.0, 1)], np.array([50.0, 100.0, 150.0, 200.0, 200.00009, 200.0001]), 3)
    assert y[:, 1].tolist() == [0, 1, 1, 1, 1, 0] and y[:, [0, 2]].sum() == 0


def test_frames_of_groups_tokens_by_time():
    sed = _sed()
    x = np.arange(12, dtype=np.float32).reshape(6, 2)
    pos = np.full((6, 4), -1.0, dtype=np.float32)
    pos[:, 0] = [0, 0, 0, 0, 1, 0]
    pos[:, 1] = [0.5, 0.25, 0.5, -1.0, 0.25, 0.75]
    ts, fr = sed.frames_of(x, pos, np.array([2.0, 2.0]), np.array([0]))
    assert ts.tolist() == [500.0, 1000.0, 1500.0]
    np.testing.assert_allclose(fr, [[2, 3], [2, 3], [10, 11]])


# ----------------------------------------------------------------------------- HEAR's scores


def _outputs(events_ms: list[list[tuple[float, float, int]]], hop: float = 50.0) -> np.ndarray:
    sed = _sed()
    ts = np.arange(int(120000 / hop)) * hop
    return sed.pack_outputs([(ts, _hp().get_labels_for_timestamps(e, ts, sed.C)) for e in events_ms])


def test_event_onset_score_by_hand():
    """Two reference events; one predicted onset 150 ms late (a hit), one predicted 300 ms early (a miss and an
    insertion): P = R = 0.5, F = 0.5."""
    sed = _sed()
    ref = {"f": [{"label": "cough", "start": 1000.0, "end": 2000.0}, {"label": "knock", "start": 5000.0, "end": 5500.0}]}
    pred = {"f": [{"label": "cough", "start": 1150.0, "end": 1300.0}, {"label": "knock", "start": 4700.0, "end": 5600.0}]}
    s = sed.score_events(pred, ref)
    assert (s["event_onset_200ms_fms"], s["event_onset_200ms_precision"], s["event_onset_200ms_recall"]) == (0.5, 0.5, 0.5)
    empty = sed.score_events({"f": []}, ref)
    assert np.isnan(empty["event_onset_200ms_fms"]) and empty["event_onset_200ms_recall"] == 0.0
    assert empty["segment_1s_er"] == pytest.approx(1.0)


def test_metrics_on_reference_frames_and_floor(rows: list[dict[str, str]]):
    """The test references as frames at a 50 ms hop, decoded: F 0.998 (events shorter than 125 ms are dropped);
    the floor predicts nothing: F 0, ER 1; the bootstrap interval brackets the value; 4 test files have a scene in no
    train row, and an all-false mask is an empty group."""
    from yavih.metrics import EmptyGroup

    sed = _sed()
    test = [sed.parse_events(r["events"]) for r in rows if r["split"] == "test"]
    tr = [sed.parse_events(r["events"]) for r in rows if r["split"] == "train"]
    seen = {sed.scene_of(r["clip_id"]) for r in rows if r["split"] == "train"}
    unseen = [sed.scene_of(r["clip_id"]) not in seen for r in rows if r["split"] == "test"]
    assert sum(unseen) == 4
    targets = sed.pack_targets(test)
    m = sed.make_metrics(READOUT)
    meta = {"postprocessing": [["median_filter_ms", 250], ["min_duration", 125]], "bootstrap": {"samples": 200, "seed": 0}, "train_targets": sed.activity(tr),
            "unseen_scene": unseen}
    out = _outputs(test)
    f = m["event_onset_200ms_fms"].fn(out, targets, {}, meta)
    assert f == pytest.approx(0.99788, abs=1e-4)
    lo, hi = m["event_onset_200ms_fms"].interval("bootstrap_clip", out, targets, {}, meta)
    assert lo <= f <= hi
    assert m["segment_1s_er"].fn(out, targets, {}, meta) == pytest.approx(0.05786, abs=1e-4)
    assert m["n_events"].fn(out, targets, {}, meta) == 473
    assert 0.99 < m["event_onset_200ms_fms_unseen_scenes"].fn(out, targets, {}, meta) <= 1.0
    with pytest.raises(EmptyGroup):
        m["event_onset_200ms_fms_unseen_scenes"].fn(out, targets, {}, {**meta, "unseen_scene": [False] * len(test)})
    with pytest.raises(ValueError):
        m["event_onset_200ms_fms_unseen_scenes"].fn(out, targets, {}, {**meta, "unseen_scene": unseen[:3]})
    floor = sed.floor_outputs(meta["train_targets"], len(test))
    assert meta["train_targets"].mean(axis=0).max() < 0.05
    assert m["event_onset_200ms_fms_floor"].fn(floor, targets, {}, meta) == 0.0
    assert m["segment_1s_er"].fn(floor, targets, {}, {**meta, "_sed_cache": {}}) == pytest.approx(1.0)


def test_select_postprocessing_prefers_the_later_on_ties():
    """``sort(reverse=True)`` over (score, postprocessing): equal scores keep min_duration 250."""
    sed = _sed()
    out = _outputs([[(1000.0, 3000.0, 0)]])
    score, pp = sed.select_postprocessing(out, sed.target_events(sed.pack_targets([[(1000.0, 3000.0, 0)]])))
    assert score == 1.0 and pp == (("median_filter_ms", 250), ("min_duration", 250))


def test_parse_events_decimal_ms():
    sed = _sed()
    assert sed.parse_events("32.41:34.39:pageturn;8.11:9.00:keys") == [(32410.0, 34390.0, 8), (8110.0, 9000.0, 5)]
    with pytest.raises(ValueError):
        sed.parse_events("1.0:2.0:keysDrop")


# ----------------------------------------------------------------------------- prepare/ and the stand-in


def test_prepare_scripts_present():
    names = sorted(p.name for p in (HERE / "prepare").iterdir() if p.is_file())
    assert names == ["01_download.sh", "02_extract.py", "03_check_manifest.sh"]
    assert all(re.match(r"^\d+_[A-Za-z0-9_.-]+\.(?:sh|py)$", n) for n in names), names


def test_stand_in_events_are_valid():
    testing = F.load_module(HERE / "testing.py", "dcase2016_sed_testing_under_test")
    for i in range(50):
        ev = testing.clip_events(f"test_{i:04d}")
        assert ev == testing.clip_events(f"test_{i:04d}") and len(ev) == testing.N_EVENTS
        assert all(0 <= a < b < 120 and c < testing.K_CLASSES for a, b, c in ev)
        assert all(b1 < a2 for (_, b1, _), (a2, _, _) in zip(ev, ev[1:], strict=False))


def test_reader_smoke_synthetic_raw(tmp_path: Path):
    """Synthetic wavs at two test rows' paths: the reader hands over the stored bytes with the declared info and
    ``meta == {"facts": {}}``."""
    pytest.importorskip("soundfile")
    from yavih import Benchmark

    testing = F.load_module(HERE / "testing.py", "dcase2016_sed_testing_under_test")
    b = Benchmark.from_dir(HERE, data={"media_root": str(tmp_path)})
    man = b.manifest("test")
    stored = {}
    for k in (0, 1):
        rel = man.media[k]["audio"]
        testing._write_clip(tmp_path / rel, k)
        stored[k] = (tmp_path / rel).read_bytes()
    keys = F.load_yaml(HERE)["input_contract"]["info"]["audio"]
    samples = list(b.reader("test", rows=range(0, 2)))
    assert [s.row for s in samples] == [0, 1]
    for k, s in enumerate(samples):
        assert s.meta == {"facts": {}} and set(s.streams) == {"audio"}
        a = s.streams["audio"]
        assert a.bytes() == stored[k]
        assert not [key for key in keys if a.info.get(key) is None]
        assert a.info["duration_s"] == pytest.approx(120.0) and a.info["channels"] == 1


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
    assert mod.N_TOKENS == 2400 and mod.HOP_S <= 0.05


def test_copied_upstream_files_are_marked():
    """Every copied upstream file names its project and commit in its docstring."""
    for name, commit in (("hear_score.py", "855964977238e89dfc76394aa11c37010edb6f20"), ("hear_predictions.py", "855964977238e89dfc76394aa11c37010edb6f20"),
                         ("hear_split.py", "610d864b2c0f7064eaeced98ee8992d3914d58f1"), ("sed_eval_metrics.py", "0cb1b6d11ceec4fe500cc9b31079c9d8666ed6eb")):
        assert commit in (HERE / name).read_text(encoding="utf-8")[:3000], name
