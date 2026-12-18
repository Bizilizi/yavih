"""Folder tests of intphys2019 (run: ``python -m pytest "$(yavih bench path intphys2019)/tests" -q -p no:cacheprovider``).

What nothing else checks (``yavih bench lint``, run once per folder by the repository, covers the layout, the yaml,
the hashes, the conformance fixture and the README.md / setup.md structure):

* the frozen facts: 360 dev movies, 90 quadruplets of two possible and two impossible movies, pairs that each hold
  one of both and match V-JEPA's ``get_matches`` on the frozen breaking points, the smoke rows;
* ``make_manifest.py --no-media --metadata --check`` on the metadata rebuilt from the committed manifest (its sha256
  must equal the pinned one), so it runs anywhere;
* the scorer against V-JEPA's published numbers: ``tests/vjepa_vith_rope_howto.npz`` holds the raw surprises
  ``[360, 5, 17]`` that jepa-intuitive-physics @ 302a2e8 publishes for ``vit-h-rope-howto``
  (``data_intphys/vit-h-rope-howto/intphys/raw_surprises/O*_16frames.pth``, CC BY-NC 4.0, reordered into manifest
  row order) and its ``performance.csv`` rows; every per-row value and the headline are reproduced;
* the pair metrics, the official L_R / L_A and the empty-group / invalid-movie rules on hand-checked inputs;
* the reader on synthetic FFV1 movies written for a few manifest rows, the bridge template on what it hands over,
  and the materialize recipe on synthetic PNGs (skips without ffmpeg).
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from pathlib import Path

import numpy as np
import pytest

from yavih.testing import folder as F

HERE = F.folder_of(__file__)
spec, rows = F.spec, F.rows

READOUT = "intphys2019"
HEADLINE = "rel_acc"
STREAMS = {"video": "video"}
CLIPS = {"dev": 360}
READINGS = ["v"]
EXTERNAL: list[str] = []
HAS_EVAL = True
BLOCKS = ("O1", "O2", "O3")
INFO_KEYS = ["duration_s", "fps", "n_frames", "width", "height", "container", "bytes"]
COLUMNS = ["clip_id", "split", "block", "quadruplet", "movie", "possible", "pair", "breaking_point", "rel_frames", "rel_video", "smoke"]
PREPARE = ["01_download.sh", "02_extract.sh", "03_materialize.py", "04_verify.sh"]
FIXTURE = HERE / "tests" / "vjepa_vith_rope_howto.npz"


@pytest.fixture
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No site configuration: data roots come only from what a test passes."""
    monkeypatch.setenv("YAVIH_CONFIG", str(tmp_path / "_no_such_config.toml"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("YAVIH_HOME", str(tmp_path / "yavih_home"))
    monkeypatch.delenv("YAVIH_DATA__INTPHYS2019__MEDIA_ROOT", raising=False)
    return tmp_path


def _surprise_mod():
    return F.load_module(HERE / "surprise.py", "intphys2019_surprise_test")


def _meta(rows: list[dict[str, str]]) -> dict[str, list]:
    return {"block": [r["block"] for r in rows], "quadruplet": [r["quadruplet"] for r in rows], "movie": [int(r["movie"]) for r in rows],
            "possible": [int(r["possible"]) for r in rows], "pair": [r["pair"] for r in rows]}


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
    assert (HERE / "eval.py").is_file() is HAS_EVAL


def test_yaml_metrics_match_the_scorer(spec: dict):
    s = _surprise_mod()
    assert [m for m in spec["metrics"]["list"] if m != "n_eval"] == s.metric_names()
    assert set(s.make_metrics(READOUT)) == set(s.metric_names())


def test_pins_shared_with_make_manifest(spec: dict):
    mm = F.load_module(HERE / "make_manifest.py", "intphys2019_make_manifest_pins")
    up = spec["manifest"]["upstream"]
    assert up["sha256"] == mm.ARCHIVE_SHA256 and up["upstream_files"] == {mm.ARCHIVE: mm.ARCHIVE_SHA256}
    assert mm.ARCHIVE_MD5 in spec["source"]["revision"]
    assert spec["input_contract"]["materialize"]["frames"] == mm.N_FRAMES


# ----------------------------------------------------------------------------- the frozen facts


def test_columns_and_quadruplets(rows: list[dict[str, str]]):
    assert list(rows[0]) == COLUMNS
    assert [r["clip_id"] for r in rows] == [f"{b}_{s:02d}_{m}" for b in BLOCKS for s in range(1, 31) for m in range(1, 5)]
    quads: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        quads.setdefault(r["quadruplet"], []).append(r)
        assert r["split"] == "dev" and r["clip_id"].startswith(r["quadruplet"] + "_") and r["block"] == r["quadruplet"][:2]
        q, m = r["quadruplet"], r["movie"]
        assert r["rel_frames"] == f"dev/{q[:2]}/{q[3:]}/{m}/scene" and r["rel_video"] == f"video/{q[:2]}/{q[3:]}/{m}.mkv"
    assert len(quads) == 90
    for q, rs in quads.items():
        assert sorted(int(r["possible"]) for r in rs) == [0, 0, 1, 1], q


def test_pairs_are_vjepa_matches(rows: list[dict[str, str]]):
    vj = F.load_module(HERE / "vjepa_metrics.py", "intphys2019_vjepa_pairs")
    for i in range(0, len(rows), 4):
        rs = rows[i:i + 4]
        bps = [int(r["breaking_point"]) for r in rs]
        assert bps[0] == 49 and all(0 <= b < 49 for b in bps[1:]), rs[0]["quadruplet"]
        want = vj.get_matches(bps[1:])
        got = {}
        for j, r in enumerate(rs):
            got.setdefault(r["pair"], []).append(j)
        assert sorted(got.values()) == sorted(want), rs[0]["quadruplet"]
        q = rs[0]["quadruplet"]
        assert set(got) == {f"{q}_a", f"{q}_b"} and 0 in got[f"{q}_a"]
        for members in got.values():
            assert sorted(int(rs[j]["possible"]) for j in members) == [0, 1]


def test_smoke_rows(rows: list[dict[str, str]]):
    smoke = [r for r in rows if r["smoke"] == "1"]
    assert [r["quadruplet"] for r in smoke] == [q for q in ("O1_01", "O2_01", "O3_01") for _ in range(4)]
    assert all(r["smoke"] in ("", "1") for r in rows)


def test_prepare_scripts_present():
    names = sorted(p.name for p in (HERE / "prepare").iterdir() if p.is_file())
    assert names == PREPARE
    assert all(re.match(r"^\d+_[A-Za-z0-9_.-]+\.(?:sh|py)$", n) for n in names), names


# ----------------------------------------------------------------------------- make_manifest.py


def _metadata(rows: list[dict[str, str]]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["movie", "is_possible", "breaking_point"])
    for r in rows:
        q = r["quadruplet"]
        w.writerow([f"{q[:2]}/{q[3:]}/{r['movie']}", "true" if r["possible"] == "1" else "false", r["breaking_point"]])
    return buf.getvalue().encode("utf-8")


def test_make_manifest_check(tmp_path: Path, rows: list[dict[str, str]], capsys: pytest.CaptureFixture):
    mm = F.load_module(HERE / "make_manifest.py", "intphys2019_make_manifest")
    meta = tmp_path / "dev_metadata.csv"
    data = _metadata(rows)
    meta.write_bytes(data)
    assert hashlib.sha256(data).hexdigest() == mm.METADATA_SHA256
    assert mm.main(["--no-media", "--metadata", str(meta), "--check"]) == 0
    capsys.readouterr()
    # a changed metadata file is refused (pinned sha256)
    meta.write_bytes(data.replace(b"O1/01/1,false", b"O1/01/1,true"))
    with pytest.raises(SystemExit, match="sha256"):
        mm.main(["--no-media", "--metadata", str(meta), "--check"])


def test_freeze_refuses_a_pair_of_two_possible_movies(rows: list[dict[str, str]]):
    mm = F.load_module(HERE / "make_manifest.py", "intphys2019_make_manifest_pairs")
    meta = mm.read_metadata(_metadata(rows))
    first = list(meta)[:4]
    labels = [meta[k][0] for k in first]
    bps = [meta[k][1] for k in first]
    # relabel so that pair a holds two movies of one kind while the quadruplet stays two possible + two impossible
    (_, k), (i, j) = mm._vjepa().get_matches(bps[1:])
    same = i if labels[i] == labels[0] else j
    meta[first[k]] = (labels[0], bps[k])
    meta[first[same]] = (not labels[0], bps[same])
    with pytest.raises(SystemExit, match="pair a"):
        mm.freeze(meta, staged=360)


def test_breaking_points_any_pixel():
    vj = F.load_module(HERE / "vjepa_metrics.py", "intphys2019_vjepa_bps")
    clip = np.zeros((4, 6, 2, 2, 3), dtype=np.uint8)
    clip[1, 4:, 0, 0, 0] = 1   # movie 2 differs from frame 4
    clip[2, 1:, 1, 1, 2] = 9   # movie 3 from frame 1
    assert vj.get_breaking_points(clip) == [4, 1, 6]
    assert vj.get_matches([4, 1, 6]) == [[0, 3], [1, 2]]
    assert vj.get_matches([5, 1, 2]) == [[0, 1], [2, 3]] and vj.get_matches([1, 5, 2]) == [[0, 2], [1, 3]]


# ----------------------------------------------------------------------------- the scorer against V-JEPA's numbers


@pytest.fixture(scope="module")
def vith() -> dict[str, np.ndarray]:
    with np.load(FIXTURE, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def test_fixture_in_manifest_order(vith: dict[str, np.ndarray], rows: list[dict[str, str]]):
    assert vith["surprise"].shape == (360, 5, 17) and vith["performance"].shape == (3, 6, 4)
    assert list(vith["clip_id"]) == [r["clip_id"] for r in rows]


def test_reproduces_vjepa_performance_csv(vith: dict[str, np.ndarray], rows: list[dict[str, str]]):
    """Every row of V-JEPA's ``performance.csv`` (context 2 .. 10, Filtered; relative accuracies in percent)."""
    s = _surprise_mod()
    o = np.stack([s.window_stats(x) for x in vith["surprise"]])
    table = s.per_row_table(o, _meta(rows))
    assert list(table) == list(BLOCKS)
    for bi, b in enumerate(BLOCKS):
        assert [r["row"] for r in table[b]] == [f"context_{i}" for i in range(5)] + ["filtered"]
        for ri, r in enumerate(table[b]):
            got = [r[k] * (100 if k.startswith("Relative") else 1) for k in s.vjepa.METRIC_KEYS]
            np.testing.assert_allclose(got, vith["performance"][bi, ri], atol=1e-4, err_msg=f"{b} row {ri}")


def test_headline_is_figures_get_average_acc(vith: dict[str, np.ndarray], rows: list[dict[str, str]]):
    """``rel_acc`` = per block the best of the six rows of ``performance.csv``, then the mean over the blocks."""
    s = _surprise_mod()
    o = np.stack([s.window_stats(x) for x in vith["surprise"]])
    m = s.make_metrics(READOUT)
    meta = _meta(rows)
    perf = vith["performance"]
    assert m["rel_acc"].fn(o, None, {}, meta) == pytest.approx(perf[:, :, 0].max(axis=1).mean() / 100, abs=1e-6)
    assert m["rel_acc"].fn(o, None, {}, meta) == pytest.approx(0.9444444, abs=1e-6)
    for bi, b in enumerate(BLOCKS):
        assert m[f"rel_acc_{b.lower()}"].fn(o, None, {}, meta) == pytest.approx(perf[bi, :, 0].max() / 100, abs=1e-6)
    assert m["rel_acc_filtered"].fn(o, None, {}, meta) == pytest.approx(perf[:, 5, 0].mean() / 100, abs=1e-6)
    assert m["rel_acc_max"].fn(o, None, {}, meta) == pytest.approx(perf[:, :, 1].max(axis=1).mean() / 100, abs=1e-6)
    assert m["auroc"].fn(o, None, {}, meta) == pytest.approx(perf[:, :, 2].max(axis=1).mean(), abs=1e-4)
    # the official scores on the same surprises (no published reference: regression values of this scorer)
    assert m["lr_mean"].fn(o, None, {}, meta) == pytest.approx(1 / 45, abs=1e-9)
    assert m["la_mean"].fn(o, None, {}, meta) == pytest.approx(0.4330, abs=1e-4)
    assert m["tie_rate"].fn(o, None, {}, meta) == 0.0 and m["invalid_rate"].fn(o, None, {}, meta) == 0.0
    assert m["lr_tie_rate"].fn(o, None, {}, meta) == 0.0


# ----------------------------------------------------------------------------- hand-checked metrics


def test_compute_metrics_strict_and_auroc():
    vj = F.load_module(HERE / "vjepa_metrics.py", "intphys2019_vjepa_cm")
    m = vj.compute_metrics([1.0, 2.0, 3.0, 5.0], [2.0, 2.0, 4.0, 4.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 2.0])
    assert m["Relative Accuracy (avg)"] == 0.5    # 1 < 2 yes, 2 < 2 no (a tie is wrong), 3 < 4 yes, 5 < 4 no
    assert m["Relative Accuracy (max)"] == 0.25    # only 1 < 2
    # AUROC over all eight movies (label 1 = possible, score = -loss): the 16 possible-impossible pairs, a tie counts half
    real, fake = np.array([1.0, 2.0, 3.0, 5.0]), np.array([2.0, 2.0, 4.0, 4.0])
    wins = sum((r < f) + 0.5 * (r == f) for r in real for f in fake)
    assert m["AUROC (avg)"] == pytest.approx(wins / 16)


def test_compute_metrics_matches_sklearn():
    metrics = pytest.importorskip("sklearn.metrics")
    vj = F.load_module(HERE / "vjepa_metrics.py", "intphys2019_vjepa_sk")
    rng = np.random.default_rng(0)
    real, fake = rng.normal(size=30), rng.normal(0.5, size=30)
    got = vj.compute_metrics(real, fake, real, fake)["AUROC (avg)"]
    y = np.concatenate([np.ones(30), np.zeros(30)])
    fpr, tpr, _ = metrics.roc_curve(y, -np.concatenate([real, fake]))
    assert got == pytest.approx(metrics.auc(fpr, tpr), abs=1e-12)


def test_official_scores_hand_checked():
    off = F.load_module(HERE / "intphys_score.py", "intphys2019_official")
    ref = {"q1": {"1": 1, "2": 0, "3": 1, "4": 0}, "q2": {"1": 0, "2": 1, "3": 0, "4": 1}}
    sub = {"q1": {"1": 0.9, "2": 0.1, "3": 0.8, "4": 0.2}, "q2": {"1": 0.7, "2": 0.6, "3": 0.5, "4": 0.1}}
    # q1: possible sum 1.7 > impossible 0.3 (right); q2: possible 0.7 < impossible 1.2 (an error)
    assert off._score_relative(sub, ref) == 0.5
    # L_A = 1 - AUC over all eight movies: the 16 possible-impossible pairs, a tie counts half
    pos = [0.9, 0.8, 0.6, 0.1]   # q1 movies 1, 3; q2 movies 2, 4
    imp = [0.1, 0.2, 0.7, 0.5]   # q1 movies 2, 4; q2 movies 1, 3
    auc = sum((p > i) + 0.5 * (p == i) for p in pos for i in imp) / 16
    assert off._score_absolute(sub, ref) == pytest.approx(1 - auc)


def test_official_matches_sklearn():
    metrics = pytest.importorskip("sklearn.metrics")
    off = F.load_module(HERE / "intphys_score.py", "intphys2019_official_sk")
    rng = np.random.default_rng(1)
    ref = {f"q{i:02d}": dict(zip("1234", rng.permutation([1, 1, 0, 0]).tolist(), strict=True)) for i in range(20)}
    sub = {q: {k: float(rng.normal()) for k in "1234"} for q in ref}
    y = [v for _, d in sorted(ref.items()) for _, v in sorted(d.items())]
    sc = [v for _, d in sorted(sub.items()) for _, v in sorted(d.items())]
    assert off._score_absolute(sub, ref) == pytest.approx(1 - metrics.roc_auc_score(y, np.float32(sc)), abs=1e-9)


def _toy(n_quads_per_block: int = 2):
    """Movies of ``n`` quadruplets per block, two windows and two context rows; the impossible movies more
    surprising except where a test changes them."""
    rs, surprise = [], []
    for b in BLOCKS:
        for q in range(1, n_quads_per_block + 1):
            for m, (possible, pair) in enumerate(((1, "a"), (0, "a"), (0, "b"), (1, "b")), start=1):
                rs.append({"block": b, "quadruplet": f"{b}_{q:02d}", "movie": str(m), "possible": str(possible), "pair": f"{b}_{q:02d}_{pair}"})
                base = 1.0 if possible else 2.0
                surprise.append(np.array([[base, base + 0.1], [base + 0.05, base]]))
    return rs, surprise


def test_window_stats_and_filtered():
    s = _surprise_mod()
    x = np.array([[1.0, 4.0, 2.0], [3.0, 0.5, 2.5]])
    got = s.window_stats(x)
    # means of rows 0, 1, Filtered (1, 0.5, 2) then their maxima
    np.testing.assert_allclose(got, [7 / 3, 2.0, 3.5 / 3, 4.0, 3.0, 2.0])
    assert np.isnan(s.window_stats(np.array([[1.0, np.inf]]))).all()


def test_empty_group_raises():
    from yavih.metrics.intervals import EmptyGroup

    s = _surprise_mod()
    rs, sur = _toy()
    keep = [i for i, r in enumerate(rs) if r["block"] != "O2"]
    o = np.stack([s.window_stats(sur[i]) for i in keep])
    meta = _meta([rs[i] for i in keep])
    m = s.make_metrics(READOUT)
    assert m["rel_acc_o1"].fn(o, None, {}, meta) == 1.0
    for name in ("rel_acc", "rel_acc_o2", "rel_acc_filtered", "lr_o2", "la_mean", "auroc"):
        with pytest.raises(EmptyGroup):
            m[name].fn(o, None, {}, meta)


def test_invalid_movie_leaves_its_pair_and_quadruplet():
    s = _surprise_mod()
    rs, sur = _toy()
    sur[1] = np.array([[np.nan, 1.0], [1.0, 1.0]])   # O1_01 movie 2 (pair a)
    o = np.stack([s.window_stats(x) for x in sur])
    meta = _meta(rs)
    real, fake = s.pairs(o, meta, "O1")
    assert real.tolist() == [3, 4, 7] and fake.tolist() == [2, 5, 6]
    assert list(s.quadruplets(o, meta, "O1")) == ["O1_02"]
    m = s.make_metrics(READOUT)
    assert m["invalid_rate"].fn(o, None, {}, meta) == pytest.approx(1 / 24)
    assert m["rel_acc"].fn(o, None, {}, meta) == 1.0 and m["lr_mean"].fn(o, None, {}, meta) == 0.0


def test_tie_is_wrong_and_disclosed():
    s = _surprise_mod()
    rs, sur = _toy(1)
    sur[1] = sur[0].copy()                            # O1_01 pair a tied on every row
    o = np.stack([s.window_stats(x) for x in sur])
    meta = _meta(rs)
    m = s.make_metrics(READOUT)
    assert m["rel_acc_o1"].fn(o, None, {}, meta) == 0.5
    assert m["tie_rate"].fn(o, None, {}, meta) == pytest.approx(1 / 6)
    per = m["rel_acc_filtered"].per_clip(o, None, {}, meta)
    assert np.nansum(per) == 5 and np.isfinite(per).sum() == 6


def test_lr_counts_a_tie_as_correct():
    """The copied official L_R counts a tied quadruplet as correct (``if pos < imp``); rel_acc counts a tied pair wrong."""
    s = _surprise_mod()
    rs, _ = _toy()
    o = np.stack([s.window_stats(np.ones((2, 2))) for _ in rs])
    meta = _meta(rs)
    m = s.make_metrics(READOUT)
    assert m["lr_mean"].fn(o, None, {}, meta) == 0.0
    assert m["lr_tie_rate"].fn(o, None, {}, meta) == 1.0
    assert m["rel_acc"].fn(o, None, {}, meta) == 0.0


# ----------------------------------------------------------------------------- reader + bridge template


def _write_movie(path: Path, n: int = 100, seed: int = 0) -> int:
    """A random lossless movie of ``n`` frames at 15 fps, written by the stand-in's writer; returns its frame size."""
    syn = F.load_module(HERE / "intphys_synth.py", "intphys2019_synth_test")
    rng = np.random.default_rng(seed)
    syn._write_video(path, rng.integers(0, 256, size=(n, syn.SIZE, syn.SIZE, 3), dtype=np.uint8))
    return syn.SIZE


def test_reader_smoke_synthetic_raw(isolated: Path):
    """The reader hands over each stored movie byte for byte with the guaranteed info keys; canaries equal their
    originals."""
    from yavih import Benchmark
    from yavih.sample import RawStream

    m = Benchmark.from_dir(HERE).manifest("dev")
    media = isolated / "media"
    rel = [m.extra[i]["rel_video"] for i in range(4)]
    for i, r in enumerate(rel):
        size = _write_movie(media / r, seed=i)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    samples = list(b.reader("dev", rows=range(0, 4), canaries=1))
    assert [s.row for s in samples[:4]] == [0, 1, 2, 3] and len(samples) == 5
    for s, r in zip(samples[:4], rel, strict=True):
        assert set(s.streams) == {"video"} and s.split == "dev"
        v = s.streams["video"]
        f = media / r
        assert isinstance(v, RawStream) and v.kind == "video" and v.name == "video"
        assert Path(v.path).resolve() == f.resolve() and v.bytes() == f.read_bytes()
        for k in INFO_KEYS:
            assert v.info[k] is not None, k
        assert v.info["n_frames"] == 100 and v.info["fps"] == pytest.approx(15.0) and (v.info["width"], v.info["height"]) == (size, size)
        assert v.info["bytes"] == f.stat().st_size
    c = samples[4]
    assert c._canary_of == c.row and c.streams["video"].bytes() == samples[c.row].streams["video"].bytes()


def test_bridge_template_describe_keys():
    from yavih import Benchmark
    from yavih.bridge import DESCRIBE_REQUIRED_CORE, Bridge

    mod = F.load_module(HERE / "bridge_template.py")
    (cls,) = [v for v in vars(mod).values()
              if isinstance(v, type) and issubclass(v, Bridge) and v.__module__ == mod.__name__]
    d = cls(Benchmark.from_dir(HERE).view(), {}).describe()
    assert set(DESCRIBE_REQUIRED_CORE) <= set(d), set(DESCRIBE_REQUIRED_CORE) - set(d)
    assert d["reading"] in READINGS and set(d["input"]) <= set(STREAMS) and d["outputs"] == ["surprise"]


def test_reader_to_template_end_to_end(isolated: Path):
    """The template samples frames 0, 2, .., 96 and returns ``surprise [5, 17]`` per movie."""
    from yavih import Benchmark

    m = Benchmark.from_dir(HERE).manifest("dev")
    media = isolated / "media"
    for i in range(2):
        size = _write_movie(media / m.extra[i]["rel_video"], seed=i)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    mod = F.load_module(HERE / "bridge_template.py", "intphys2019_template_e2e")
    bridge = mod.IntPhys2019Bridge(b.view(), {})
    samples = list(b.reader("dev", rows=range(0, 2)))
    out = F.encode_prepared(bridge, samples)
    for s in samples:
        assert s.prepared["frames"].shape == (49, size, size, 3)
        assert s.prepared["times"] == pytest.approx([i / 15 for i in mod.FRAMES], abs=1e-3)
    assert [np.asarray(x).shape for x in out["surprise"]] == [(5, 17), (5, 17)]
    assert len(mod.window_starts(49)) == 17


# ----------------------------------------------------------------------------- prepare/03_materialize.py


def test_materialize_recipe_is_lossless(tmp_path: Path, spec: dict):
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not on PATH")
    from PIL import Image

    mat = F.load_module(HERE / "prepare" / "03_materialize.py", "intphys2019_materialize")
    recipe = spec["input_contract"]["materialize"]
    src = tmp_path / "dev" / "O1" / "01" / "1" / "scene"
    src.mkdir(parents=True)
    rng = np.random.default_rng(2)
    for i in range(1, 101):
        Image.fromarray(rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)).save(src / f"scene_{i:03d}.png")
    cid, status = mat.encode_one(str(tmp_path), "O1_01_1", "dev/O1/01/1/scene", "video/O1/01/1.mkv", recipe["tool"]["args"],
                                 float(recipe["fps"]), False, False)
    assert (cid, status) == ("O1_01_1", "encoded")
    assert mat.verify(tmp_path / "video/O1/01/1.mkv", src, fps=15.0) is None
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(src / "scene_050.png")
    assert "frame 50 differs" in mat.verify(tmp_path / "video/O1/01/1.mkv", src, fps=15.0)
