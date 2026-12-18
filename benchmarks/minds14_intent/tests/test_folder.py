"""Folder tests of minds14_intent (run: ``python -m pytest "$(yavih bench path minds14_intent)/tests" -q -p no:cacheprovider``).

What nothing else checks (``yavih bench lint``, run once per folder by the repository, covers the layout, the yaml,
the hashes, the conformance fixture and the README.md / setup.md structure):

* the frozen facts: rows per (language, fold) split, columns and charsets, the 14-intent vocabulary, the smoke rows,
  the curation sums, the pins shared by ``make_manifest.py``, the prepare steps and ``benchmark.yaml``;
* the folds: every row's split is the test fold of MAEB's ``KFold(5, shuffle=True, random_state=42)`` over its
  language's rows (``make_manifest.kfold_test_folds`` on ``lang_row``, checked against scikit-learn when installed);
  ``make_manifest.py --no-media --check`` on the pinned archive when it is staged;
* the folder's scorer: the 60 (language, fold) pairs, the core ``clf`` scorer otherwise, MAEB's aggregation on
  hand-checked inputs, the conformance population;
* the reader on synthetic 8 kHz mu-law wavs written for a few manifest rows, and the bridge template on what it hands
  over.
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

READOUT = "minds14_intent"
HEADLINE = "acc_lang_mean"
STREAMS = {"audio": "audio"}
LANGUAGES = ["cs-CZ", "de-DE", "en-GB", "es-ES", "fr-FR", "it-IT", "ko-KR", "nl-NL", "pl-PL", "pt-PT", "ru-RU", "zh-CN"]
PER_LANGUAGE = {"cs-CZ": 574, "de-DE": 611, "en-GB": 592, "es-ES": 486, "fr-FR": 539, "it-IT": 696, "ko-KR": 592,
                "nl-NL": 654, "pl-PL": 562, "pt-PT": 604, "ru-RU": 539, "zh-CN": 502}
FOLDS = [f"{lang.lower().replace('-', '_')}_f{k}" for lang in LANGUAGES for k in range(5)]
INTENTS = ["abroad", "address", "app_error", "atm_limit", "balance", "business_loan", "card_issues", "cash_deposit",
           "direct_debit", "freeze", "high_value_payment", "joint_account", "latest_transactions", "pay_bill"]
READINGS = ["a"]
EXTERNAL: list[str] = []
HAS_EVAL = True
COLUMNS = ["clip_id", "label", "split", "rel_path", "language", "lang_row", "smoke"]
INFO_KEYS = ["duration_s", "sample_rate", "n_samples", "channels", "container", "bytes"]


def _fold_sizes(n: int) -> list[int]:
    return [n // 5 + (1 if k < n % 5 else 0) for k in range(5)]


CLIPS = {f"{lang.lower().replace('-', '_')}_f{k}": size
         for lang, n in PER_LANGUAGE.items() for k, size in enumerate(_fold_sizes(n))}


@pytest.fixture
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No site configuration: data roots come only from what a test passes."""
    monkeypatch.setenv("YAVIH_CONFIG", str(tmp_path / "_no_such_config.toml"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("YAVIH_HOME", str(tmp_path / "yavih_home"))
    monkeypatch.delenv("YAVIH_DATA__MINDS14_INTENT__MEDIA_ROOT", raising=False)
    return tmp_path


# ----------------------------------------------------------------------------- yaml + files


def test_sha256_matches(spec: dict):
    F.assert_manifest_hashes(HERE, spec)


def test_splits_assigned_once(spec: dict, rows: list[dict[str, str]]):
    counts = F.assert_splits_assigned_once(spec, rows)
    assert {s: counts[s] for s in CLIPS} == CLIPS == spec["budget"]["clips"]
    assert spec["splits"]["folds"] == FOLDS == list(CLIPS)
    assert spec["splits"]["train"] == spec["splits"]["eval"] == spec["splits"]["unused"] == []


def test_metric_names_resolve(spec: dict):
    """The listed metrics are this folder's (``eval.py`` ``METRICS``) or core metrics of the scorer's family."""
    from yavih.metrics.registry import REGISTRY, allows

    ev = F.load_module(HERE / "eval.py", "minds14_intent_eval_metrics")
    families = ev.SCORER.families()
    assert families == {"minds14_intent", "clf"}
    m = spec["metrics"]
    for name in [*m["list"], *m["floors"], *m["controls"]]:
        assert name in ev.METRICS or (name in REGISTRY and allows(REGISTRY[name], families)), name
    assert spec["scorer"] == READOUT and m["headline"] == HEADLINE
    assert m["chance"] == {"acc_lang_mean": round(1 / len(INTENTS), 6)}
    assert m["ci"] == {"acc_lang_mean": "pooled_binomial"} and m["floors"] == ["acc_lang_mean_floor"]
    assert ev.METRICS["acc_lang_mean_floor"].floor_of == ("acc_lang_mean",)
    assert spec["protocol"]["train_draw"] is None and "holdout_groups" not in spec["protocol"]


def test_yaml_identity(spec: dict):
    ic = spec["input_contract"]
    assert {k: v["kind"] for k, v in spec["fields"].items() if v.get("storage", "file") == "file"} == STREAMS
    assert set(ic["handed_over"]) == set(ic["info"]) == set(STREAMS)
    assert ic["info"]["audio"] == INFO_KEYS and ic["facts"] == [] and ic["materialize"] is None
    assert [e["name"] for e in spec["external"] or []] == EXTERNAL
    assert (HERE / "eval.py").is_file() is HAS_EVAL
    assert spec["obtain"]["tier"] == "auto" and spec["source"]["kind"] == "public_url"


def test_manifest_columns_and_charsets(rows: list[dict[str, str]]):
    assert list(rows[0]) == COLUMNS
    for r in rows:
        m = re.fullmatch(r"([a-z]{2}-[A-Z]{2})\.([A-Z_]+)\.([A-Za-z0-9_.-]+)", r["clip_id"])
        assert m, r["clip_id"]
        assert m[1] == r["language"] and m[2].lower() == r["label"]
        assert r["rel_path"] == f"audio/{m[1]}/{m[2]}/{m[3]}.wav"
        assert r["split"].startswith(r["language"].lower().replace("-", "_") + "_f")
    assert len({r["clip_id"] for r in rows}) == len(rows) == sum(PER_LANGUAGE.values()) == 6951


def test_languages_in_order(rows: list[dict[str, str]]):
    """Languages alphabetical, each language's rows in csv order (``lang_row`` 0, 1, 2, ...)."""
    langs = list(dict.fromkeys(r["language"] for r in rows))
    assert langs == LANGUAGES
    for lang in LANGUAGES:
        assert [int(r["lang_row"]) for r in rows if r["language"] == lang] == list(range(PER_LANGUAGE[lang]))


def test_classes_are_the_hf_intents(classes: list[dict[str, str]], rows: list[dict[str, str]]):
    assert [int(c["index"]) for c in classes] == list(range(len(INTENTS)))
    assert [c["name"] for c in classes] == INTENTS
    for lang in LANGUAGES:  # every language holds every intent
        assert {r["label"] for r in rows if r["language"] == lang} == set(INTENTS), lang
    # every fold holds every intent but one: ru-RU fold 2 misses one (a property of MAEB's draw)
    short = {s: len({r["label"] for r in rows if r["split"] == s}) for s in CLIPS}
    assert {s: n for s, n in short.items() if n < len(INTENTS)} == {"ru_ru_f2": 13}


def test_folds_are_maebs_kfold(rows: list[dict[str, str]]):
    """Every row's fold is the KFold(5, shuffle=True, random_state=42) test fold of its index in its language."""
    mm = F.load_module(HERE / "make_manifest.py", "minds14_intent_make_manifest_kfold")
    try:
        from sklearn.model_selection import KFold
    except ImportError:
        KFold = None
    for lang in LANGUAGES:
        mine = [r for r in rows if r["language"] == lang]
        fold = mm.kfold_test_folds(len(mine))
        assert [r["split"] for r in mine] == [mm.split_name(lang, int(fold[int(r["lang_row"])])) for r in mine]
        if KFold is not None:
            ref = np.empty(len(mine), dtype=np.int64)
            for k, (_, te) in enumerate(KFold(n_splits=5, shuffle=True, random_state=42).split(range(len(mine)))):
                ref[te] = k
            assert (ref == fold).all(), lang


def test_smoke_rows(rows: list[dict[str, str]]):
    """Three rows of three intents in every split (180): every language-fold probe trains on 12 rows of several
    intents and scores 3."""
    for split in CLIPS:
        marked = [r for r in rows if r["split"] == split and r["smoke"] == "1"]
        assert len(marked) == 3 and len({r["label"] for r in marked}) == 3, split
    assert {r["smoke"] for r in rows} == {"1", ""}


def test_floor(rows: list[dict[str, str]], classes: list[dict[str, str]]):
    """The number metrics.notes quotes: each fit's train-majority intent on its held-out fold, MAEB's aggregation."""
    order = [c["name"] for c in classes]
    per_lang = []
    for lang in LANGUAGES:
        accs = []
        for k in range(5):
            held = f"{lang.lower().replace('-', '_')}_f{k}"
            tr = Counter(r["label"] for r in rows if r["language"] == lang and r["split"] != held)
            te = [r["label"] for r in rows if r["split"] == held]
            top = max(tr.values())
            majority = min((c for c, n in tr.items() if n == top), key=order.index)
            accs.append(sum(t == majority for t in te) / len(te))
        per_lang.append(np.mean(accs))
        share = max(Counter(r["label"] for r in rows if r["language"] == lang).values()) / PER_LANGUAGE[lang]
        assert 0.04 < share < 0.17, (lang, share)
    assert 0.04 < float(np.mean(per_lang)) < 0.08


def test_curation_sums(spec: dict, rows: list[dict[str, str]]):
    cur = spec["manifest"]["upstream"]["curation"]
    listed = sum(v["listed"] for v in cur["per_split"].values())
    assert listed + sum(cur["excluded"].values()) == cur["total_upstream"] == spec["manifest"]["upstream"]["rows"] == 8168
    assert listed == len(rows) and {s: v["listed"] for s, v in cur["per_split"].items()} == CLIPS
    assert list(cur["excluded"].values()) == [654 + 563]  # en-AU, en-US


def test_pins_agree(spec: dict):
    mm = F.load_module(HERE / "make_manifest.py", "minds14_intent_make_manifest_pins")
    up = spec["manifest"]["upstream"]
    src = spec["source"]["sha256"]
    assert up["sha256"] == mm.TEXT_ZIP_SHA256 == src["MInDS-14/text.zip"]
    assert mm.ARCHIVE_SHA256 == src["MInDS-14.zip"] and mm.ARCHIVE_BYTES == spec["source"]["bytes"]
    assert up["upstream_files"] == {f"{mm.HF_REPO}/data/{mm.ARCHIVE_NAME}": mm.ARCHIVE_SHA256,
                                    "MInDS-14/text.zip": mm.TEXT_ZIP_SHA256,
                                    **{f"text.zip/{n}": s for n, s in mm.CSV_SHA256.items()}}
    assert up["source"] == mm.UPSTREAM_SOURCE and list(mm.FOLDS) == FOLDS and list(mm.INTENTS) == INTENTS
    assert list(mm.LANGUAGES) == LANGUAGES and mm.HF_REVISION in spec["source"]["revision"]
    assert list(up["curation"]["excluded"]) == [mm.EXCLUDED_REASON]
    step1 = (HERE / "prepare" / "01_download.sh").read_text(encoding="utf-8")
    assert f"SHA={mm.ARCHIVE_SHA256}" in step1 and f"REV={mm.HF_REVISION}" in step1
    step2 = F.load_module(HERE / "prepare" / "02_extract.py", "minds14_intent_prepare_02")
    assert step2.ARCHIVE_SHA256 == mm.ARCHIVE_SHA256 and step2.TEXT_ZIP_SHA256 == mm.TEXT_ZIP_SHA256
    assert step2.AUDIO_DIGEST == src["audio.sha256sum"] and step2.N_WAVS == 6951 and list(step2.LANGUAGES) == LANGUAGES
    assert step2.rel_path("cs-CZ~ATM_LIMIT/response_4.wav") == "audio/cs-CZ/ATM_LIMIT/response_4.wav"
    assert step2.rel_path("en-US~FREEZE/x.wav") is None and step2.rel_path("cs-CZ~ABROAD/") is None
    step3 = (HERE / "prepare" / "03_make_manifest.sh").read_text(encoding="utf-8")
    assert spec["manifest"]["sha256"] in step3 and spec["manifest"]["classes_sha256"] in step3


# ----------------------------------------------------------------------------- prepare/


def test_prepare_scripts_present():
    names = sorted(p.name for p in (HERE / "prepare").iterdir() if p.is_file())
    assert names == ["01_download.sh", "02_extract.py", "03_make_manifest.sh"]
    assert all(re.match(r"^\d+_[A-Za-z0-9_.-]+\.(?:sh|py)$", n) for n in names), names


# ----------------------------------------------------------------------------- make_manifest.py


ARCHIVE_ROOT = F.site_root(HERE, "media_root", needs=("MInDS-14.zip",))


def test_make_manifest_check(tmp_path: Path, spec: dict, rows: list[dict[str, str]], capsys: pytest.CaptureFixture):
    """``--no-media --check`` re-derives the committed files from the csvs; here from a directory of csvs that
    carry the committed rows (the transcription columns emptied, so the pinned csv digests are swapped for theirs)."""
    import csv
    import hashlib
    import io

    mm = F.load_module(HERE / "make_manifest.py", "minds14_intent_make_manifest_check")
    meta = tmp_path / "text"
    meta.mkdir()
    pins = {}
    by_lang: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by_lang.setdefault(r["language"], []).append(r)
    for lang in mm.ALL_LANGUAGES:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["filepath", "text_asr", "text_translated", "intent"])
        for r in by_lang.get(lang, []):
            _, intent, stem = r["clip_id"].split(".", 2)
            w.writerow([f"{lang}~{intent}/{stem}.wav", "", "", intent])
        if lang not in by_lang:  # en-AU / en-US: the excluded rows, one intent each
            n = 654 if lang == "en-AU" else 563
            for i in range(n):
                w.writerow([f"{lang}~FREEZE/x{i}.wav", "", "", "FREEZE"])
        data = buf.getvalue().encode("utf-8")
        (meta / f"{lang}.csv").write_bytes(data)
        pins[f"{lang}.csv"] = hashlib.sha256(data).hexdigest()
    mm.CSV_SHA256 = pins
    assert mm.main(["--no-media", "--metadata", str(meta), "--check"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["manifest_sha256"] == spec["manifest"]["sha256"]
    assert report["classes_sha256"] == spec["manifest"]["classes_sha256"]
    assert report["clips"] == CLIPS and report["upstream"]["curation"] == spec["manifest"]["upstream"]["curation"]
    # a changed csv is refused (pinned sha256)
    (meta / "cs-CZ.csv").write_bytes(b"filepath,text_asr,text_translated,intent\n")
    with pytest.raises(SystemExit, match="sha256"):
        mm.main(["--no-media", "--metadata", str(meta), "--check"])


@pytest.mark.skipif(ARCHIVE_ROOT is None, reason="MInDS-14.zip not staged on this machine")
def test_make_manifest_check_staged_archive(spec: dict, capsys: pytest.CaptureFixture):
    mm = F.load_module(HERE / "make_manifest.py", "minds14_intent_make_manifest_staged")
    assert mm.main(["--no-media", "--metadata", str(ARCHIVE_ROOT / "MInDS-14.zip"), "--check"]) == 0
    report = json.loads(capsys.readouterr().out)
    up = {k: v for k, v in spec["manifest"]["upstream"].items() if k in report["upstream"]}
    assert report["upstream"] == up and report["manifest_sha256"] == spec["manifest"]["sha256"]


# ----------------------------------------------------------------------------- the folder's scorer (eval.py)


def test_scorer_is_the_core_clf_on_language_pairs():
    from yavih.readouts import clf
    from yavih.readouts.base import ProbeRefused

    ev = F.load_module(HERE / "eval.py", "minds14_intent_eval_pairs")
    s = ev.SCORER
    assert (s.name, s.family, s.kind, s.version) == ("minds14_intent", "clf", "probe", 1)
    for field in ("label_kinds", "head", "loss", "geometry", "head_families", "losses", "floor_outputs"):
        assert getattr(s, field) == getattr(clf.SCORER, field), field
    assert dict(s.train) == {"lr": 1e-4, "lr_grid": (3e-5, 1e-4, 3e-4), "weight_decay": 1e-4, "max_epochs": 100,
                             "batch_size": 32, "patience": 10, "warmup_fraction": 0.0}
    assert s.score is ev.run_minds14 and s.conformance_population is not None
    pairs = ev.language_pairs(FOLDS)
    assert [t for _, t in pairs] == FOLDS
    assert pairs[0] == (["cs_cz_f1", "cs_cz_f2", "cs_cz_f3", "cs_cz_f4"], "cs_cz_f0")
    assert pairs[-1] == (["zh_cn_f0", "zh_cn_f1", "zh_cn_f2", "zh_cn_f3"], "zh_cn_f4")
    for train, test in pairs:  # a language's probe never sees another language
        assert len(train) == 4 and {f[:-3] for f in train} == {test[:-3]} and test not in train
    with pytest.raises(ProbeRefused):
        ev.language_pairs(["fold0", "fold1"])


def _meta(sizes: dict[str, int]) -> dict:
    return {"folds": {f: {"targets": np.zeros(n, dtype=np.int64)} for f, n in sizes.items()}, "num_classes": 3}


def test_acc_lang_mean_by_hand():
    """Per language the mean of its fold accuracies, then the mean over languages (not a pooled accuracy)."""
    ev = F.load_module(HERE / "eval.py", "minds14_intent_eval_metrics_hand")
    sizes = {"cs_cz_f0": 2, "cs_cz_f1": 4, "de_de_f0": 1}
    targets = np.array([0, 1, 2, 2, 2, 2, 1])
    pred = np.array([0, 1, 2, 0, 0, 0, 0])  # cs f0: 2/2, cs f1: 1/4, de f0: 0/1
    outputs = np.eye(3, dtype=np.float32)[pred]
    meta = _meta(sizes)
    assert ev.language_scores(outputs, targets, {}, meta) == pytest.approx({"cs-CZ": (1.0 + 0.25) / 2, "de-DE": 0.0})
    assert ev.acc_lang_mean(outputs, targets, {}, meta) == pytest.approx(0.3125)
    # a floor's constant class indices score the same way
    assert ev.acc_lang_mean_floor(np.full(7, 2), targets, {}, meta) == pytest.approx(((0.0 + 1.0) / 2 + 0.0) / 2)
    from yavih.metrics import EmptyGroup

    with pytest.raises(EmptyGroup):
        ev.acc_per_language(outputs, targets, {}, meta)  # ten languages have no row
    with pytest.raises(ValueError):
        ev.language_scores(outputs[:5], targets[:5], {}, meta)


def test_acc_per_language_order():
    ev = F.load_module(HERE / "eval.py", "minds14_intent_eval_metrics_order")
    sizes = {f: 1 for f in FOLDS}
    targets = np.zeros(len(FOLDS), dtype=np.int64)
    pred = np.array([0 if f.startswith("zh_cn") else 1 for f in FOLDS])
    got = ev.acc_per_language(np.eye(3, dtype=np.float32)[pred], targets, {}, _meta(sizes))
    assert got == [0.0] * 11 + [1.0]


def test_conformance_population_trains_within_a_language():
    from yavih import Benchmark, conformance

    out = conformance.compute(Benchmark.from_dir(HERE))
    metrics = out["values"]["*"]["metrics"]
    assert metrics["n_folds"] == 60 and len(metrics["acc_per_language"]) == 12
    assert metrics["n_eval"] == 60 * conformance.POPULATION["clf"]["fold"]


# ----------------------------------------------------------------------------- bridge template


def test_bridge_template_describe_keys():
    from yavih import Benchmark
    from yavih.bridge import DESCRIBE_REQUIRED, Bridge

    mod = F.load_module(HERE / "bridge_template.py")
    (cls,) = [v for v in vars(mod).values()
              if isinstance(v, type) and issubclass(v, Bridge) and v.__module__ == mod.__name__]
    d = cls(Benchmark.from_dir(HERE).view(), {}).describe()
    assert set(DESCRIBE_REQUIRED) <= set(d), set(DESCRIBE_REQUIRED) - set(d)
    assert d["reading"] in READINGS and set(d["input"]) <= set(STREAMS) and d["views"] == 1
    assert cls.TEMPORAL == {"rule": "full", "max_s": None, "pad_to_s": None}  # the whole clip (MAEB's wav2vec2 wrapper)


def test_bridge_template_pools_to_fixed_bins():
    mod = F.load_module(HERE / "bridge_template.py", "minds14_intent_template_pool")
    pool = mod.Minds14IntentBridge._pool_bins
    frames = np.arange(10, dtype=np.float32)[:, None]
    assert pool(frames, 1)[:, 0].tolist() == [4.5]
    assert pool(frames, 2)[:, 0].tolist() == [2.0, 7.0]
    assert pool(frames[:3], 8).shape == (8, 1)  # a clip shorter than n_tokens frames still gives n_tokens


# ----------------------------------------------------------------------------- reader smoke on synthetic raw files


SECONDS = [1.5, 3.0, 8.25, 12.0]


def _synthetic_media(root: Path, rels: list[str]) -> None:
    sf = pytest.importorskip("soundfile")
    for rel, sec in zip(rels, SECONDS[: len(rels)], strict=True):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        t = np.arange(int(sec * 8000)) / 8000.0
        sf.write(str(p), (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32), 8000, subtype="ULAW", format="WAV")


def test_reader_smoke_synthetic_raw(isolated: Path):
    """The reader hands over each stored mu-law wav byte for byte with the guaranteed info keys and
    ``meta == {"facts": {}}``; canaries equal their originals."""
    from yavih import Benchmark
    from yavih.sample import RawStream

    m = Benchmark.from_dir(HERE).manifest("ko_kr_f3")
    rels = [m.media[i]["audio"] for i in range(4)]
    media = isolated / "media"
    _synthetic_media(media, rels)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    samples = list(b.reader("ko_kr_f3", rows=range(0, 4), canaries=1))
    assert [s.row for s in samples[:4]] == [0, 1, 2, 3] and len(samples) == 5
    for s, sec in zip(samples[:4], SECONDS, strict=True):
        assert set(s.streams) == {"audio"} and s.meta == {"facts": {}} and s.split == "ko_kr_f3"
        a = s.streams["audio"]
        f = media / m.media[s.row]["audio"]
        assert isinstance(a, RawStream) and a.kind == "audio" and a.name == "audio"
        assert Path(a.path).resolve() == f.resolve() and a.bytes() == f.read_bytes()
        for k in INFO_KEYS:
            assert a.info[k] is not None, k
        assert a.info["sample_rate"] == 8000 and a.info["channels"] == 1 and a.info["container"] == "wav"
        assert a.info["n_samples"] == int(sec * 8000) and a.info["duration_s"] == pytest.approx(sec, abs=1e-3)
        assert a.info["bytes"] == f.stat().st_size
    c = samples[4]
    assert c._canary_of == c.row and c.streams["audio"].bytes() == samples[c.row].streams["audio"].bytes()


def test_reader_to_template_end_to_end(isolated: Path):
    """The template consumes what the reader hands over: the whole clip read, resampled to 16 kHz, N fixed."""
    pytest.importorskip("torchaudio")
    from yavih import Benchmark

    m = Benchmark.from_dir(HERE).manifest("es_es_f1")
    rels = [m.media[i]["audio"] for i in range(3)]
    media = isolated / "media"
    _synthetic_media(media, rels)
    b = Benchmark.from_dir(HERE, data={"media_root": str(media)})
    mod = F.load_module(HERE / "bridge_template.py", "minds14_intent_template_e2e")
    bridge = mod.Minds14IntentBridge(b.view(), {})
    samples = list(b.reader("es_es_f1", rows=range(0, 3)))
    prepared = [bridge.prepare(s) for s in samples]
    for p, sec in zip(prepared, SECONDS[:3], strict=True):
        assert p["wav"].shape[0] == pytest.approx(sec * 16000, abs=2)
        assert p["used"] == {"audio": {"samples": [[0, int(sec * 8000)]], "pad": [0, 0]}}
    feats, pos, used = F.encode_prepared(bridge, samples)
    assert np.asarray(feats).shape == (3, 8, 1) and pos is None and len(used) == 3
