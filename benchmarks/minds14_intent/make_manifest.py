#!/usr/bin/env python
"""Freeze the yavih ``minds14_intent`` manifest: MAEB's ``MInDS14`` task, 12 language subsets in 5 folds each.

Protocol source: MAEB (mteb @ ``9ce1378a8cc2c92d68a8caf54f138f79de02cba7``,
``mteb/tasks/classification/multilingual/m_in_ds14.py``): the 12 subsets of ``EVAL_LANGS_MAP`` (en-AU and en-US are
in the dataset and not evaluated), label ``intent_class`` (14 intents), ``is_cross_validation = True``,
``n_splits = 5``; ``mteb/abstasks/classification.py`` ``_evaluate_subset_cross_validation`` splits each subset on its
own with ``KFold(n_splits=5, shuffle=True, random_state=42)`` (the task seed, ``mteb/abstasks/abstask.py``) over the
subset's row order. MAEB reads ``mteb/minds14-multilingual`` @ ``58d73d2c``, whose rows are, language by language and
in order, the rows of the original release's ``text.zip/<lang>.csv`` (checked when this folder was written: same
paths, same intents, all 8 168 rows). So the folds are re-derived here from PolyAI's csvs with :func:`kfold_test_folds`,
a copy of scikit-learn's ``KFold`` test-fold iterator (below).

Inputs (read-only): ``text.zip`` of PolyAI's original release (``MInDS-14.zip`` @ ``PolyAI/minds14`` revision
``75900a7c6f93f014f25b50d16596a6da89add3a5``, ``data/MInDS-14.zip``, 471 355 396 B, sha256 ``595c040b…``; the inner
``MInDS-14/text.zip``, 469 800 B, sha256 ``4aa76a05…``), read from ``MInDS-14.zip``, from ``text.zip`` or from a
directory holding the 14 extracted csvs (each pinned by sha256, ``CSV_SHA256``); unless ``--no-media``, the 6 951
wavs ``<media_root>/audio/<lang>/<INTENT>/<file>.wav`` that ``yavih bench prepare minds14_intent 02`` extracts
(presence and header facts: WAV, 8 kHz, mono).

Rows: the 12 evaluated languages in alphabetical order (the csv names), each language's rows in csv order (the
HF builder's reader: ``csv.reader(skipinitialspace=True)``, header skipped). ``clip_id`` = ``<lang>.<INTENT>.<file
stem>``; ``label`` = the intent in lower case (the HF builder's ``intent_class`` names, ``classes.csv`` in its
``ClassLabel`` order, so a class index is MAEB's ``intent_class``); ``split`` = ``<lang>_f<k>`` (the language in lower
case with ``_``, ``k`` = the KFold test fold 0..4 that holds the row within its language); ``rel_path`` =
``audio/<lang>/<INTENT>/<file>.wav`` (the archive's ``<lang>~<INTENT>/`` directory with ``~`` as ``/``: a manifest media
path admits no ``~``); extra ``language`` (the csv's language code) and ``lang_row`` (the row's 0-based index in its
language's csv: the index KFold splits, MAEB's parquet row); ``smoke`` = the rows of the smoke run
(``yavih.freeze.smoke_marks``, by class: the first rows of three intents in every fold of every language, 180 rows).
The transcriptions and English translations in the csvs are not copied: nothing but the audio is handed over.

Curation: en-AU (654 rows) and en-US (563) are excluded (MAEB does not evaluate them); no train draw, no cap: each
(language, fold) probe trains on every row of the four other folds of its language.

Outputs, byte-identical on re-run: ``manifest.csv.gz`` (gzip ``mtime=0``, no file name), ``classes.csv``, and the
``manifest.upstream`` block printed as JSON on stdout (paste into ``benchmark.yaml``).

Usage::

    yavih bench prepare minds14_intent 01        # download MInDS-14.zip (0.47 GB)
    yavih bench prepare minds14_intent 02        # extract the csvs and the 6 951 wavs
    python "$(yavih bench path minds14_intent)/make_manifest.py" --media-root "$(yavih config get minds14_intent.media_root)"
    python "$(yavih bench path minds14_intent)/make_manifest.py" --check     # re-derive, compare, write nothing
    python "$(yavih bench path minds14_intent)/make_manifest.py" --no-media --metadata text.zip --check

``--media-root`` defaults to the configured ``[data.minds14_intent] media_root``
(``YAVIH_DATA__MINDS14_INTENT__MEDIA_ROOT``); ``--metadata`` defaults to ``<media_root>/MInDS-14.zip``.
``--no-media`` re-freezes from ``--metadata`` alone (no wav read). ``--check`` exits 1 when the re-derived
``manifest.csv.gz`` or ``classes.csv`` differs from the committed files. Writing rewrites the folder, so run it in a
git checkout of https://github.com/Bizilizi/yavih; ``yavih bench prepare minds14_intent 03`` runs the full
re-freeze with ``bench verify``.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from yavih import config
from yavih.freeze import csv_bytes, gzip_bytes, smoke_marks, write_if_changed

HERE = Path(__file__).resolve().parent

HF_REPO = "PolyAI/minds14"
HF_REVISION = "75900a7c6f93f014f25b50d16596a6da89add3a5"
ARCHIVE_NAME = "MInDS-14.zip"
ARCHIVE_BYTES = 471355396
ARCHIVE_SHA256 = "595c040b4c5fba0cfa55138f4954ef68ee4d38bad2bb46d620feb75b40f476fc"
TEXT_ZIP_SHA256 = "4aa76a05fa8a8aeb1301e7dd8148031e7948516a82b9e990409c46bd0fff9316"
CSV_SHA256 = {
    "cs-CZ.csv": "2384f4a7261887de729ae70ecc0c10b3b515138a637dad0ca4134870368b3d4a",
    "de-DE.csv": "bcd84fe869ce36fd361c48c7fbee4f6cf2fdab0f9879098c95773a8d1db81722",
    "en-AU.csv": "d57205737b780e74c1ffa12f8c673cccc06488f9870d60551c43ea33ec48375d",
    "en-GB.csv": "71e84a1cf4d1dd889fcf972070a8c35e4bbe004523d0a5a22e01994017777c19",
    "en-US.csv": "f070ae9f3ff1d02362dd3e253800c4d55a5c5d1079f0ff3247f2956d8a5e8f68",
    "es-ES.csv": "ea8a6768fe30f87a183af92ca8afbe45d871f40f232a7ba396f8f59cb2fc54cd",
    "fr-FR.csv": "ca7003195b38369d9aeda9f7364930ba06e411c3746c62c87372081e08bf74cc",
    "it-IT.csv": "8af6a633bb2871a95614b493328181c9fa1abfddb465d0223c0047b06d6e6f1f",
    "ko-KR.csv": "ffaa30b94e0348ba4868a03e3fdfdc5d4aa96d7058e074b9b12f43cd3369c741",
    "nl-NL.csv": "449c91f67b74a12230e11e84ef0cf98e2cf894a1ecfdcb602a2567d3506df295",
    "pl-PL.csv": "c7f747d7bc95f59188fa1dcdf8f31651824893ea9183304d7c07ed6f796f8356",
    "pt-PT.csv": "740802be613abfebd02b7a596ab4b4ffe793e8288f404c1b348d69080da6d2e5",
    "ru-RU.csv": "653bd389863e26064981a4ecf292568282198a3e2239075ec8e9152698f531a4",
    "zh-CN.csv": "e91234356df08eab4f4547a567b3511ac81ed2b5a8ffb44ca63424b77fe0a163",
}
ALL_LANGUAGES = tuple(n[:-4] for n in CSV_SHA256)
#: MAEB's ``EVAL_LANGS_MAP`` (m_in_ds14.py), here in alphabetical order.
LANGUAGES = ("cs-CZ", "de-DE", "en-GB", "es-ES", "fr-FR", "it-IT", "ko-KR", "nl-NL", "pl-PL", "pt-PT", "ru-RU", "zh-CN")
#: The HF builder's ``intent_class`` ClassLabel names (PolyAI/minds14 minds14.py), the index order of ``classes.csv``.
INTENTS = ("abroad", "address", "app_error", "atm_limit", "balance", "business_loan", "card_issues", "cash_deposit",
           "direct_debit", "freeze", "high_value_payment", "joint_account", "latest_transactions", "pay_bill")
N_SPLITS = 5            # mteb AbsTaskClassification n_splits (MInDS14Classification: 5)
SEED = 42               # mteb AbsTask seed, KFold(random_state=self.seed)
TOTAL_UPSTREAM = 8168
LISTED = 6951
SAMPLE_RATE = 8000
SMOKE_PER_FOLD = 3
EXCLUDED_REASON = "en-AU / en-US: in the dataset, not among MAEB's 12 evaluated subsets (m_in_ds14.py EVAL_LANGS_MAP)"
LEAKAGE_AGAINST = ("speakers across folds: MInDS-14 publishes no speaker ids, so overlap cannot be checked; "
                   "MAEB's KFold is drawn over rows")
UPSTREAM_SOURCE = (f"{HF_REPO} @ {HF_REVISION[:7]} data/{ARCHIVE_NAME}: MInDS-14/text.zip, the 14 <lang>.csv "
                   "(filepath, text_asr, text_translated, intent)")

MANIFEST_COLUMNS = ["clip_id", "label", "split", "rel_path", "language", "lang_row", "smoke"]
CLASSES_COLUMNS = ["index", "name"]


def split_name(lang: str, k: int) -> str:
    """``cs-CZ``, fold 0 -> ``cs_cz_f0``."""
    return f"{lang.lower().replace('-', '_')}_f{k}"


FOLDS = tuple(split_name(lang, k) for lang in LANGUAGES for k in range(N_SPLITS))


# Copied from scikit-learn (https://github.com/scikit-learn/scikit-learn @ 1.9.0,
# sklearn/model_selection/_split.py, KFold._iter_test_indices with check_random_state(int) = RandomState(int)),
# BSD-3-Clause, (c) the scikit-learn developers. Changed: a plain function of (n_samples, n_splits, seed) that
# returns the test fold of every index instead of yielding the test indices; no sklearn import. MAEB calls
# KFold(n_splits=5, shuffle=True, random_state=42).split(range(num_samples)) per language subset.
def kfold_test_folds(n_samples: int, n_splits: int = N_SPLITS, seed: int = SEED) -> np.ndarray:
    """``fold[i]`` = the KFold test fold (0-based) holding index ``i``."""
    indices = np.arange(n_samples)
    np.random.RandomState(seed).shuffle(indices)
    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=int)
    fold_sizes[: n_samples % n_splits] += 1
    fold = np.empty(n_samples, dtype=np.int64)
    current = 0
    for k, fold_size in enumerate(fold_sizes):
        start, stop = current, current + fold_size
        fold[indices[start:stop]] = k
        current = stop
    return fold


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csvs(path: Path, log) -> dict[str, bytes]:
    """``{<lang>.csv: bytes}`` of the 14 csvs, from ``MInDS-14.zip``, ``text.zip`` or a directory of the csvs."""
    if not path.exists():
        raise SystemExit(f"{path} not found: the manifest is derived from text.zip of {ARCHIVE_NAME} "
                         f"(https://huggingface.co/datasets/{HF_REPO}, revision {HF_REVISION})")
    if path.is_dir():
        found = {n: (path / n).read_bytes() for n in CSV_SHA256 if (path / n).is_file()}
        log(f"{path}: {len(found)} csvs")
    else:
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha == ARCHIVE_SHA256:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                data = z.read("MInDS-14/text.zip")
            sha = hashlib.sha256(data).hexdigest()
            log(f"{path.name}: the pinned {ARCHIVE_NAME}; reading MInDS-14/text.zip")
        if sha != TEXT_ZIP_SHA256:
            raise SystemExit(f"{path} has sha256 {sha}: expected {ARCHIVE_NAME} ({ARCHIVE_SHA256}) or its text.zip "
                             f"({TEXT_ZIP_SHA256})")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            found = {n: z.read(n) for n in CSV_SHA256 if n in z.namelist()}
    missing = sorted(set(CSV_SHA256) - set(found))
    if missing:
        raise SystemExit(f"{path}: missing {missing}")
    for name, data in found.items():
        sha = hashlib.sha256(data).hexdigest()
        if sha != CSV_SHA256[name]:
            raise SystemExit(f"{name} has sha256 {sha}, expected {CSV_SHA256[name]}")
    return found


def parse_csv(lang: str, data: bytes) -> list[dict[str, str]]:
    """One language's rows, as the HF builder reads them (``csv.reader(skipinitialspace=True)``, header skipped)."""
    reader = csv.reader(io.StringIO(data.decode("utf-8")), delimiter=",", skipinitialspace=True)
    header = next(reader)
    if header != ["filepath", "text_asr", "text_translated", "intent"]:
        raise SystemExit(f"{lang}.csv: header {header}")
    out = []
    for row in reader:
        filepath, _, _, intent = row
        folder, name = filepath.split("/")
        lang_dir, intent_dir = folder.split("~")
        if lang_dir != lang or intent_dir != intent or not name.endswith(".wav") or intent.lower() not in INTENTS:
            raise SystemExit(f"{lang}.csv: unexpected row {filepath!r}, {intent!r}")
        out.append({"intent": intent, "stem": name[:-4], "filepath": filepath})
    return out


def wav_facts(path: str) -> tuple[int, int, int, str]:
    """``(frames, sample_rate, channels, format)`` of one wav (header only)."""
    import soundfile as sf

    i = sf.info(path)
    return i.frames, i.samplerate, i.channels, i.format


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--media-root", type=Path, default=None,
                   help="the staged copy (MInDS-14.zip, audio/<lang>/<INTENT>/*.wav); default the configured [data.minds14_intent] media_root")
    p.add_argument("--metadata", type=Path, default=None,
                   help="MInDS-14.zip, its text.zip, or a directory of the 14 csvs; default <media-root>/MInDS-14.zip")
    p.add_argument("--no-media", action="store_true", help="read no wav: no presence or header checks")
    p.add_argument("--out", type=Path, default=HERE, help="benchmark folder to write (default: this folder)")
    p.add_argument("--check", action="store_true", help="re-derive and compare against the committed manifest.csv.gz and classes.csv; write nothing")
    p.add_argument("--workers", type=int, default=4, help="threads reading wav headers")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    log = lambda m: print(f"[make_manifest minds14_intent] {m}", file=sys.stderr)  # noqa: E731
    if args.no_media and args.metadata is None:
        raise SystemExit("--no-media needs --metadata (MInDS-14.zip, its text.zip, or a directory of the 14 csvs)")
    media_root = None
    if not args.no_media:
        try:
            media_root = config.folder_root(HERE, "media_root", args.media_root)
        except config.ConfigError as e:
            raise SystemExit(f"pass --media-root or configure the MInDS-14 staging directory: {e}") from None
    csvs = read_csvs(args.metadata or (media_root / ARCHIVE_NAME), log)

    # 1. the 14 csvs; the 12 evaluated languages, each split by KFold over its own row order.
    per_lang = {lang: parse_csv(lang, csvs[f"{lang}.csv"]) for lang in ALL_LANGUAGES}
    total = sum(len(v) for v in per_lang.values())
    excluded = sum(len(v) for lang, v in per_lang.items() if lang not in LANGUAGES)
    if total != TOTAL_UPSTREAM:
        raise SystemExit(f"{total} csv rows, expected {TOTAL_UPSTREAM}")
    derived = []
    for lang in LANGUAGES:
        fold = kfold_test_folds(len(per_lang[lang]))
        for i, r in enumerate(per_lang[lang]):
            derived.append({**r, "lang": lang, "row": i, "split": split_name(lang, int(fold[i]))})
    if len(derived) != LISTED or len(derived) + excluded != total:
        raise SystemExit(f"{len(derived)} rows listed + {excluded} excluded, expected {LISTED} + {TOTAL_UPSTREAM - LISTED}")
    counts = Counter(r["split"] for r in derived)
    classes_per_fold = {f: len({r["intent"] for r in derived if r["split"] == f}) for f in FOLDS}
    log(f"{total} rows in {len(ALL_LANGUAGES)} csvs; {len(derived)} in the 12 evaluated languages; folds of "
        f"{min(counts.values())} to {max(counts.values())} rows; folds missing an intent: "
        f"{ {f: n for f, n in classes_per_fold.items() if n < len(INTENTS)} }")

    # 2. media: presence and header facts of the 6 951 wavs.
    def rel(r: dict) -> str:
        return f"audio/{r['lang']}/{r['intent']}/{r['stem']}.wav"

    per_split = {f: {"listed": counts[f], "staged": counts[f], "missing": 0} for f in FOLDS}
    if args.no_media:
        log("--no-media: presence assumed (staged == listed), no header read")
    else:
        paths = [media_root / rel(r) for r in derived]
        absent = [i for i, p in enumerate(paths) if not p.is_file()]
        if absent:
            raise SystemExit(f"{len(absent)} wavs missing (e.g. {paths[absent[0]]}): run `yavih bench prepare minds14_intent 01` and `02`")
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            facts = list(pool.map(wav_facts, [str(p) for p in paths]))
        headers = Counter((rate, ch, fmt) for _, rate, ch, fmt in facts)
        if set(headers) != {(SAMPLE_RATE, 1, "WAV")}:
            raise SystemExit(f"wav headers {dict(headers)}: every MInDS-14 wav must be an 8 kHz mono WAV")
        secs = np.array([f[0] for f in facts]) / SAMPLE_RATE
        log(f"wavs: {dict(headers)}; {secs.min():.3f} to {secs.max():.3f} s (median {np.median(secs):.2f}); "
            f"{sum(p.stat().st_size for p in paths)} B")

    # 3. manifest.csv.gz + classes.csv.
    splits = [r["split"] for r in derived]
    smoke = smoke_marks(splits, [[r["intent"]] for r in derived], at_least=SMOKE_PER_FOLD, at_most=SMOKE_PER_FOLD)
    rows_out = [[f"{r['lang']}.{r['intent']}.{r['stem']}", r["intent"].lower(), r["split"], rel(r), r["lang"],
                 str(r["row"]), s] for r, s in zip(derived, smoke, strict=True)]
    manifest_data = csv_bytes(MANIFEST_COLUMNS, rows_out)
    classes_data = csv_bytes(CLASSES_COLUMNS, [[str(i), name] for i, name in enumerate(INTENTS)])
    manifest_sha = hashlib.sha256(manifest_data).hexdigest()
    classes_sha = hashlib.sha256(classes_data).hexdigest()
    if args.check:
        committed_m = gzip.decompress((HERE / "manifest.csv.gz").read_bytes())
        committed_c = (HERE / "classes.csv").read_bytes()
        ok = committed_m == manifest_data and committed_c == classes_data
        log(f"--check: manifest {'identical' if committed_m == manifest_data else 'DIFFERS'}, "
            f"classes {'identical' if committed_c == classes_data else 'DIFFERS'}")
    else:
        out = Path(args.out)
        for name, data in (("manifest.csv.gz", gzip_bytes(manifest_data)), ("classes.csv", classes_data)):
            log(f"{name}: {'written' if write_if_changed(out / name, data) else 'unchanged'}")
        ok = True
    upstream = {
        "source": UPSTREAM_SOURCE,
        "sha256": TEXT_ZIP_SHA256,
        "rows": TOTAL_UPSTREAM,
        "upstream_files": {f"{HF_REPO}/data/{ARCHIVE_NAME}": ARCHIVE_SHA256, "MInDS-14/text.zip": TEXT_ZIP_SHA256,
                           **{f"text.zip/{n}": s for n, s in CSV_SHA256.items()}},
        "curation": {
            "total_upstream": TOTAL_UPSTREAM,
            "per_split": per_split,
            "excluded": {EXCLUDED_REASON: excluded},
            "short_clips": 0,
            "leakage_audit": {"against": LEAKAGE_AGAINST, "excluded": 0},
        },
    }
    print(json.dumps({"manifest_sha256": manifest_sha, "classes_sha256": classes_sha, "clips": {f: counts[f] for f in FOLDS},
                      "upstream": upstream}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
