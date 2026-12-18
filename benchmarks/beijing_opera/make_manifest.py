#!/usr/bin/env python
"""Freeze the yavih ``beijing_opera`` manifest: Beijing Opera percussion strokes in HEAR 2021's five folds.

Protocol source: HEAR 2021's secret task ``beijing_opera`` (hear-preprocess @ ``610d864``, v2021.1.1,
``hearpreprocess/secrettasks/hearsecrettasks/beijing_opera.py``, task version ``v1.0-hear2021``:
``split_mode: new_split_kfold``, ``nfolds: 5``, scene, multiclass, primary score ``top1_acc``). Its one input is
the Zenodo archive of the dataset's authors, ``beijing_opera_percussion_instrument_1.0.zip`` (record 1285212,
DOI 10.5281/zenodo.1285212, CC BY 4.0, 33 024 594 B, md5 ``51dc70d02a06b9d96befadf320a6996f`` as both Zenodo and
HEAR's task config list it, sha256 ``c92f92e5…``). The folds are re-derived here from the archive's file names with
the copied hear-preprocess code of ``hear_split.py``, and ``--hear-archive`` compares them with HEAR's own fold
files, clip by clip: run on 2026-12-17 on HEAR's archive (md5 checked against Zenodo's listing), all 236 clips are
in HEAR's fold with HEAR's label (48 / 47 / 47 / 47 / 47), none missing or extra. The steps:

1. every ``beijing_opera_percussion_instrument_1.0/*.wav`` of the archive, in the archive's member order (the
   folder entry and ``_readme_and_license.txt`` are not clips): 236 strokes, file names
   ``<freesound id>__ajaysm__<class>-<n>.wav``;
2. HEAR's label (``name.split("__")[-1].split("-")[-2]``: ``bangu`` 59, ``daluo`` 50, ``naobo`` 62, ``xiaoluo``
   65) and HEAR's split key (the file stem, unique);
3. HEAR's ``split_k_folds``: the sorted stems shuffled with ``random.Random("split_k_folds")``, ``np.array_split``
   into ``fold00`` … ``fold04`` (48 / 47 / 47 / 47 / 47; every fold holds all four classes, 5 to 20 strokes each,
   with the first seed).

Inputs (all read-only): ``<media_root>/beijing_opera_percussion_instrument_1.0.zip`` (or ``--metadata``; its
sha256 is pinned and another file is refused) and, unless ``--no-media``, the 236 unpacked wavs
``<media_root>/beijing_opera_percussion_instrument_1.0/<stem>.wav`` (presence and header facts: 44.1 kHz, mono,
32-bit float; the one pair of strokes whose decoded samples are identical, ``DUPLICATE_AUDIO``; and the strokes
longer than HEAR's 4.77 s, ``LONG_STROKES``).

Rows, in archive order: ``clip_id`` = the file stem; ``labels`` = HEAR's class; ``split`` = the HEAR fold;
``rel_path`` = ``beijing_opera_percussion_instrument_1.0/<stem>.wav``; extra ``freesound_id`` (the number before the
first ``__``, the stroke's page ``https://freesound.org/s/<id>/``); ``smoke`` = the smoke run's rows
(``yavih.freeze.smoke_marks``: the first stroke of each class and the first stroke longer than 4.77 s,
``LONG_STROKES``, in each fold, 25 rows). ``classes.csv`` = the four
classes in HEAR's ``labelvocabulary.csv`` order (sorted). No exclusion, no train draw: every row of the four other
folds trains each fold's probe.

Outputs, byte-identical on re-run: ``manifest.csv.gz`` (gzip ``mtime=0``, no file name), ``classes.csv``, and the
``manifest.upstream`` block printed as JSON on stdout (paste into ``benchmark.yaml``; ``tests/test_folder.py``
re-checks the sums).

Usage::

    yavih bench prepare beijing_opera 01        # download and unpack the archive (0.03 GB)
    python "$(yavih bench path beijing_opera)/make_manifest.py" --media-root "$(yavih config get beijing_opera.media_root)"
    python "$(yavih bench path beijing_opera)/make_manifest.py" --check     # re-derive, compare, write nothing
    python "$(yavih bench path beijing_opera)/make_manifest.py" --no-media --metadata beijing_opera_percussion_instrument_1.0.zip --check

Cross-check against HEAR's task (writes nothing; needs neither the media nor the archive)::

    curl -L -o hear2021-beijing_opera-v1.0-hear2021-full-48000.tar.gz \\
        "https://zenodo.org/records/6332517/files/hear2021-beijing_opera-v1.0-hear2021-full-48000.tar.gz?download=1"
    python "$(yavih bench path beijing_opera)/make_manifest.py" --hear-archive hear2021-beijing_opera-v1.0-hear2021-full-48000.tar.gz

It reads ``tasks/beijing_opera-v1.0-hear2021-full/fold00.json`` … ``fold04.json`` (``{"<stem>.wav": [label]}``),
``labelvocabulary.csv`` and ``task_metadata.json`` from HEAR's archive (36 MB; streamed, nothing extracted; an
extracted copy works too), checks the archive's md5 against Zenodo's listing (and the pinned sha256 of the archive
and of each task file, ``HEAR_TASK_SHA256``), and exits 0 only when every ``clip_id`` of the committed manifest is
in HEAR's fold ``split`` with HEAR's label ``labels``, with no file missing or extra, and HEAR's label vocabulary is
``classes.csv`` in the same order. Should the folds ever disagree, HEAR's published fold files are the protocol:
freeze the manifest from them instead. The folder test ``test_hear_archive_staged`` runs the same check when the
archive is at ``<media_root>/hear/``.

``--media-root`` defaults to the configured ``[data.beijing_opera] media_root``
(``YAVIH_DATA__BEIJING_OPERA__MEDIA_ROOT``). ``--no-media`` re-freezes from ``--metadata`` (the archive) alone,
reading no unpacked wav. ``--check`` exits 1 when the re-derived ``manifest.csv.gz`` or ``classes.csv`` differs from
the committed files. Writing rewrites the folder, so run it in a git checkout of https://github.com/Bizilizi/yavih
installed with ``pip install -e``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from yavih import config
from yavih.freeze import csv_bytes, gzip_bytes, smoke_marks, write_if_changed

HERE = Path(__file__).resolve().parent

TOTAL_UPSTREAM = 236            # beijing_opera_percussion_instrument_1.0/*.wav in the archive
CLASSES = ("bangu", "daluo", "naobo", "xiaoluo")   # HEAR's labelvocabulary.csv order (sorted)
PER_CLASS = {"bangu": 59, "daluo": 50, "naobo": 62, "xiaoluo": 65}
FOLDS = ("fold00", "fold01", "fold02", "fold03", "fold04")
FOLD_SIZES = {"fold00": 48, "fold01": 47, "fold02": 47, "fold03": 47, "fold04": 47}
SAMPLE_RATE = 44100
SUBTYPE = "FLOAT"               # 32-bit IEEE float RIFF wavs, mono

ARCHIVE_NAME = "beijing_opera_percussion_instrument_1.0.zip"
ARCHIVE_DIR = "beijing_opera_percussion_instrument_1.0"
ARCHIVE_URL = "https://zenodo.org/records/1285212/files/beijing_opera_percussion_instrument_1.0.zip"
ARCHIVE_MD5 = "51dc70d02a06b9d96befadf320a6996f"     # Zenodo's listing = hear-preprocess beijing_opera.py download_urls
ARCHIVE_SHA256 = "c92f92e516bd8b5fa0234b6bd61c7b4edf88c0f4e15d01bc7e3ae89ba1d52d42"
ARCHIVE_BYTES = 33024594
UPSTREAM_SOURCE = "Zenodo 1285212 beijing_opera_percussion_instrument_1.0.zip (md5 51dc70d02a06b9d96befadf320a6996f)"

# Two strokes whose wav files differ (header bytes) but whose decoded samples are identical (95 744 float32 samples
# each): checked on the staged media unless --no-media. HEAR keeps both, so does the manifest.
DUPLICATE_AUDIO = ("222217__ajaysm__daluo-30", "222218__ajaysm__daluo-31")

# The 12 strokes longer than HEAR's 4.77 s (``hear_split.generic_task_config["sample_duration"]``; every fold holds
# one to four): HEAR trims them, every other stroke is zero-padded. One per fold is a smoke row, so a smoke run meets
# both branches of the default input rule and a frame-wise bridge has tokens that are not padding in every row.
# Checked against the staged wavs' headers unless --no-media.
LONG_STROKES = frozenset({
    "222192__ajaysm__daluo-05", "222194__ajaysm__daluo-07", "222228__ajaysm__daluo-41", "222230__ajaysm__daluo-43",
    "222231__ajaysm__daluo-44", "222233__ajaysm__daluo-46", "222245__ajaysm__naobo-09", "222246__ajaysm__naobo-10",
    "222247__ajaysm__naobo-11", "222248__ajaysm__naobo-12", "222249__ajaysm__naobo-13", "222266__ajaysm__naobo-30",
})

# HEAR's published task (``--hear-archive``): Zenodo record 6332517 (version 2021.3, 2022-01-21) lists this file
# at 36 433 633 B with this md5.
HEAR_ARCHIVE_NAME = "hear2021-beijing_opera-v1.0-hear2021-full-48000.tar.gz"
HEAR_ARCHIVE_MD5 = "33421c23e26151fe93ef6b312f87c8ec"
HEAR_ARCHIVE_BYTES = 36433633
HEAR_ARCHIVE_URL = f"https://zenodo.org/records/6332517/files/{HEAR_ARCHIVE_NAME}"
HEAR_ARCHIVE_SHA256 = "6e14c2512cde531961d81bd5c4c7f7ad1e1d8475b66206698755e4d2a61c4f1e"
HEAR_TASK_DIR = "beijing_opera-v1.0-hear2021-full"   # hear-preprocess FinalCombine: tasks/<task>-<version>-<mode>/
HEAR_TASK_FILES = (*(f"{f}.json" for f in FOLDS), "labelvocabulary.csv", "task_metadata.json")
# sha256 of the task files inside that archive (read 2026-12-17; they agree with the manifest, 236 of 236 clips)
HEAR_TASK_SHA256 = {
    "fold00.json": "5546719c63cb529de538494505af209a4236716b88b9d59a8f5f4c254abcfdd3",
    "fold01.json": "5878ebc7d3f612480edb8e6710932dde593f0be384c4f9c02bf46f121d6dcf61",
    "fold02.json": "3cf6b2b7a689f64215ee1da7c24097ae0890f534c7eb6a42d10338dcebf02a82",
    "fold03.json": "3dc488c71a48065e2fc6932ce32e2dd2b8e4885090056c55dc04b4a92e724648",
    "fold04.json": "10d12be77362fdcf91696c9023576212488a52a9e6c207de191aec69bcf0d335",
    "labelvocabulary.csv": "ef28b206b9fa2786f6ba6cf17880f4ff2cb243ad34fad2384828f807d04a6bc7",
    "task_metadata.json": "7665da01b73cb1456f250eec3ba8e0a434895376543a56bcda0c52d6b48de0dd",
}
# manifest.upstream.upstream_files entries of the cross-check (read by --hear-archive, not by the freeze)
HEAR_UPSTREAM_FILES = {f"zenodo/6332517/{HEAR_ARCHIVE_NAME}": HEAR_ARCHIVE_SHA256,
                       **{f"hear2021/{HEAR_TASK_DIR}/{n}": s for n, s in HEAR_TASK_SHA256.items()}}

MANIFEST_COLUMNS = ["clip_id", "labels", "split", "rel_path", "freesound_id", "smoke"]
CLASSES_COLUMNS = ["index", "name"]


def _sibling(name: str):
    path = HERE / name
    spec = importlib.util.spec_from_file_location(f"beijing_opera_make_manifest_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hear_split = _sibling("hear_split.py")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_archive(path: Path) -> list[str]:
    """The archive's ``beijing_opera_percussion_instrument_1.0/*.wav`` names in member order (HEAR's ``glob("*.wav")``
    of that folder: direct children only)."""
    with zipfile.ZipFile(path) as z:
        return [n for n in z.namelist() if n.startswith(ARCHIVE_DIR + "/") and n.endswith(".wav") and n.count("/") == 1]


def wav_facts(path: str) -> tuple[int, int, str]:
    """``(sample_rate, channels, subtype)`` of one wav, from its header."""
    import soundfile as sf

    i = sf.info(path)
    return i.samplerate, i.channels, i.subtype


def wav_seconds(path: str) -> float:
    """``frames / samplerate`` of one wav, from its header."""
    import soundfile as sf

    i = sf.info(path)
    return i.frames / i.samplerate


def same_samples(a: str, b: str) -> bool:
    import numpy as np
    import soundfile as sf

    x, _ = sf.read(a, dtype="float32", always_2d=True)
    y, _ = sf.read(b, dtype="float32", always_2d=True)
    return x.shape == y.shape and bool(np.array_equal(x, y))


def read_hear_task(path: Path) -> tuple[dict[str, bytes], dict | None]:
    """The fold files of HEAR's published task, from its ``.tar.gz`` (streamed, nothing extracted) or an extracted
    copy (the task directory or any directory above it). Returns ``({file name: bytes}, {"bytes", "md5", "sha256"}
    of the archive, or None for a directory)``."""
    import tarfile

    found: dict[str, bytes] = {}
    if path.is_dir():
        task_dir = path if (path / "fold00.json").is_file() else None
        if task_dir is None:
            hits = sorted(path.glob(f"**/{HEAR_TASK_DIR}"))
            if len(hits) != 1:
                raise SystemExit(f"{path}: expected one {HEAR_TASK_DIR}/ directory below it, found {len(hits)}")
            task_dir = hits[0]
        for name in HEAR_TASK_FILES:
            if (task_dir / name).is_file():
                found[name] = (task_dir / name).read_bytes()
        digests = None
    else:
        md5, sha = hashlib.md5(), hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                md5.update(chunk)
                sha.update(chunk)
        digests = {"bytes": path.stat().st_size, "md5": md5.hexdigest(), "sha256": sha.hexdigest()}
        with tarfile.open(path, mode="r|gz") as tar:
            for member in tar:
                p = Path(member.name)
                if member.isfile() and p.parent.name == HEAR_TASK_DIR and p.name in HEAR_TASK_FILES:
                    found[p.name] = tar.extractfile(member).read()
                    if len(found) == len(HEAR_TASK_FILES):
                        break
    missing = [n for n in HEAR_TASK_FILES[:len(FOLDS)] if n not in found]
    if missing:
        raise SystemExit(f"{path}: no {', '.join(missing)} in {HEAR_TASK_DIR}/ (is this HEAR's beijing_opera task?)")
    return found, digests


def compare_hear_folds(rows: list[dict[str, str]], hear: dict[str, dict[str, list]], vocab: list[str]) -> dict:
    """Compare the manifest's ``clip_id`` -> (``split``, ``labels``) with HEAR's fold files
    (``{fold: {"<stem>.wav": [label]}}``; a label is a class name, or its index in ``vocab``): every clip must sit in
    the same fold with the same label."""
    hear_of: dict[str, tuple[str, str]] = {}
    duplicated = []
    for fold, entries in hear.items():
        for filename, labels in entries.items():
            stem = filename[:-4] if filename.endswith(".wav") else filename
            if stem in hear_of:
                duplicated.append(stem)
            names = [vocab[lab] if isinstance(lab, int) and 0 <= lab < len(vocab) else str(lab) for lab in labels]
            hear_of[stem] = (fold, ";".join(names))
    ours = {r["clip_id"]: (r["split"], r["labels"]) for r in rows}
    fold_mismatch = sorted((c, s, hear_of[c][0]) for c, (s, _) in ours.items() if c in hear_of and hear_of[c][0] != s)
    label_mismatch = sorted((c, lab, hear_of[c][1]) for c, (_, lab) in ours.items() if c in hear_of and hear_of[c][1] != lab)
    missing = sorted(c for c in ours if c not in hear_of)
    extra = sorted(c for c in hear_of if c not in ours)
    ok = not (fold_mismatch or label_mismatch or missing or extra or duplicated)
    return {
        "ok": ok,
        "manifest_rows": len(ours),
        "hear_files": len(hear_of),
        "hear_per_fold": {f: len(v) for f, v in sorted(hear.items())},
        "same_fold_and_label": sum(1 for c, v in ours.items() if hear_of.get(c) == v),
        "fold_mismatch": len(fold_mismatch),
        "label_mismatch": len(label_mismatch),
        "missing_from_hear": len(missing),
        "extra_in_hear": len(extra),
        "duplicated_in_hear": len(duplicated),
        "examples": {"fold_mismatch": fold_mismatch[:5], "label_mismatch": label_mismatch[:5],
                     "missing_from_hear": missing[:5], "extra_in_hear": extra[:5]},
    }


def check_hear_archive(path: Path, manifest_path: Path, classes_path: Path, log) -> int:
    """``--hear-archive``: the committed manifest against HEAR's published fold files; 0 when all 236 agree."""
    import csv
    import io

    files, digests = read_hear_task(path)
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(manifest_path.read_bytes()).decode("utf-8"))))
    ours = [(r["index"], r["name"]) for r in csv.DictReader(io.StringIO(classes_path.read_text(encoding="utf-8")))]
    vocab_rows = ours
    problems = []
    if "labelvocabulary.csv" in files:
        vocab_rows = [(r["idx"], r["label"]) for r in csv.DictReader(io.StringIO(files["labelvocabulary.csv"].decode("utf-8")))]
        if vocab_rows != ours:
            problems.append(f"labelvocabulary.csv {vocab_rows} differs from classes.csv {ours}")
    vocab = [lab for _, lab in vocab_rows]
    hear = {f: json.loads(files[f"{f}.json"]) for f in FOLDS}
    result = compare_hear_folds(rows, hear, vocab)
    result["labelvocabulary"] = vocab
    if digests is not None and path.name == HEAR_ARCHIVE_NAME and (digests["md5"], digests["bytes"]) != (HEAR_ARCHIVE_MD5, HEAR_ARCHIVE_BYTES):
        problems.append(f"{path.name} has md5 {digests['md5']} / {digests['bytes']} B, Zenodo lists "
                        f"{HEAR_ARCHIVE_MD5} / {HEAR_ARCHIVE_BYTES} B (record 6332517)")
    if "task_metadata.json" in files:
        meta = json.loads(files["task_metadata.json"])
        result["task_metadata"] = {k: meta.get(k) for k in ("task_name", "version", "mode", "split_mode", "nfolds", "embedding_type", "prediction_type", "sample_duration")}
    file_sha = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}
    if digests is not None and path.name == HEAR_ARCHIVE_NAME:
        if digests["sha256"] != HEAR_ARCHIVE_SHA256:
            problems.append(f"{path.name} has sha256 {digests['sha256']}, pinned {HEAR_ARCHIVE_SHA256}")
        problems += [f"{name} has sha256 {sha}, pinned {HEAR_TASK_SHA256[name]}"
                     for name, sha in file_sha.items() if HEAR_TASK_SHA256.get(name) not in (None, sha)]
    pin = {f"hear2021/{HEAR_TASK_DIR}/{name}": sha for name, sha in file_sha.items()}
    if digests is not None:
        pin = {f"zenodo/6332517/{path.name}": digests["sha256"], **pin}
    report = {"hear_archive": path.name, "archive": digests, "files_sha256": file_sha, "cross_check": result,
              "problems": problems, "upstream_files_to_pin": pin}
    print(json.dumps(report, indent=2))
    ok = result["ok"] and not problems
    log(f"--hear-archive: {result['same_fold_and_label']} of {result['manifest_rows']} clips in HEAR's fold with HEAR's label; "
        f"{result['fold_mismatch']} fold / {result['label_mismatch']} label mismatches, {result['missing_from_hear']} missing, "
        f"{result['extra_in_hear']} extra; {'agree' if ok else 'DISAGREE'}")
    return 0 if ok else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--media-root", type=Path, default=None, help=f"the staged copy ({ARCHIVE_NAME}, {ARCHIVE_DIR}/); default the configured [data.beijing_opera] media_root")
    p.add_argument("--metadata", type=Path, default=None, help=f"the archive {ARCHIVE_NAME} (default: <media-root>/{ARCHIVE_NAME})")
    p.add_argument("--no-media", action="store_true", help="read no unpacked wav: no presence or header checks")
    p.add_argument("--out", type=Path, default=HERE, help="benchmark folder to write (default: this folder)")
    p.add_argument("--check", action="store_true", help="re-derive and compare against the committed manifest.csv.gz and classes.csv; write nothing")
    p.add_argument("--hear-archive", type=Path, default=None,
                   help=f"cross-check only: compare the committed manifest.csv.gz with HEAR's published fold files ({HEAR_ARCHIVE_NAME}, or an extracted copy); writes nothing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    log = lambda m: print(f"[make_manifest beijing_opera] {m}", file=sys.stderr)  # noqa: E731
    if args.hear_archive is not None:
        return check_hear_archive(args.hear_archive, HERE / "manifest.csv.gz", HERE / "classes.csv", log)
    if args.no_media and args.metadata is None:
        raise SystemExit(f"--no-media needs --metadata (the archive {ARCHIVE_NAME})")
    media_root = None
    if not args.no_media:
        try:
            media_root = config.folder_root(HERE, "media_root", args.media_root)
        except config.ConfigError as e:
            raise SystemExit(f"pass --media-root or configure the staged Beijing Opera copy: {e}") from None
    archive = args.metadata or (media_root / ARCHIVE_NAME)

    # 1. the archive -> the wav list (member order).
    if not archive.is_file():
        raise SystemExit(f"{archive} not found: the manifest is derived from {ARCHIVE_NAME} (yavih bench prepare beijing_opera 01)")
    archive_sha = sha256_file(archive)
    if archive_sha != ARCHIVE_SHA256:
        raise SystemExit(f"{archive} has sha256 {archive_sha}, expected {ARCHIVE_SHA256} ({ARCHIVE_NAME}, Zenodo 1285212)")
    wavs = read_archive(archive)
    if len(wavs) != TOTAL_UPSTREAM:
        raise SystemExit(f"{archive}: {len(wavs)} {ARCHIVE_DIR}/*.wav, expected {TOTAL_UPSTREAM}")
    log(f"{ARCHIVE_NAME}: {len(wavs)} wavs, sha256 {archive_sha[:16]}…")

    # 2-3. HEAR's labels, stems and folds.
    derived = hear_split.derive(wavs)
    fold_counts = Counter(r["fold"] for r in derived)
    if dict(sorted(fold_counts.items())) != FOLD_SIZES:
        raise SystemExit(f"fold counts {dict(fold_counts)}: expected {FOLD_SIZES}")
    per_class = Counter(r["label"] for r in derived)
    if dict(per_class) != PER_CLASS:
        raise SystemExit(f"clips per class {dict(per_class)}: expected {PER_CLASS}")
    per_fold_class: dict[str, Counter] = defaultdict(Counter)
    for r in derived:
        per_fold_class[r["fold"]][r["label"]] += 1
    if any(set(c) != set(CLASSES) for c in per_fold_class.values()):
        raise SystemExit("a fold misses a class")
    fold_of = {r["stem"]: r["fold"] for r in derived}
    if any(s not in fold_of for s in DUPLICATE_AUDIO):
        raise SystemExit(f"{DUPLICATE_AUDIO}: not in the archive")

    # media: presence and header facts of the unpacked wavs, and the duplicated pair.
    if args.no_media:
        log("--no-media: no unpacked wav read; presence assumed (staged == listed)")
    else:
        paths = [str(media_root / r["relpath"]) for r in derived]
        absent = [p for p in paths if not Path(p).is_file()]
        if absent:
            raise SystemExit(f"{len(absent)} wavs missing under {media_root / ARCHIVE_DIR} (e.g. {absent[:3]}): run `yavih bench prepare beijing_opera 01`")
        facts = Counter(wav_facts(p) for p in paths)
        if set(facts) != {(SAMPLE_RATE, 1, SUBTYPE)}:
            raise SystemExit(f"wav headers {dict(facts)}: every Beijing Opera wav must be 44.1 kHz mono 32-bit float")
        a, b = (str(media_root / ARCHIVE_DIR / f"{s}.wav") for s in DUPLICATE_AUDIO)
        if not same_samples(a, b):
            raise SystemExit(f"{DUPLICATE_AUDIO}: their decoded samples differ; the staged copy is not the archive's")
        log(f"wavs: {dict(facts)} (rate, channels, subtype); {DUPLICATE_AUDIO[0]} == {DUPLICATE_AUDIO[1]} sample for sample")
        hear_s = hear_split.generic_task_config["sample_duration"]
        long_ = {r["stem"] for r, p in zip(derived, paths, strict=True) if wav_seconds(p) > hear_s}
        if long_ != LONG_STROKES:
            raise SystemExit(f"strokes longer than {hear_s} s: {sorted(long_)}, expected LONG_STROKES {sorted(LONG_STROKES)} "
                             f"(extra {sorted(long_ - LONG_STROKES)}, missing {sorted(LONG_STROKES - long_)})")
        log(f"{len(long_)} strokes longer than {hear_s} s: LONG_STROKES")

    # 4. manifest.csv.gz + classes.csv.
    smoke = smoke_marks([r["fold"] for r in derived],
                        [[r["label"], *(["long"] if r["stem"] in LONG_STROKES else [])] for r in derived])
    rows_out = [[r["stem"], r["label"], r["fold"], r["relpath"], r["stem"].split("__")[0], mark]
                for r, mark in zip(derived, smoke, strict=True)]
    manifest_data = csv_bytes(MANIFEST_COLUMNS, rows_out)
    classes_data = csv_bytes(CLASSES_COLUMNS, [[str(i), name] for i, name in enumerate(CLASSES)])
    manifest_sha = hashlib.sha256(manifest_data).hexdigest()
    classes_sha = hashlib.sha256(classes_data).hexdigest()
    if args.check:
        committed_m = gzip.decompress((HERE / "manifest.csv.gz").read_bytes())
        committed_c = (HERE / "classes.csv").read_bytes()
        same_m, same_c = committed_m == manifest_data, committed_c == classes_data
        log(f"--check: manifest.csv {'identical' if same_m else 'DIFFERS'} (sha256 {manifest_sha[:16]}…); "
            f"classes.csv {'identical' if same_c else 'DIFFERS'} (sha256 {classes_sha[:16]}…)")
        if not (same_m and same_c):
            return 1
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        changed_m = write_if_changed(args.out / "manifest.csv.gz", gzip_bytes(manifest_data))
        changed_c = write_if_changed(args.out / "classes.csv", classes_data)
        log(f"manifest.csv.gz {'written' if changed_m else 'unchanged'} ({len(rows_out)} rows, sha256 {manifest_sha[:16]}…); "
            f"classes.csv {'written' if changed_c else 'unchanged'} (sha256 {classes_sha[:16]}…)")

    # 5. the manifest.upstream block (paste into benchmark.yaml).
    d0, d1 = DUPLICATE_AUDIO
    report = {
        "manifest": {"sha256": manifest_sha, "classes_sha256": classes_sha, "rows": len(rows_out)},
        "upstream": {
            "source": UPSTREAM_SOURCE,
            "sha256": archive_sha,
            "rows": TOTAL_UPSTREAM,
            "upstream_files": {f"zenodo/1285212/{ARCHIVE_NAME}": archive_sha, **HEAR_UPSTREAM_FILES},
            "curation": {
                "total_upstream": TOTAL_UPSTREAM,
                "per_split": {f: {"listed": fold_counts[f], "staged": fold_counts[f], "missing": 0} for f in FOLDS},
                "excluded": {},
                "short_clips": 0,
                "leakage_audit": {
                    "against": f"decoded audio across HEAR's 5 folds (drawn over files; one player, one instrument set): "
                               f"{d0} ({fold_of[d0]}) and {d1} ({fold_of[d1]}) are the same samples in two files"
                               f"{', held out together' if fold_of[d0] == fold_of[d1] else ''}; kept, HEAR's protocol",
                    "excluded": 0,
                },
            },
        },
        "derived": {
            "per_class": {c: per_class[c] for c in CLASSES},
            "per_fold_class": {f: {c: per_fold_class[f][c] for c in CLASSES} for f in FOLDS},
            "smoke_rows": {f: sum(1 for r, m in zip(derived, smoke, strict=True) if m and r["fold"] == f) for f in FOLDS},
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
