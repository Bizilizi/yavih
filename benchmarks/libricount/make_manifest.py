#!/usr/bin/env python
"""Freeze the yavih ``libricount`` manifest: LibriCount10 0dB speaker counting in HEAR 2021's five folds.

Protocol source: HEAR 2021's secret task ``libricount`` (hear-preprocess @ ``610d864``, v2021.1.1,
``hearpreprocess/secrettasks/hearsecrettasks/libricount.py``, task version ``v1.0.0-hear2021``:
``split_mode: new_split_kfold``, ``nfolds: 5``, scene, multiclass, primary score ``top1_acc``). Its one input is
the Zenodo archive of the dataset's authors, ``LibriCount10-0dB.zip`` (record 1216072, DOI 10.5281/zenodo.1216072,
CC BY 4.0, 832 499 962 B, md5 ``30c8f844dc59fa65d216d53db9dc37e2`` as both Zenodo and HEAR's task config list it,
sha256 ``b48ccb61…``). The folds are re-derived here from the archive's file names with the copied hear-preprocess
code of ``hear_split.py``, and ``--hear-archive`` compares them with HEAR's own fold files, clip by clip: run on
2026-12-08 on HEAR's archive (md5 checked against Zenodo's listing), all 5 720 clips are in HEAR's fold with
HEAR's label (1 144 per fold), none missing or extra. The steps:

1. every ``test/*.wav`` of the archive, in the archive's member order (the ``__MACOSX/`` entries and the
   ``.json`` annotations are not clips): 5 720, 520 per count 0 … 10;
2. HEAR's label (the file name before the first ``_``, the number of speakers) and HEAR's split key (the file
   stem, unique);
3. HEAR's ``split_k_folds``: the sorted stems shuffled with ``random.Random("split_k_folds")``, ``np.array_split``
   into ``fold00`` … ``fold04`` (1 144 each; every fold holds all eleven counts, 83 to 122 clips each, with the
   first seed);
4. the clip's annotation ``test/<stem>.json`` (one entry per speaker: ``speaker_id``, ``sex``, voice activity in
   samples): its length must equal the label, as CountNet's ``eval.py`` takes the true count from it.

Inputs (all read-only): ``<media_root>/LibriCount10-0dB.zip`` (or ``--metadata``; its sha256 is pinned and another
file is refused) and, unless ``--no-media``, the 5 720 unpacked wavs ``<media_root>/test/<stem>.wav`` (presence and
header facts: 16 kHz, mono, PCM_16, 80 000 samples).

Rows, in archive order: ``clip_id`` = the file stem (``<count>_<6 hex>``); ``labels`` = the count; ``split`` =
the HEAR fold; ``rel_path`` = ``test/<stem>.wav``; extras ``speaker_ids`` and ``sexes`` (the annotation's
``speaker_id`` and ``sex`` of each speaker, ``;``-joined in the json's order, empty for a count of 0); ``smoke``
= the smoke run's rows (``yavih.freeze.smoke_marks``: the first clip of each count in each fold, 55 rows).
``classes.csv`` = the eleven counts in numeric order, so that the class index IS the count (HEAR's
``labelvocabulary.csv`` has the same order); ``eval.py`` reads the argmax index as the predicted count. No
exclusion, no train draw: every row of the four other folds trains each fold's probe.

Outputs, byte-identical on re-run: ``manifest.csv.gz`` (gzip ``mtime=0``, no file name), ``classes.csv``, and the
``manifest.upstream`` block printed as JSON on stdout (paste into ``benchmark.yaml``; ``tests/test_folder.py``
re-checks the sums).

Usage::

    yavih bench prepare libricount 01        # download and unpack the archive (0.83 GB)
    python "$(yavih bench path libricount)/make_manifest.py" --media-root "$(yavih config get libricount.media_root)"
    python "$(yavih bench path libricount)/make_manifest.py" --check     # re-derive, compare, write nothing
    python "$(yavih bench path libricount)/make_manifest.py" --no-media --metadata LibriCount10-0dB.zip --check

Cross-check against HEAR's task (writes nothing; needs neither the media nor the archive)::

    curl -L -o hear2021-libricount-v1.0.0-hear2021-full-48000.tar.gz \\
        "https://zenodo.org/records/6332517/files/hear2021-libricount-v1.0.0-hear2021-full-48000.tar.gz?download=1"
    python "$(yavih bench path libricount)/make_manifest.py" --hear-archive hear2021-libricount-v1.0.0-hear2021-full-48000.tar.gz

It reads ``tasks/libricount-v1.0.0-hear2021-full/fold00.json`` … ``fold04.json`` (``{"<stem>.wav": [label]}``),
``labelvocabulary.csv`` and ``task_metadata.json`` from HEAR's archive (2.45 GB; streamed, nothing extracted, the
fold files come first; an extracted copy works too), checks the archive's md5 against Zenodo's listing (and the
pinned sha256 of the archive and of each task file, ``HEAR_TASK_SHA256``), and exits 0 only when every
``clip_id`` of the committed manifest is in HEAR's fold ``split`` with HEAR's label ``labels``, with no file missing
or extra, and HEAR's label vocabulary is ``classes.csv`` in the same order. Should the folds ever disagree, HEAR's
published fold files are the protocol: freeze the manifest from them instead. The folder test
``test_hear_archive_staged`` runs the same check when the archive is at ``<media_root>/hear/``.

``--media-root`` defaults to the configured ``[data.libricount] media_root`` (``YAVIH_DATA__LIBRICOUNT__MEDIA_ROOT``).
``--no-media`` re-freezes from ``--metadata`` (the archive) alone, reading no unpacked wav. ``--check`` exits 1 when
the re-derived ``manifest.csv.gz`` or ``classes.csv`` differs from the committed files. Writing rewrites the folder,
so run it in a git checkout of https://github.com/Bizilizi/yavih installed with ``pip install -e``.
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from yavih import config
from yavih.freeze import csv_bytes, gzip_bytes, smoke_marks, write_if_changed

HERE = Path(__file__).resolve().parent

TOTAL_UPSTREAM = 5720           # test/*.wav in the archive
NUM_CLASSES = 11                # counts 0 .. 10
PER_CLASS = 520
FOLDS = ("fold00", "fold01", "fold02", "fold03", "fold04")
FOLD_SIZE = 1144
SAMPLE_RATE = 16000
N_SAMPLES = 80000               # every clip: 5.0 s (HEAR's sample_duration; its trim/pad is a no-op here)

ARCHIVE_NAME = "LibriCount10-0dB.zip"
ARCHIVE_URL = "https://zenodo.org/records/1216072/files/LibriCount10-0dB.zip"
ARCHIVE_MD5 = "30c8f844dc59fa65d216d53db9dc37e2"     # Zenodo's listing = hear-preprocess libricount.py download_urls
ARCHIVE_SHA256 = "b48ccb615800c870472fe24013b9506270a558d533da5394998afa055f7dda0e"
ARCHIVE_BYTES = 832499962
UPSTREAM_SOURCE = "Zenodo 1216072 LibriCount10-0dB.zip (md5 30c8f844dc59fa65d216d53db9dc37e2)"

# HEAR's published task (``--hear-archive``): Zenodo record 6332517 (version 2021.3, 2022-01-21) lists this file
# at 2 453 671 038 B with this md5.
HEAR_ARCHIVE_NAME = "hear2021-libricount-v1.0.0-hear2021-full-48000.tar.gz"
HEAR_ARCHIVE_MD5 = "d1fc5d4bba6036aacfb489b471ccb23f"
HEAR_ARCHIVE_BYTES = 2453671038
HEAR_ARCHIVE_URL = f"https://zenodo.org/records/6332517/files/{HEAR_ARCHIVE_NAME}"
HEAR_ARCHIVE_SHA256 = "8306fd899b0a67589f43e0c4b37290ecf743fdf185c8e32649076e63fb0da1c9"
HEAR_TASK_DIR = "libricount-v1.0.0-hear2021-full"   # hear-preprocess FinalCombine: tasks/<task>-<version>-<mode>/
HEAR_TASK_FILES = (*(f"{f}.json" for f in FOLDS), "labelvocabulary.csv", "task_metadata.json")
# sha256 of the task files inside that archive (read 2026-12-08; they agree with the manifest, 5 720 of 5 720 clips)
HEAR_TASK_SHA256 = {
    "fold00.json": "80e175d5a656e56d665b1188078c8cfcaf0bc57b29de42ec64f41650554829fa",
    "fold01.json": "c3d55d9065be9ffa0e568b68be93281600f5fd4d8cc17a5566e45485c53d42f6",
    "fold02.json": "88977395e1d57bd76e48a21ce781c7ab69bba52dcb7c43f63963685e2c79db0f",
    "fold03.json": "6430bb4600a6d0979851681c0da16bf803e3d071fcbac297b9ae6a806247f3ea",
    "fold04.json": "b80624640d988eab1eb619609e47f78c4253b85c0f9893923e054a922f0b7618",
    "labelvocabulary.csv": "2836bccee1ac8958c52caecfc25c425e366b4cf98d5aa82f3100c22d876975df",
    "task_metadata.json": "f0f706f1a9b460b31e8482faac501f7594c4e7e28db592357afac72d54af5130",
}
# manifest.upstream.upstream_files entries of the cross-check (read by --hear-archive, not by the freeze)
HEAR_UPSTREAM_FILES = {f"zenodo/6332517/{HEAR_ARCHIVE_NAME}": HEAR_ARCHIVE_SHA256,
                       **{f"hear2021/{HEAR_TASK_DIR}/{n}": s for n, s in HEAR_TASK_SHA256.items()}}

MANIFEST_COLUMNS = ["clip_id", "labels", "split", "rel_path", "speaker_ids", "sexes", "smoke"]
CLASSES_COLUMNS = ["index", "name"]


def _sibling(name: str):
    path = HERE / name
    spec = importlib.util.spec_from_file_location(f"libricount_make_manifest_{path.stem}", path)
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


def read_archive(path: Path) -> tuple[list[str], dict[str, list[dict]]]:
    """The archive's ``test/*.wav`` names in member order and ``{stem: annotation list}`` of their jsons."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        wavs = [n for n in names if n.startswith("test/") and n.endswith(".wav")]
        present = set(names)
        ann: dict[str, list[dict]] = {}
        for w in wavs:
            j = w[:-4] + ".json"
            if j not in present:
                raise SystemExit(f"{path}: {w} has no annotation {j}")
            ann[Path(w).stem] = json.loads(z.read(j).decode("utf-8"))
    return wavs, ann


def wav_facts(path: str) -> tuple[int, int, int, str]:
    """``(frames, sample_rate, channels, subtype)`` of one wav, from its header."""
    import soundfile as sf

    i = sf.info(path)
    return i.frames, i.samplerate, i.channels, i.subtype


def read_hear_task(path: Path) -> tuple[dict[str, bytes], dict | None]:
    """The fold files of HEAR's published task, from its ``.tar.gz`` (streamed, nothing extracted; the fold files
    precede the audio) or an extracted copy (the task directory or any directory above it). Returns
    ``({file name: bytes}, {"bytes", "md5", "sha256"} of the archive, or None for a directory)``."""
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
        raise SystemExit(f"{path}: no {', '.join(missing)} in {HEAR_TASK_DIR}/ (is this HEAR's libricount task?)")
    return found, digests


def compare_hear_folds(rows: list[dict[str, str]], hear: dict[str, dict[str, list]]) -> dict:
    """Compare the manifest's ``clip_id`` -> (``split``, ``labels``) with HEAR's fold files
    (``{fold: {"<stem>.wav": [label]}}``): every clip must sit in the same fold with the same label."""
    hear_of: dict[str, tuple[str, str]] = {}
    duplicated = []
    for fold, entries in hear.items():
        for filename, labels in entries.items():
            stem = filename[:-4] if filename.endswith(".wav") else filename
            if stem in hear_of:
                duplicated.append(stem)
            hear_of[stem] = (fold, ";".join(str(lab) for lab in labels))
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
    """``--hear-archive``: the committed manifest against HEAR's published fold files; 0 when all 5 720 agree."""
    import csv
    import io

    files, digests = read_hear_task(path)
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(manifest_path.read_bytes()).decode("utf-8"))))
    hear = {f: json.loads(files[f"{f}.json"]) for f in FOLDS}
    result = compare_hear_folds(rows, hear)
    problems = []
    if digests is not None and path.name == HEAR_ARCHIVE_NAME and (digests["md5"], digests["bytes"]) != (HEAR_ARCHIVE_MD5, HEAR_ARCHIVE_BYTES):
        problems.append(f"{path.name} has md5 {digests['md5']} / {digests['bytes']} B, Zenodo lists "
                        f"{HEAR_ARCHIVE_MD5} / {HEAR_ARCHIVE_BYTES} B (record 6332517)")
    if "labelvocabulary.csv" in files:
        vocab = [(r["idx"], r["label"]) for r in csv.DictReader(io.StringIO(files["labelvocabulary.csv"].decode("utf-8")))]
        ours = [(r["index"], r["name"]) for r in csv.DictReader(io.StringIO(classes_path.read_text(encoding="utf-8")))]
        result["labelvocabulary"] = [lab for _, lab in vocab]
        if vocab != ours:
            problems.append(f"labelvocabulary.csv {vocab} differs from classes.csv {ours}")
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
    p.add_argument("--media-root", type=Path, default=None, help="the staged copy (LibriCount10-0dB.zip, test/); default the configured [data.libricount] media_root")
    p.add_argument("--metadata", type=Path, default=None, help=f"the archive {ARCHIVE_NAME} (default: <media-root>/{ARCHIVE_NAME})")
    p.add_argument("--no-media", action="store_true", help="read no unpacked wav: no presence or header checks")
    p.add_argument("--out", type=Path, default=HERE, help="benchmark folder to write (default: this folder)")
    p.add_argument("--check", action="store_true", help="re-derive and compare against the committed manifest.csv.gz and classes.csv; write nothing")
    p.add_argument("--workers", type=int, default=4, help="threads reading wav headers")
    p.add_argument("--hear-archive", type=Path, default=None,
                   help=f"cross-check only: compare the committed manifest.csv.gz with HEAR's published fold files ({HEAR_ARCHIVE_NAME}, or an extracted copy); writes nothing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    log = lambda m: print(f"[make_manifest libricount] {m}", file=sys.stderr)  # noqa: E731
    if args.hear_archive is not None:
        return check_hear_archive(args.hear_archive, HERE / "manifest.csv.gz", HERE / "classes.csv", log)
    if args.no_media and args.metadata is None:
        raise SystemExit(f"--no-media needs --metadata (the archive {ARCHIVE_NAME})")
    media_root = None
    if not args.no_media:
        try:
            media_root = config.folder_root(HERE, "media_root", args.media_root)
        except config.ConfigError as e:
            raise SystemExit(f"pass --media-root or configure the staged LibriCount copy: {e}") from None
    archive = args.metadata or (media_root / ARCHIVE_NAME)

    # 1. the archive -> the wav list (member order) and the annotations.
    if not archive.is_file():
        raise SystemExit(f"{archive} not found: the manifest is derived from {ARCHIVE_NAME} (yavih bench prepare libricount 01)")
    archive_sha = sha256_file(archive)
    if archive_sha != ARCHIVE_SHA256:
        raise SystemExit(f"{archive} has sha256 {archive_sha}, expected {ARCHIVE_SHA256} ({ARCHIVE_NAME}, Zenodo 1216072)")
    wavs, ann = read_archive(archive)
    if len(wavs) != TOTAL_UPSTREAM:
        raise SystemExit(f"{archive}: {len(wavs)} test/*.wav, expected {TOTAL_UPSTREAM}")
    log(f"{ARCHIVE_NAME}: {len(wavs)} wavs with annotations, sha256 {archive_sha[:16]}…")

    # 2-3. HEAR's labels, stems and folds.
    derived = hear_split.derive(wavs)
    fold_counts = Counter(r["fold"] for r in derived)
    if sorted(fold_counts) != list(FOLDS) or set(fold_counts.values()) != {FOLD_SIZE}:
        raise SystemExit(f"fold counts {dict(fold_counts)}: expected {FOLD_SIZE} per fold")
    per_class = Counter(int(r["label"]) for r in derived)
    if per_class != Counter({k: PER_CLASS for k in range(NUM_CLASSES)}):
        raise SystemExit(f"clips per count {dict(per_class)}: expected {PER_CLASS} of each count 0..{NUM_CLASSES - 1}")
    per_fold_class: dict[str, Counter] = defaultdict(Counter)
    for r in derived:
        per_fold_class[r["fold"]][int(r["label"])] += 1
    if any(len(c) != NUM_CLASSES for c in per_fold_class.values()):
        raise SystemExit("a fold misses a count")

    # 4. the annotation agrees with the label (CountNet's true count is len(json)).
    speakers: set[int] = set()
    fold_speakers: dict[str, set[int]] = defaultdict(set)
    for r in derived:
        a = ann[r["stem"]]
        if len(a) != int(r["label"]):
            raise SystemExit(f"{r['stem']}: {len(a)} speakers annotated, the file name says {r['label']}")
        ids = [int(s["speaker_id"]) for s in a]
        if len(set(ids)) != len(ids):
            raise SystemExit(f"{r['stem']}: a speaker is annotated twice")
        speakers.update(ids)
        fold_speakers[r["fold"]].update(ids)
    in_all = sum(1 for s in speakers if all(s in fold_speakers[f] for f in FOLDS))

    # media: presence and header facts of the unpacked wavs.
    over = None
    if args.no_media:
        log("--no-media: no unpacked wav read; presence assumed (staged == listed)")
    else:
        paths = [str(media_root / r["relpath"]) for r in derived]
        absent = [p for p in paths if not Path(p).is_file()]
        if absent:
            raise SystemExit(f"{len(absent)} wavs missing under {media_root / 'test'} (e.g. {absent[:3]}): run `yavih bench prepare libricount 01`")
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            facts = Counter(pool.map(wav_facts, paths))
        if set(facts) != {(N_SAMPLES, SAMPLE_RATE, 1, "PCM_16")}:
            raise SystemExit(f"wav headers {dict(facts)}: every LibriCount wav must be 80 000 samples of 16 kHz mono PCM_16")
        over = 0
        log(f"wavs: {dict(facts)} (frames, rate, channels, subtype)")

    # 5. manifest.csv.gz + classes.csv.
    classes = [str(k) for k in range(NUM_CLASSES)]
    smoke = smoke_marks([r["fold"] for r in derived], [[r["label"]] for r in derived])
    rows_out = []
    for r, mark in zip(derived, smoke, strict=True):
        a = ann[r["stem"]]
        rows_out.append([r["stem"], r["label"], r["fold"], r["relpath"],
                         ";".join(str(int(s["speaker_id"])) for s in a), ";".join(str(s["sex"]) for s in a), mark])
    manifest_data = csv_bytes(MANIFEST_COLUMNS, rows_out)
    classes_data = csv_bytes(CLASSES_COLUMNS, [[str(i), name] for i, name in enumerate(classes)])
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

    # 6. the manifest.upstream block (paste into benchmark.yaml).
    report = {
        "manifest": {"sha256": manifest_sha, "classes_sha256": classes_sha, "rows": len(rows_out)},
        "upstream": {
            "source": UPSTREAM_SOURCE,
            "sha256": archive_sha,
            "rows": TOTAL_UPSTREAM,
            "upstream_files": {f"zenodo/1216072/{ARCHIVE_NAME}": archive_sha, **HEAR_UPSTREAM_FILES},
            "curation": {
                "total_upstream": TOTAL_UPSTREAM,
                "per_split": {f: {"listed": fold_counts[f], "staged": fold_counts[f], "missing": 0} for f in FOLDS},
                "excluded": {},
                "short_clips": 0,
                "leakage_audit": {
                    "against": f"LibriSpeech speakers across HEAR's 5 folds (drawn over files): the mixtures draw on {len(speakers)} "
                               f"test-clean speakers, {in_all} of them in every fold; kept, HEAR's protocol",
                    "excluded": 0,
                },
            },
        },
        "derived": {
            "per_class": {str(k): per_class[k] for k in range(NUM_CLASSES)},
            "per_fold_class_min_max": {f: [min(c.values()), max(c.values())] for f, c in sorted(per_fold_class.items())},
            "speakers": len(speakers),
            "smoke_rows": {f: sum(1 for r, m in zip(derived, smoke, strict=True) if m and r["fold"] == f) for f in FOLDS},
            "wavs_not_5s": over,
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
