#!/usr/bin/env python
"""Freeze the yavih ``vocal_imitations`` manifest: HEAR 2021's ``vocal_imitation`` task in its three folds.

Protocol source: HEAR 2021's secret task ``vocal_imitation`` (hear-preprocess @ ``610d864``, v2021.1.1,
``hearpreprocess/secrettasks/hearsecrettasks/vocal_imitation.py``: input the Vocal Imitation Set v1.1.3 archive
``VocalImitationSet_v1.1.3.zip`` only, md5 ``386e7b1487fe0800ade4916c344086bc``; rows = the wavs under
``VocalImitationSet/vocal_imitations/included/`` joined one to one with the ``included`` rows of
``vocal_imitations.txt``; label = ``reference_filename``; split key = the file stem; ``split_mode:
new_split_kfold``, ``nfolds: 3``; multiclass, primary score ``mAP``). The folds are re-derived here with the copied
code of ``hear_split.py``:

1. the 5 601 included wavs of the archive (of 11 243 imitations listed in ``vocal_imitations.txt``; the 5 642 others
   are marked ``included = False`` by the dataset and sit under ``excluded/``), each labelled with the reference
   recording it imitates: 302 labels, 13 to 23 imitations each;
2. HEAR's ``split_k_folds`` over the file stems (sorted, shuffled with ``random.Random(seed)``, ``np.array_split``
   into ``fold00`` … ``fold02``: 1 867 each); the seeds ``split_k_folds``, ``…_retry_0`` and ``…_retry_1`` leave a
   label out of a fold, ``split_k_folds_retry_2`` (the fourth tried) puts all 302 in every fold.

HEAR publishes the built task (``hear2021-vocal_imitation-v1.1.3-full-48000.tar.gz``, 2 410 984 799 B, md5
``7c78be4dc2e2375a63e05a3faa9bf0d5``, Zenodo record 6332517), and ``--hear-archive`` compares the manifest with its
fold files clip by clip: run on 2026-12-17 on the md5-checked archive, all 5 601 clips are in HEAR's fold with HEAR's
label, none missing or extra, and its ``labelvocabulary.csv`` lists the 302 labels in ``classes.csv``'s order.

Inputs (read-only): ``vocal_imitations.txt`` (the archive's ``VocalImitationSet/vocal_imitations.txt``, 3 124 725 B,
sha256 ``1d90e80b…``; ``--metadata``, default ``<media_root>/vocal_imitations.txt`` as step 01 stages it) and the
archive's member names in archive order (``--members``: the archive itself, sha256 ``ZIP_SHA256``, or a list of the
names as ``unzip -Z1`` prints them, sha256 of that text ``9c26dffa…``; default ``<media_root>/VocalImitationSet.members``
as step 01 writes it, else the archive under ``<media_root>``); unless ``--no-media``, the 5 601 staged wavs
``<media_root>/included/<clip_id>.wav`` (presence and the header facts: mono PCM_16 RIFF at 8, 44.1, 48 or 192 kHz).

Rows, in archive order (sorted by path, so by class): ``clip_id`` = ``<class id>-<imitation id>``, the first three
characters and the last ``-`` field of the file stem (``000-4808870065078272``; the stem itself, HEAR's
``unique_filestem`` and the key of its fold files, ``<class id><category path>-<imitation id>``, holds spaces, which a
yavih clip id may not; the imitation id alone repeats across classes, the pair is unique); ``labels`` =
``reference_filename``; ``split`` = the HEAR fold; ``rel_path`` = ``included/<clip_id>.wav`` (step 01 stages each
archive member under its clip id, the archive's name holding spaces a media path may not); extra
``participant_id`` (as the text file writes it, a float rounded to six significant digits: HEAR's folds are drawn over
files, so a participant's imitations sit in several folds; the leakage audit counts them); ``smoke`` = the rows of the
smoke run (``yavih.freeze.smoke_marks``: in each fold, the first clip of each class in manifest order until four rows
are marked, so four classes per fold, the same four in every fold; plus the fold's first clip longer than HEAR's
11.26 s, ``SMOKE_LONG``, pinned from the staged headers and re-checked whenever the wavs are read, so that a clip
fills the template's padded input: 5 rows per fold). ``classes.csv`` = the 302 ``reference_filename`` values sorted,
HEAR's ``labelvocabulary.csv`` order. No train draw: every row of the two other folds trains each fold's probe.

Outputs, byte-identical on re-run: ``manifest.csv.gz`` (gzip ``mtime=0``, no file name), ``classes.csv``, and the
``manifest.upstream`` block printed as JSON on stdout (paste into ``benchmark.yaml``; ``tests/test_folder.py``
re-checks the sums).

Usage::

    yavih bench prepare vocal_imitations 01      # the included wavs, vocal_imitations.txt and the member list
    python "$(yavih bench path vocal_imitations)/make_manifest.py" --media-root "$(yavih config get vocal_imitations.media_root)"
    python "$(yavih bench path vocal_imitations)/make_manifest.py" --check     # re-derive, compare, write nothing
    python "$(yavih bench path vocal_imitations)/make_manifest.py" --no-media \\
        --metadata vocal_imitations.txt --members VocalImitationSet.members --check

Cross-check against HEAR's task (writes nothing; needs neither media nor the dataset archive)::

    curl -L -o hear2021-vocal_imitation-v1.1.3-full-48000.tar.gz \\
        "https://zenodo.org/records/6332517/files/hear2021-vocal_imitation-v1.1.3-full-48000.tar.gz?download=1"
    python "$(yavih bench path vocal_imitations)/make_manifest.py" --hear-archive hear2021-vocal_imitation-v1.1.3-full-48000.tar.gz

It reads ``tasks/vocal_imitation-v1.1.3-full/fold00.json`` … ``fold02.json`` (``{"<stem>.wav": [label]}``),
``labelvocabulary.csv`` and ``task_metadata.json`` from the archive (streamed, nothing extracted; an extracted copy
works too), checks the archive's md5 against Zenodo's listing (and, for that file, the pinned sha256 of the archive
and of each task file), and exits 0 only when every one of the 5 601 clips of the committed manifest is in HEAR's fold
``split`` with HEAR's label ``labels``, with no file missing or extra. Should the folds ever disagree, HEAR's published
fold files are the protocol: freeze the manifest from them instead. The folder test ``test_hear_archive_staged`` runs
the same check when the archive is at ``<media_root>/hear/`` or ``$YAVIH_VOCAL_IMITATIONS_HEAR_ARCHIVE``.

``--media-root`` defaults to the configured ``[data.vocal_imitations] media_root``
(``YAVIH_DATA__VOCAL_IMITATIONS__MEDIA_ROOT``). ``--check`` exits 1 when the re-derived ``manifest.csv.gz`` or
``classes.csv`` differs from the committed files. Writing rewrites the folder, so run it in a git checkout of
https://github.com/Bizilizi/yavih installed with ``pip install -e``; ``yavih bench prepare vocal_imitations 03`` runs
the full re-freeze with ``bench verify``.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from yavih import config
from yavih.freeze import csv_bytes, gzip_bytes, smoke_marks, write_if_changed

HERE = Path(__file__).resolve().parent

TOTAL_UPSTREAM = 11243          # imitations listed in vocal_imitations.txt (included + not included)
LISTED = 5601                   # the included ones: HEAR's rows
NUM_CLASSES = 302
FOLDS = ("fold00", "fold01", "fold02")
FOLD_SIZES = {"fold00": 1867, "fold01": 1867, "fold02": 1867}
FOLD_SEED = "split_k_folds_retry_2"     # the seed HEAR's split_k_folds settles on (checked, not imposed)
SAMPLE_RATES = (8000, 44100, 48000, 192000)
HEAR_SAMPLE_SECONDS = 11.26     # HEAR's trim/pad length (a bridge default here, not applied to the media)
SMOKE_PER_FOLD = 4              # smoke rows per fold: the first clip of each class until four are marked, plus SMOKE_LONG
# per fold, the first clip in manifest order longer than HEAR's 11.26 s (the staged wav headers, re-checked when read)
SMOKE_LONG = {
    "fold00": "099-6293292366954496",   # 099Music_Musical instrument_Musical ensemble, 11.43 s
    "fold01": "068-6193928566996992",   # 068Human sounds_Respiratory sounds_Breathing_Snoring, 11.70 s
    "fold02": "003-5682747733442560",   # 003Animal_Domestic animals_ pets_Cat_Purr, 11.33 s
}

ZIP_URL = "https://zenodo.org/records/1340763/files/VocalImitationSet_v1.1.3.zip"
ZIP_NAME = "VocalImitationSet_v1.1.3.zip"
ZIP_BYTES = 7587649790
ZIP_MD5 = "386e7b1487fe0800ade4916c344086bc"          # hear-preprocess vocal_imitation.py download_urls
ZIP_SHA256 = "cc3576b498dea00385601420aae5246000f9b46c59071f57e9aad139d2a05d50"
# sha256 of the member names in archive order, one per line ("\n" after each): what `unzip -Z1` prints
MEMBERS_SHA256 = "9c26dffa51f5341eeb3a2ec12d09a5d41777bd1ba2a906f19d0eba60e519afc9"
MEMBERS_NAME = "VocalImitationSet.members"
TXT_REL = "VocalImitationSet/vocal_imitations.txt"   # the archive's path; staged as <media_root>/vocal_imitations.txt
TXT_SHA256 = "1d90e80b61c058f87dc511847ae7bc9dc18dda6127d60c38ef7377306b75f600"
UPSTREAM_SOURCE = ("Vocal Imitation Set v1.1.3 (zenodo.org/records/1340763, VocalImitationSet_v1.1.3.zip, HEAR's md5 "
                   "386e7b14…): its member list and vocal_imitations.txt")
EXCLUDED_REASON = "not in the dataset's included set (vocal_imitations.txt included = False; HEAR's filter)"

# HEAR's published task (``--hear-archive``): Zenodo record 6332517 (version 2021.3) lists this file at
# 2 410 984 799 B with this md5.
HEAR_ARCHIVE_NAME = "hear2021-vocal_imitation-v1.1.3-full-48000.tar.gz"
HEAR_ARCHIVE_MD5 = "7c78be4dc2e2375a63e05a3faa9bf0d5"
HEAR_ARCHIVE_BYTES = 2410984799
HEAR_ARCHIVE_URL = f"https://zenodo.org/records/6332517/files/{HEAR_ARCHIVE_NAME}"
HEAR_ARCHIVE_SHA256 = "092466f7bee10f763b1c295d1a86e3c6bf9614b96991b0632780f8d0ca0da968"
HEAR_TASK_DIR = "vocal_imitation-v1.1.3-full"     # hear-preprocess FinalCombine: tasks/<task>-<version>-<mode>/
HEAR_TASK_FILES = (*(f"{f}.json" for f in FOLDS), "labelvocabulary.csv", "task_metadata.json")
# sha256 of the task files inside that archive (read 2026-12-17; they agree with the manifest, 5 601 of 5 601 clips,
# and labelvocabulary.csv lists the labels in classes.csv's order)
HEAR_TASK_SHA256 = {
    "fold00.json": "43f13300a2a4760293ef68f9a6f2be302d085e9655b02336d6949480c574abcd",
    "fold01.json": "e0e9c209a217e3fb7f452e30db007aa21c093109e4ee165b1a48f212094bd8ef",
    "fold02.json": "bc91026e06f2a9e1b8b1784b997002048199b2addd0ce0554ccfb1da38a78601",
    "labelvocabulary.csv": "a324e2cb0af54fed1c0b551cc14505a7b4eadfc2b0087ddc6683a2a08ce73143",
    "task_metadata.json": "51a0b3d077a16e0eac018f03b85085791886d2db9a6d6af20970ec5a4bda8f9f",
}
# manifest.upstream.upstream_files entries of the cross-check (read by --hear-archive, not by the freeze)
HEAR_UPSTREAM_FILES = {f"zenodo/6332517/{HEAR_ARCHIVE_NAME}": HEAR_ARCHIVE_SHA256,
                       **{f"hear2021/{HEAR_TASK_DIR}/{n}": s for n, s in HEAR_TASK_SHA256.items()}}

MANIFEST_COLUMNS = ["clip_id", "labels", "split", "rel_path", "participant_id", "smoke"]
CLASSES_COLUMNS = ["index", "name"]


def _sibling(name: str):
    path = HERE / name
    spec = importlib.util.spec_from_file_location(f"vocal_imitations_make_manifest_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hear_split = _sibling("hear_split.py")


def digests_of(path: Path) -> tuple[str, str]:
    """``(sha256, md5)`` of a file."""
    h, m = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
            m.update(chunk)
    return h.hexdigest(), m.hexdigest()


def members_digest(names: list[str]) -> str:
    return hashlib.sha256("".join(f"{n}\n" for n in names).encode("utf-8")).hexdigest()


def read_members(path: Path, log) -> list[str]:
    """The archive's member names in archive order, from the archive (its sha256 checked) or from a list of them
    (its digest checked)."""
    if not path.is_file():
        raise SystemExit(f"{path} not found: the manifest is derived from the member list of {ZIP_NAME} ({ZIP_URL})")
    if zipfile.is_zipfile(path):
        sha, md5 = digests_of(path)
        if sha != ZIP_SHA256:
            raise SystemExit(f"{path} has sha256 {sha} (md5 {md5}), expected {ZIP_SHA256} (md5 {ZIP_MD5}, HEAR's)")
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
        log(f"{path.name}: sha256 {sha[:16]}…, md5 {md5} (HEAR's), {len(names)} members")
    else:
        names = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
        log(f"{path.name}: a list of {len(names)} member names")
    digest = members_digest(names)
    if digest != MEMBERS_SHA256:
        raise SystemExit(f"{path}: the member list has sha256 {digest}, expected {MEMBERS_SHA256} ({ZIP_NAME}, md5 {ZIP_MD5})")
    return names


def read_metadata(path: Path, log) -> list[dict[str, str]]:
    """The rows of ``vocal_imitations.txt`` (tab-separated, its sha256 checked)."""
    if not path.is_file():
        raise SystemExit(f"{path} not found: pass --metadata (the archive's {TXT_REL})")
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != TXT_SHA256:
        raise SystemExit(f"{path} has sha256 {sha}, expected {TXT_SHA256} (the archive's {TXT_REL})")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8")), delimiter="\t"))
    log(f"{path.name}: sha256 {sha[:16]}…, {len(rows)} imitations")
    return rows


def wav_facts(path: str) -> tuple[int, int, int, str, str]:
    """``(frames, sample_rate, channels, subtype, format)`` of one wav (header only)."""
    import soundfile as sf

    i = sf.info(path)
    return i.frames, i.samplerate, i.channels, i.subtype, i.format


def read_hear_task(path: Path) -> tuple[dict[str, bytes], dict | None]:
    """The fold files of HEAR's published task, from its ``.tar.gz`` (streamed, nothing extracted) or an extracted
    copy (the task directory or any directory above it). Returns ``({file name: bytes}, {"bytes", "md5", "sha256"} of
    the archive, or None for a directory)``."""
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
        sha, md5 = digests_of(path)
        digests = {"bytes": path.stat().st_size, "md5": md5, "sha256": sha}
        with tarfile.open(path, mode="r|gz") as tar:
            for member in tar:
                p = Path(member.name)
                if member.isfile() and p.parent.name == HEAR_TASK_DIR and p.name in HEAR_TASK_FILES:
                    found[p.name] = tar.extractfile(member).read()
                    if len(found) == len(HEAR_TASK_FILES):
                        break
    missing = [n for n in HEAR_TASK_FILES[:len(FOLDS)] if n not in found]
    if missing:
        raise SystemExit(f"{path}: no {', '.join(missing)} in {HEAR_TASK_DIR}/ (is this HEAR's vocal_imitation task?)")
    return found, digests


def clip_id_of(stem: str) -> str:
    """``<class id>-<imitation id>`` of a file stem ``<class id><category path>-<imitation id>``."""
    cls, imitation = stem[:3], stem.rsplit("-", 1)[1]
    if not (cls.isdigit() and imitation.isdigit()):
        raise SystemExit(f"{stem!r}: not <3-digit class id>...-<imitation id>")
    return f"{cls}-{imitation}"


def compare_hear_folds(rows: list[dict[str, str]], hear: dict[str, dict[str, list[str]]]) -> dict:
    """Compare the manifest's ``clip_id`` -> (``split``, ``labels``) with HEAR's fold files (``{fold: {"<stem>.wav":
    [label]}}``, keyed by HEAR's ``unique_filestem``, mapped to its clip id): every clip must sit in the same fold with
    the same label."""
    hear_of: dict[str, tuple[str, str]] = {}
    duplicated = []
    for fold, entries in hear.items():
        for filename, labels in entries.items():
            stem = clip_id_of(filename[:-4] if filename.endswith(".wav") else filename)
            if stem in hear_of:
                duplicated.append(stem)
            hear_of[stem] = (fold, ";".join(labels))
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


def check_hear_archive(path: Path, manifest_path: Path, log) -> int:
    """``--hear-archive``: the committed manifest against HEAR's published fold files; 0 when all 5 601 agree."""
    files, digests = read_hear_task(path)
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(manifest_path.read_bytes()).decode("utf-8"))))
    hear = {f: json.loads(files[f"{f}.json"]) for f in FOLDS}
    result = compare_hear_folds(rows, hear)
    problems = []
    if digests is not None and path.name == HEAR_ARCHIVE_NAME and (digests["md5"], digests["bytes"]) != (HEAR_ARCHIVE_MD5, HEAR_ARCHIVE_BYTES):
        problems.append(f"{path.name} has md5 {digests['md5']} / {digests['bytes']} B, Zenodo lists "
                        f"{HEAR_ARCHIVE_MD5} / {HEAR_ARCHIVE_BYTES} B (record 6332517)")
    if "labelvocabulary.csv" in files:
        vocab = [r["label"] for r in csv.DictReader(io.StringIO(files["labelvocabulary.csv"].decode("utf-8")))]
        result["labelvocabulary_rows"] = len(vocab)
        classes = [r["name"] for r in csv.DictReader(io.StringIO((manifest_path.parent / "classes.csv").read_text(encoding="utf-8")))]
        result["labelvocabulary_order_equals_classes"] = vocab == classes
        if set(vocab) != {r["labels"] for r in rows}:
            problems.append("labelvocabulary.csv's labels differ from the manifest's labels")
    if "task_metadata.json" in files:
        meta = json.loads(files["task_metadata.json"])
        result["task_metadata"] = {k: meta.get(k) for k in ("task_name", "version", "mode", "split_mode", "nfolds",
                                                             "embedding_type", "prediction_type", "sample_duration",
                                                             "evaluation")}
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
    p.add_argument("--media-root", type=Path, default=None,
                   help="the staged copy (VocalImitationSet/..., VocalImitationSet.members); default the configured [data.vocal_imitations] media_root")
    p.add_argument("--metadata", type=Path, default=None,
                   help="vocal_imitations.txt; default <media-root>/vocal_imitations.txt")
    p.add_argument("--members", type=Path, default=None,
                   help=f"the archive, or a list of its member names in archive order (unzip -Z1); default <media-root>/{MEMBERS_NAME}, "
                        f"else <media-root>/{ZIP_NAME}")
    p.add_argument("--no-media", action="store_true", help="read no wav: no presence or header checks")
    p.add_argument("--out", type=Path, default=HERE, help="benchmark folder to write (default: this folder)")
    p.add_argument("--check", action="store_true", help="re-derive and compare against the committed manifest.csv.gz and classes.csv; write nothing")
    p.add_argument("--workers", type=int, default=4, help="threads reading wav headers")
    p.add_argument("--hear-archive", type=Path, default=None,
                   help=f"cross-check only: compare the committed manifest.csv.gz with HEAR's published fold files ({HEAR_ARCHIVE_NAME}, or an extracted copy); writes nothing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    log = lambda m: print(f"[make_manifest vocal_imitations] {m}", file=sys.stderr)  # noqa: E731
    if args.hear_archive is not None:
        return check_hear_archive(args.hear_archive, HERE / "manifest.csv.gz", log)
    if args.no_media and (args.metadata is None or args.members is None):
        raise SystemExit("--no-media needs --metadata (vocal_imitations.txt) and --members (the member list or the archive)")
    media_root = None
    if not args.no_media:
        try:
            media_root = config.folder_root(HERE, "media_root", args.media_root)
        except config.ConfigError as e:
            raise SystemExit(f"pass --media-root or configure the Vocal Imitation Set staging directory: {e}") from None
    meta_path = args.metadata or (media_root / "vocal_imitations.txt")
    members_path = args.members
    if members_path is None:
        members_path = media_root / MEMBERS_NAME
        if not members_path.is_file() and (media_root / ZIP_NAME).is_file():
            members_path = media_root / ZIP_NAME

    # 1-2. the archive's member list + vocal_imitations.txt -> HEAR's rows and their folds.
    names = read_members(members_path, log)
    txt = read_metadata(meta_path, log)
    if len(txt) != TOTAL_UPSTREAM:
        raise SystemExit(f"{len(txt)} imitations in vocal_imitations.txt, expected {TOTAL_UPSTREAM}")
    derived, seed = hear_split.derive(names, txt)
    fold_counts = Counter(r["fold"] for r in derived)
    if len(derived) != LISTED or dict(fold_counts) != FOLD_SIZES:
        raise SystemExit(f"{len(derived)} rows in folds {dict(fold_counts)}, expected {LISTED} in {FOLD_SIZES}")
    classes = sorted({r["label"] for r in derived})
    if len(classes) != NUM_CLASSES:
        raise SystemExit(f"{len(classes)} labels, expected {NUM_CLASSES}")
    if any({r["label"] for r in derived if r["fold"] == f} != set(classes) for f in FOLDS):
        raise SystemExit("a fold misses a label")
    per_class = Counter(r["label"] for r in derived)
    log(f"{len(derived)} included imitations of {len(classes)} reference sounds ({min(per_class.values())} to "
        f"{max(per_class.values())} each); folds {dict(sorted(fold_counts.items()))} with seed {seed}")
    if seed != FOLD_SEED:
        log(f"note: HEAR's split_k_folds settled on {seed}, the docstring says {FOLD_SEED}")

    # the participants across folds (the leakage audit: HEAR's folds are drawn over files)
    participant = {r["imitation_filename"]: r["participant_id"] for r in txt if r["included"] == "True"}
    pid = [participant[Path(r["relpath"]).name] for r in derived]
    part_folds: dict[str, set] = defaultdict(set)
    for p, r in zip(pid, derived, strict=True):
        part_folds[p].add(r["fold"])
    parts_multi = sum(1 for v in part_folds.values() if len(v) > 1)
    log(f"{len(part_folds)} participant ids, {parts_multi} with imitations in more than one fold")

    # media: presence and header facts of the 5 601 wavs
    media_bytes = 0
    longest = shortest = None
    over = 0
    rates: dict = {}
    if args.no_media:
        log("--no-media: presence assumed (staged == listed), no header read")
    else:
        paths = [media_root / "included" / f"{clip_id_of(r['stem'])}.wav" for r in derived]
        absent = [str(p) for p in paths if not p.is_file()]
        if absent:
            raise SystemExit(f"{len(absent)} wavs missing (e.g. {absent[:2]}): run `yavih bench prepare vocal_imitations 01`")
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            facts = list(pool.map(wav_facts, [str(p) for p in paths]))
        headers = Counter((rate, ch, sub, fmt) for _, rate, ch, sub, fmt in facts)
        if {(ch, sub, fmt) for _, ch, sub, fmt in headers} != {(1, "PCM_16", "WAV")} or not {r for r, *_ in headers} <= set(SAMPLE_RATES):
            raise SystemExit(f"wav headers {dict(headers)}: every included imitation must be a mono PCM_16 WAV at {SAMPLE_RATES} Hz")
        rates = dict(sorted(Counter(rate for _, rate, *_ in facts).items()))
        secs = [n / rate for n, rate, *_ in facts]
        longest, shortest = max(secs), min(secs)
        over = sum(1 for s in secs if s > HEAR_SAMPLE_SECONDS)
        media_bytes = sum(p.stat().st_size for p in paths)
        log(f"wavs: {dict(headers)}; {shortest:.3f} to {longest:.3f} s; {over} longer than {HEAR_SAMPLE_SECONDS} s; {media_bytes} B")
        for fold in FOLDS:
            first_long = next(clip_id_of(r["stem"]) for r, s in zip(derived, secs, strict=True) if r["fold"] == fold and s > HEAR_SAMPLE_SECONDS)
            if first_long != SMOKE_LONG[fold]:
                raise SystemExit(f"{fold}: the first clip longer than {HEAR_SAMPLE_SECONDS} s is {first_long!r}, SMOKE_LONG says {SMOKE_LONG[fold]!r}")

    # 3. manifest.csv.gz + classes.csv.
    splits = [r["fold"] for r in derived]
    smoke = smoke_marks(splits, [[r["label"]] for r in derived], at_least=SMOKE_PER_FOLD, at_most=SMOKE_PER_FOLD)
    # every fold's smoke rows hold one clip longer than HEAR's 11.26 s: it fills the whole trimmed-and-padded input, so
    # no token position is zero padding in every smoke clip of a fold (features validate would refuse: E_DEAD_ROWS)
    index = {clip_id_of(r["stem"]): i for i, r in enumerate(derived)}
    for fold, stem in SMOKE_LONG.items():
        if derived[index[stem]]["fold"] != fold:
            raise SystemExit(f"SMOKE_LONG {stem!r} is not in {fold}")
        smoke[index[stem]] = "1"
    rows_out = [[clip_id_of(r["stem"]), r["label"], r["fold"], f"included/{clip_id_of(r['stem'])}.wav", p, s]
                for r, p, s in zip(derived, pid, smoke, strict=True)]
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

    # 4. the manifest.upstream block (paste into benchmark.yaml).
    report = {
        "manifest": {"sha256": manifest_sha, "classes_sha256": classes_sha, "rows": len(rows_out)},
        "upstream": {
            "source": UPSTREAM_SOURCE,
            "sha256": ZIP_SHA256,
            "rows": TOTAL_UPSTREAM,
            "upstream_files": {f"vocal_imitation_set/{ZIP_NAME}": ZIP_SHA256,
                               f"vocal_imitation_set/{MEMBERS_NAME}": MEMBERS_SHA256,
                               f"vocal_imitation_set/{TXT_REL}": TXT_SHA256,
                               **HEAR_UPSTREAM_FILES},
            "curation": {
                "total_upstream": TOTAL_UPSTREAM,
                "per_split": {f: {"listed": fold_counts[f], "staged": fold_counts[f], "missing": 0} for f in FOLDS},
                "excluded": {EXCLUDED_REASON: TOTAL_UPSTREAM - LISTED},
                "short_clips": 0,
                "leakage_audit": {
                    "against": f"participants across HEAR's 3 folds (drawn over files, not participants): {parts_multi} of {len(part_folds)} participant ids in several folds; kept, HEAR's protocol",
                    "excluded": 0,
                },
            },
        },
        "derived": {
            "seed": seed,
            "per_class_min_max": [min(per_class.values()), max(per_class.values())],
            "smoke_rows": dict(sorted(Counter(f for f, s in zip(splits, smoke, strict=True) if s).items())),
            "sample_rates": rates or None,
            "shortest_s": round(shortest, 4) if shortest is not None else None,
            "longest_s": round(longest, 4) if longest is not None else None,
            "longer_than_hear_s": over if not args.no_media else None,
            "media_bytes": media_bytes or None,
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
