#!/usr/bin/env python
"""Freeze the yavih ``fsd18_kaggle`` manifest from the official FSDKaggle2018 metadata.

Inputs (all read-only), from Zenodo record 2552860 (FSDKaggle2018 v1.0, DOI 10.5281/zenodo.2552860):

* ``FSDKaggle2018.meta/train_post_competition.csv`` (9 473 rows: ``fname,label,manually_verified,freesound_id,
  license``; sha256 ``02303c4f…``) and ``FSDKaggle2018.meta/test_post_competition_scoring_clips.csv`` (1 600 rows:
  ``fname,label,usage,freesound_id,license``; sha256 ``88ba09af…``), both inside ``FSDKaggle2018.meta.zip``
  (md5 ``f16828ac8be0e5285b9175a12f90d784``). Each file is pinned by sha256 below; another file is refused.
  The rows are the train file then the test file, each in file order: ``clip_id`` = the ``fname`` stem,
  ``labels`` = ``label`` (one class per clip), ``split`` = ``train`` / ``test``, ``rel_path`` =
  ``FSDKaggle2018.audio_{train,test}/<fname>``, and the upstream columns ``manually_verified`` (train rows;
  empty on test rows, which are all manually verified), ``usage`` (``Public`` / ``Private``, the Kaggle
  leaderboard a test clip scored on; empty on train rows), ``freesound_id`` and ``license``.
* ``classes.csv`` (``index,name``) is the 41 distinct labels in ascending order of name, the class map of the
  official DCASE 2018 Task 2 baseline (``task2/make_class_map.py``).
* the staged wavs under ``<media_root>/FSDKaggle2018.audio_{train,test}/`` for presence (one ``os.scandir`` per
  directory) and for the ``duration_s`` column (frames / sample rate from the WAV header, 3 decimals).

Curation: none. Every upstream row is frozen (the competition's "padding" test clips are not part of the
release). No train draw: the probe trains on all 9 473 train clips, verified and non-verified, as X-ARES does.
Leakage audit: ``freesound_id`` is unique within train and shared by no train and test row (asserted).

Smoke rows (the ``smoke`` column, outside every hash; ``yavih.freeze.smoke_marks``): in file order, a row is
marked while it brings a class or a value of ``manually_verified`` (train) / ``usage`` (test) not yet marked,
at most 8 rows per split.

Outputs, byte-identical on re-run: ``manifest.csv.gz`` (gzip ``mtime=0``, no file name), ``classes.csv``, and
the ``manifest.upstream`` block (hashes, ``upstream_files``, ``curation``) printed as JSON on stdout with a few
derived facts (paste into ``benchmark.yaml``; ``tests/test_folder.py`` re-checks the sums). ``--check`` writes
nothing and exits 1 unless the re-derived files equal the committed ones.

Usage::

    python "$(yavih bench path fsd18_kaggle)/make_manifest.py" --media-root "$(yavih config get fsd18_kaggle.media_root)"
    python "$(yavih bench path fsd18_kaggle)/make_manifest.py" --check     # re-derive, compare, write nothing
    python "$(yavih bench path fsd18_kaggle)/make_manifest.py" --no-media --metadata DIR --check

``--media-root`` defaults to the configured ``[data.fsd18_kaggle] media_root``
(``YAVIH_DATA__FSD18_KAGGLE__MEDIA_ROOT``). ``--metadata DIR`` is a directory holding the two CSVs (default
``<media_root>/FSDKaggle2018.meta``). ``--no-media`` re-freezes from ``--metadata`` alone: no presence check, and
``duration_s`` is taken from the committed ``manifest.csv.gz``. Writing rewrites the folder, so run it in a git
checkout of https://github.com/Bizilizi/yavih installed with ``pip install -e``; the full re-freeze, with the
pinned checks and ``bench verify``, is ``yavih bench prepare fsd18_kaggle 03``.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from yavih import config
from yavih.freeze import csv_bytes, gzip_bytes, smoke_marks, write_if_changed

HERE = Path(__file__).resolve().parent

RECORD = "Zenodo 2552860, FSDKaggle2018 v1.0"
META_DIR = "FSDKaggle2018.meta"
TRAIN_CSV = "train_post_competition.csv"
TEST_CSV = "test_post_competition_scoring_clips.csv"
# Pinned sha256 of the official metadata files (FSDKaggle2018.meta.zip, Zenodo md5 f16828ac8be0e5285b9175a12f90d784).
METADATA_SHA256 = {
    TRAIN_CSV: "02303c4fdf01ad8b35059b0cda9bbbd016fba1f083c18efaf6cb4a1409af7752",
    TEST_CSV: "88ba09afc1b92e866584f3c8d69531098126e707f41bea094c1642bd32eca587",
}
TRAIN_HEADER = ["fname", "label", "manually_verified", "freesound_id", "license"]
TEST_HEADER = ["fname", "label", "usage", "freesound_id", "license"]
AUDIO_DIRS = {"train": "FSDKaggle2018.audio_train", "test": "FSDKaggle2018.audio_test"}

N_TRAIN, N_TEST, NUM_CLASSES = 9473, 1600, 41
TOTAL_UPSTREAM = N_TRAIN + N_TEST
SMOKE_AT_MOST = 8

MANIFEST_COLUMNS = ["clip_id", "labels", "split", "rel_path", "manually_verified", "usage", "freesound_id", "license", "duration_s"]
CLASSES_COLUMNS = ["index", "name"]


# ----------------------------------------------------------------------------- helpers


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path, header: list[str]) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != header:
            raise SystemExit(f"{path}: unexpected header {reader.fieldnames}, expected {header}")
        return list(reader)


def derive_rows(train: list[dict[str, str]], test: list[dict[str, str]]) -> list[dict[str, str]]:
    """Manifest rows (without ``duration_s``): the train file then the test file, each in file order."""
    rows = []
    for split, src in (("train", train), ("test", test)):
        for r in src:
            fname = r["fname"].strip()
            if not fname.endswith(".wav"):
                raise SystemExit(f"{split}: fname {fname!r} is not a .wav")
            rows.append({
                "clip_id": fname[:-4], "labels": r["label"].strip(), "split": split,
                "rel_path": f"{AUDIO_DIRS[split]}/{fname}",
                "manually_verified": r["manually_verified"].strip() if split == "train" else "",
                "usage": r["usage"].strip() if split == "test" else "",
                "freesound_id": r["freesound_id"].strip(), "license": r["license"].strip(),
            })
    return rows


def wav_duration(path: str) -> tuple[float, int]:
    """``(frames / samplerate, PCM bytes)`` from the WAV header (no sample data read)."""
    import soundfile as sf

    info = sf.info(path)
    return info.frames / info.samplerate, 44 + 2 * info.frames * info.channels


def committed_durations(path: Path) -> dict[str, str]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        return {r["clip_id"]: r["duration_s"] for r in csv.DictReader(fh)}


# ----------------------------------------------------------------------------- main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--media-root", type=Path, default=None, help="the staged release (FSDKaggle2018.audio_train/, FSDKaggle2018.audio_test/, FSDKaggle2018.meta/); default the configured [data.fsd18_kaggle] media_root")
    p.add_argument("--metadata", type=Path, default=None, help=f"directory holding {TRAIN_CSV} and {TEST_CSV} (default: <media-root>/{META_DIR})")
    p.add_argument("--no-media", action="store_true", help="skip presence and WAV-header reads; duration_s from the committed manifest.csv.gz (needs --metadata)")
    p.add_argument("--out", type=Path, default=HERE, help="directory to write manifest.csv.gz and classes.csv to (default: this folder)")
    p.add_argument("--check", action="store_true", help="re-derive and compare against the committed manifest.csv.gz and classes.csv; write nothing")
    p.add_argument("--workers", type=int, default=16, help="threads for WAV header reads (network file systems are latency bound)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.no_media and args.metadata is None:
        raise SystemExit("--no-media needs --metadata (a directory holding the two FSDKaggle2018.meta CSVs)")
    media_root = None
    if not args.no_media:
        try:
            media_root = config.folder_root(HERE, "media_root", args.media_root)
        except config.ConfigError as e:
            raise SystemExit(f"pass --media-root or configure the FSDKaggle2018 media root: {e}") from None
    meta_dir: Path = args.metadata or (media_root / META_DIR)
    log = lambda m: print(f"[make_manifest fsd18_kaggle] {m}", file=sys.stderr)  # noqa: E731

    # 1. the official metadata, sha-pinned.
    upstream_files: dict[str, str] = {}
    for name, want in METADATA_SHA256.items():
        path = meta_dir / name
        if not path.is_file():
            raise SystemExit(f"{path} not found: unzip FSDKaggle2018.meta.zip into the media root (prepare step 02)")
        got = sha256_file(path)
        if got != want:
            raise SystemExit(f"{path} has sha256 {got}, expected {want} (the official {RECORD} file)")
        upstream_files[f"{META_DIR}/{name}"] = got
    train = read_csv(meta_dir / TRAIN_CSV, TRAIN_HEADER)
    test = read_csv(meta_dir / TEST_CSV, TEST_HEADER)
    if (len(train), len(test)) != (N_TRAIN, N_TEST):
        raise SystemExit(f"{len(train)} train / {len(test)} test rows, expected {N_TRAIN} / {N_TEST}")
    rows = derive_rows(train, test)

    # 2. invariants the protocol rests on.
    ids = [r["clip_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate clip_id across the train and test files")
    names = sorted({r["labels"] for r in rows})
    if len(names) != NUM_CLASSES or {r["labels"] for r in rows if r["split"] == "test"} != set(names):
        raise SystemExit(f"{len(names)} classes, expected {NUM_CLASSES} present in both splits")
    if {r["manually_verified"] for r in rows if r["split"] == "train"} != {"0", "1"}:
        raise SystemExit("manually_verified must be 0 or 1 on every train row")
    if {r["usage"] for r in rows if r["split"] == "test"} != {"Public", "Private"}:
        raise SystemExit("usage must be Public or Private on every test row")
    fs_train = [r["freesound_id"] for r in rows if r["split"] == "train"]
    fs_test = {r["freesound_id"] for r in rows if r["split"] == "test"}
    if len(set(fs_train)) != len(fs_train) or set(fs_train) & fs_test:
        raise SystemExit("freesound_id is repeated within train or shared by train and test (leakage audit failed)")
    class_index = {n: i for i, n in enumerate(names)}

    # 3. presence (one scandir per directory) and WAV headers, or the committed durations.
    missing: Counter = Counter()
    pcm_bytes = 0
    durations: dict[str, str] = {}
    if args.no_media:
        committed = committed_durations(HERE / "manifest.csv.gz")
        lost = [c for c in ids if c not in committed]
        if lost:
            raise SystemExit(f"--no-media: {len(lost)} rows have no duration_s in the committed manifest.csv.gz")
        durations = {c: committed[c] for c in ids}
        log("--no-media: presence assumed (staged == listed), duration_s from the committed manifest")
    else:
        present = {}
        for split, d in AUDIO_DIRS.items():
            p = media_root / d
            present[split] = {e.name for e in os.scandir(p)} if p.is_dir() else set()
            log(f"{d}/: {len(present[split])} files")
        for r in rows:
            if r["rel_path"].split("/", 1)[1] not in present[r["split"]]:
                missing[r["split"]] += 1
        if sum(missing.values()):
            raise SystemExit(f"{dict(missing)} wavs missing under {media_root}: extract both audio zips (prepare step 02)")
        paths = [str(media_root / r["rel_path"]) for r in rows]
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for r, (dur, nbytes) in zip(rows, pool.map(wav_duration, paths), strict=True):
                durations[r["clip_id"]] = f"{dur:.3f}"
                pcm_bytes += nbytes
        log(f"WAV headers read for {len(paths)} wavs (~{pcm_bytes / 1e9:.2f} GB of PCM)")

    # 4. the smoke rows: classes and the upstream flag of each split, in file order.
    splits = [r["split"] for r in rows]
    groups = [(r["labels"], f"verified:{r['manually_verified']}" if r["split"] == "train" else f"usage:{r['usage']}") for r in rows]
    smoke = smoke_marks(splits, groups, at_most=SMOKE_AT_MOST)

    # 5. manifest.csv.gz + classes.csv (fixed column and row order).
    rows_out = [[*(r[c] for c in MANIFEST_COLUMNS[:-1]), durations[r["clip_id"]], s] for r, s in zip(rows, smoke, strict=True)]
    manifest_data = csv_bytes([*MANIFEST_COLUMNS, "smoke"], rows_out)
    classes_data = csv_bytes(CLASSES_COLUMNS, [[str(i), n] for n, i in class_index.items()])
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
        out: Path = args.out
        out.mkdir(parents=True, exist_ok=True)
        changed_m = write_if_changed(out / "manifest.csv.gz", gzip_bytes(manifest_data))
        changed_c = write_if_changed(out / "classes.csv", classes_data)
        log(f"manifest.csv.gz {'written' if changed_m else 'unchanged'} ({len(rows_out)} rows, sha256 {manifest_sha[:16]}…); "
            f"classes.csv {'written' if changed_c else 'unchanged'} (sha256 {classes_sha[:16]}…)")

    # 6. the manifest.upstream block (paste into benchmark.yaml) and derived facts.
    count = Counter(splits)
    train_counts = Counter(r["labels"] for r in rows if r["split"] == "train")
    test_counts = Counter(r["labels"] for r in rows if r["split"] == "test")
    dur = [float(durations[c]) for c in ids]
    report = {
        "manifest": {"sha256": manifest_sha, "classes_sha256": classes_sha, "rows": len(rows_out)},
        "upstream": {
            "source": f"{META_DIR}/{TRAIN_CSV} + {TEST_CSV} ({RECORD})",
            "sha256": upstream_files[f"{META_DIR}/{TRAIN_CSV}"],
            "rows": TOTAL_UPSTREAM,
            "upstream_files": upstream_files,
            "curation": {
                "total_upstream": TOTAL_UPSTREAM,
                "per_split": {s: {"listed": count[s], "staged": count[s] - missing[s], "missing": missing[s]} for s in ("train", "test")},
                "excluded": {},
                "short_clips": 0,
                "leakage_audit": {"against": "freesound_id: unique within train, none shared by train and test", "excluded": 0},
            },
        },
        "derived": {
            "train_verified": sum(1 for r in rows if r["manually_verified"] == "1"),
            "test_usage": dict(Counter(r["usage"] for r in rows if r["split"] == "test")),
            "train_per_class_min_max": [min(train_counts.values()), max(train_counts.values())],
            "test_per_class_min_max": [min(test_counts.values()), max(test_counts.values())],
            "train_majority_class": names[max(range(NUM_CLASSES), key=lambda i: (train_counts[names[i]], -i))],
            "duration_s_min_max": [min(dur), max(dur)],
            "clips_under_1s": {s: sum(1 for c, sp in zip(ids, splits, strict=True) if sp == s and float(durations[c]) < 1.0) for s in ("train", "test")},
            "smoke_rows": dict(Counter(sp for sp, m in zip(splits, smoke, strict=True) if m)),
            "budget_media_gb_pcm": round(pcm_bytes / 1e9, 3) if pcm_bytes else None,
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
