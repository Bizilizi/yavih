#!/usr/bin/env python
"""Freeze the yavih ``urbansound8k`` manifest from the official UrbanSound8K metadata.

Inputs (all read-only):

* the official metadata ``<media_root>/metadata/UrbanSound8K.csv`` from the release archive
  ``UrbanSound8K.tar.gz`` (Zenodo record 1203745, v1.0.0; archive md5 ``9aa69802bbf37fb986f71ec1483a196e``;
  the CSV's sha256 is pinned in ``METADATA_SHA256``). The rows are derived from it in file order:
  ``clip_id`` = the slice file name without ``.wav``, ``labels`` = ``class``, ``split`` = ``fold`` (the official
  fold 1–10), ``rel_path`` = ``audio/fold<fold>/<slice_file_name>``, plus ``fsid`` (the Freesound source
  recording), ``start`` and ``end`` (the slice's seconds within that recording) and ``salience`` (1 foreground,
  2 background), all ``role: extra``. The same file drives the fold-leakage audit (``fsid`` groups across folds):
  five Freesound recordings / 152 slices sit in two folds, always under two different classes (one sound in one
  fold, another sound of the same recording in another); pinned in ``KNOWN_CROSS_FOLD_SOURCES`` and kept, since
  the official folds are the protocol.
* the staged wavs under ``<media_root>/audio/fold*/`` for presence (one ``os.scandir`` per fold) and, from the WAV
  headers only, ``curation.short_clips`` (clips shorter than ``protocol.clip_seconds`` = 4.0 s, the longest
  slice the authors cut) and the census of sample rates, channel counts and sample formats.

Outputs, byte-identical on re-run: ``manifest.csv.gz`` (gzip ``mtime=0``, no file name), ``classes.csv``
(``index,name`` = the sorted distinct labels, which is also the upstream ``classID`` order), and the
``manifest.upstream`` block (hashes, ``upstream_files``, ``curation``) printed as JSON on stdout (paste into
``benchmark.yaml``; ``tests/test_folder.py`` re-checks the sums).

No train draw: UrbanSound8K is 10-fold cross-validation on the predefined folds with every clip of the nine
training folds used, so ``protocol.train_draw`` is ``null``.

The last column, ``smoke``, marks the rows of ``yavih plan smoke`` (``yavih.freeze.smoke_marks``): in every fold, in
file order, rows until each class, each salience value and both a full 4 s slice and a shorter one have a row
(10 to 12 rows per fold). It is outside every hash.

Usage::

    python "$(yavih bench path urbansound8k)/make_manifest.py" --media-root "$(yavih config get urbansound8k.media_root)"
    python "$(yavih bench path urbansound8k)/make_manifest.py" --check     # re-derive, compare, write nothing
    python "$(yavih bench path urbansound8k)/make_manifest.py" --no-media --metadata UrbanSound8K.csv --check

``--media-root`` defaults to the configured ``[data.urbansound8k] media_root``
(``YAVIH_DATA__URBANSOUND8K__MEDIA_ROOT``). ``--no-media`` re-freezes from ``--metadata`` alone (no presence or
header checks). ``--check`` exits 1 when the re-derived ``manifest.csv.gz`` or ``classes.csv`` differs from the
committed files.

Asserted on every run: 8 732 rows, the ten official fold sizes, ten classes with the upstream ``classID`` equal to
the sorted-name index, and the five known cross-fold recordings. Writing rewrites the folder, so run it in a git
checkout of https://github.com/Bizilizi/yavih installed with ``pip install -e``. The full re-freeze, with the
pinned checks and ``bench verify``, then the folder tests::

    yavih bench prepare urbansound8k 03
    pytest "$(yavih bench path urbansound8k)/tests"
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from yavih import config
from yavih.freeze import csv_bytes, gzip_bytes, smoke_marks, write_if_changed

HERE = Path(__file__).resolve().parent

TOTAL_UPSTREAM = 8732           # UrbanSound8K release: 8 732 slices
NUM_CLASSES = 10
FOLDS = tuple(str(f) for f in range(1, 11))
FOLD_SIZES = {"1": 873, "2": 888, "3": 925, "4": 990, "5": 936, "6": 823, "7": 838, "8": 806, "9": 816, "10": 837}
CLIP_SECONDS = 4.0              # the longest slice the authors cut (a fact; never used to cut or pad)
# Five Freesound recordings occur in two folds, each fold under its own class (siren / engine_idling,
# street_music / jackhammer, car_horn / engine_idling, jackhammer / drilling, drilling / jackhammer; 152 slices).
# Kept: the official folds are the protocol (setup.md "Gotchas", curation.leakage_audit).
KNOWN_CROSS_FOLD_SOURCES = ("106905", "132016", "176638", "180937", "77751")

# Pinned upstream hashes.
ARCHIVE_MD5 = "9aa69802bbf37fb986f71ec1483a196e"   # Zenodo record 1203745, UrbanSound8K.tar.gz (6 023 741 708 B)
METADATA_SHA256 = "b207f7a53f9e5eb02a5dd71d58fb8b66c88c24c0637b926dc72d9d400a6a2354"
UPSTREAM_SOURCE = "Zenodo 1203745 (UrbanSound8K v1.0.0) UrbanSound8K.tar.gz: metadata/UrbanSound8K.csv"

MANIFEST_COLUMNS = ["clip_id", "labels", "split", "rel_path", "fsid", "start", "end", "salience", "smoke"]
CLASSES_COLUMNS = ["index", "name"]
METADATA_COLUMNS = ["slice_file_name", "fsID", "start", "end", "salience", "fold", "classID", "class"]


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


def build_class_index(labels: list[str]) -> dict[str, int]:
    """Sorted distinct labels of the full manifest (all folds) → contiguous indices."""
    return {label: i for i, label in enumerate(sorted(set(labels)))}


def derive_from_metadata(meta: list[dict[str, str]]) -> list[dict[str, str]]:
    """Manifest rows from ``metadata/UrbanSound8K.csv``, file order."""
    rows = []
    for r in meta:
        filename = r["slice_file_name"].strip()
        stem = filename[:-4] if filename.endswith(".wav") else filename
        fold = r["fold"].strip()
        rows.append({
            "clip_id": stem, "labels": r["class"].strip(), "split": fold, "rel_path": f"audio/fold{fold}/{filename}",
            "fsid": r["fsID"].strip(), "start": r["start"].strip(), "end": r["end"].strip(), "salience": r["salience"].strip(),
        })
    return rows


def is_short(r: dict[str, str]) -> bool:
    """A slice shorter than the 4 s the authors cut where the recording allowed it (from the metadata's start/end)."""
    return float(r["end"]) - float(r["start"]) < CLIP_SECONDS - 1e-3


def smoke_column(rows: list[dict[str, str]]) -> list[str]:
    """In every fold, rows until each class, each salience value and a full and a short slice have one."""
    groups = [[r["labels"], f"salience={r['salience']}", "short" if is_short(r) else "full"] for r in rows]
    return smoke_marks([r["split"] for r in rows], groups)


def wav_header(path: str) -> tuple[int, int, int, str]:
    import soundfile as sf  # header read only

    info = sf.info(path)
    return info.frames, info.samplerate, info.channels, info.subtype


# ----------------------------------------------------------------------------- main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--media-root", type=Path, default=None, help="the extracted UrbanSound8K directory (audio/fold1..10/, metadata/UrbanSound8K.csv); default the configured [data.urbansound8k] media_root (YAVIH_DATA__URBANSOUND8K__MEDIA_ROOT)")
    p.add_argument("--metadata", type=Path, default=None, help="metadata/UrbanSound8K.csv (default: <media-root>/metadata/UrbanSound8K.csv)")
    p.add_argument("--no-media", action="store_true", help="skip presence and WAV-header checks (re-freeze from --metadata alone)")
    p.add_argument("--out", type=Path, default=HERE, help="benchmark folder to write (default: this folder)")
    p.add_argument("--check", action="store_true", help="re-derive and compare against the committed manifest.csv.gz and classes.csv; write nothing")
    p.add_argument("--workers", type=int, default=16, help="threads for WAV header reads (network file system latency bound)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.no_media and args.metadata is None:
        raise SystemExit("--no-media needs --metadata (a copy of metadata/UrbanSound8K.csv)")
    media_root = None
    if not args.no_media:
        try:
            media_root = config.folder_root(HERE, "media_root", args.media_root)
        except config.ConfigError as e:
            raise SystemExit(f"pass --media-root or configure the extracted UrbanSound8K directory: {e}") from None
    meta_path = args.metadata or (media_root / "metadata" / "UrbanSound8K.csv")
    out: Path = args.out
    log = lambda m: print(f"[make_manifest urbansound8k] {m}", file=sys.stderr)  # noqa: E731

    # 1. the official metadata, file order.
    if not meta_path.is_file():
        raise SystemExit(f"{meta_path} not found: the manifest is derived from metadata/UrbanSound8K.csv")
    meta_sha = sha256_file(meta_path)
    if meta_sha != METADATA_SHA256:
        raise SystemExit(f"{meta_path} has sha256 {meta_sha}, expected {METADATA_SHA256} (UrbanSound8K v1.0.0, Zenodo 1203745)")
    meta = read_csv(meta_path, METADATA_COLUMNS)
    if len(meta) != TOTAL_UPSTREAM:
        raise SystemExit(f"{meta_path} has {len(meta)} rows, expected {TOTAL_UPSTREAM}")
    upstream = derive_from_metadata(meta)
    log(f"metadata: {len(upstream)} rows, sha256 {meta_sha[:16]}…")

    # 2. invariants the protocol rests on.
    ids = [r["clip_id"] for r in upstream]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate clip_id")
    fold_counts = Counter(r["split"] for r in upstream)
    if dict(fold_counts) != FOLD_SIZES:
        raise SystemExit(f"fold counts {dict(fold_counts)} are not the official {FOLD_SIZES}")
    class_index = build_class_index([r["labels"] for r in upstream])
    if len(class_index) != NUM_CLASSES:
        raise SystemExit(f"{len(class_index)} distinct labels, expected {NUM_CLASSES}")
    # upstream classID <-> class is a bijection and equals the sorted-name index (the X-ARES class map too).
    cid = {(r["class"], r["classID"]) for r in meta}
    if len(cid) != NUM_CLASSES or any(int(i) != class_index[c] for c, i in cid):
        raise SystemExit(f"classID is not the sorted-name index: {sorted(cid)}")
    if {r["salience"] for r in upstream} != {"1", "2"}:
        raise SystemExit("salience is not 1 (foreground) / 2 (background)")
    # Fold leakage audit: the authors keep all slices of one Freesound recording (fsID) in one fold; verify it.
    src_folds: dict[str, set[str]] = defaultdict(set)
    for r in upstream:
        src_folds[r["fsid"]].add(r["split"])
    leaking_sources = sorted(s for s, f in src_folds.items() if len(f) > 1)
    if tuple(leaking_sources) != tuple(sorted(KNOWN_CROSS_FOLD_SOURCES)):
        raise SystemExit(f"fsID groups spanning several folds changed: {leaking_sources} (expected {sorted(KNOWN_CROSS_FOLD_SOURCES)})")
    leak_clips = [r for r in upstream if r["fsid"] in KNOWN_CROSS_FOLD_SOURCES]
    for s in leaking_sources:  # each fold of a cross-fold recording holds its own class
        pairs = {(r["split"], r["labels"]) for r in leak_clips if r["fsid"] == s}
        if len({f for f, _ in pairs}) != len(pairs) or len({c for _, c in pairs}) != len(pairs):
            raise SystemExit(f"fsID {s} has a class in two folds: {sorted(pairs)}")
    leakage_against = (f"fsID Freesound source-recording groups across the 10 official folds (metadata/UrbanSound8K.csv): "
                       f"{len(leaking_sources)} groups / {len(leak_clips)} clips span two folds, always under different classes; kept")
    n_short_meta = sum(is_short(r) for r in upstream)
    log(f"leakage audit: {len(src_folds)} fsID groups; {len(leaking_sources)} span two folds ({len(leak_clips)} clips); kept, official folds; "
        f"{n_short_meta} slices shorter than {CLIP_SECONDS} s by start/end")

    # 3. presence (one scandir per fold) and WAV headers.
    missing_per_fold: Counter = Counter()
    short = 0
    wav_bytes = 0
    header_counts: Counter = Counter()
    if args.no_media:
        log("--no-media: presence assumed (staged == listed), short_clips from start/end")
        short = n_short_meta
    else:
        present: set[str] = set()
        for f in FOLDS:
            d = media_root / "audio" / f"fold{f}"
            if d.is_dir():
                present |= {f"audio/fold{f}/{e.name}" for e in os.scandir(d)}
        for r in upstream:
            if r["rel_path"] not in present:
                missing_per_fold[r["split"]] += 1
        if sum(missing_per_fold.values()):
            log(f"WARNING: {sum(missing_per_fold.values())} wavs missing: {dict(missing_per_fold)} (re-extract the archive)")
        staged = [r for r in upstream if r["rel_path"] in present]
        paths = [str(media_root / r["rel_path"]) for r in staged]
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for p, (frames, rate, ch, subtype) in zip(paths, pool.map(wav_header, paths), strict=True):
                header_counts[(rate, ch, subtype)] += 1
                wav_bytes += os.path.getsize(p)
                if frames < round(CLIP_SECONDS * rate):
                    short += 1
        log(f"WAV headers (rate, channels, subtype): {dict(header_counts)}; {short} shorter than {CLIP_SECONDS} s; {wav_bytes / 1e9:.3f} GB")

    # 4. manifest.csv.gz + classes.csv (fixed column and row order; the source's row order).
    smoke = smoke_column(upstream)
    rows_out = [[r[c] for c in MANIFEST_COLUMNS[:-1]] + [m] for r, m in zip(upstream, smoke, strict=True)]
    manifest_data = csv_bytes(MANIFEST_COLUMNS, rows_out)
    classes_data = csv_bytes(CLASSES_COLUMNS, [[str(i), name] for name, i in sorted(class_index.items(), key=lambda kv: kv[1])])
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
        out.mkdir(parents=True, exist_ok=True)
        changed_m = write_if_changed(out / "manifest.csv.gz", gzip_bytes(manifest_data))
        changed_c = write_if_changed(out / "classes.csv", classes_data)
        log(f"manifest.csv.gz {'written' if changed_m else 'unchanged'} ({len(rows_out)} rows, sha256 {manifest_sha[:16]}…); classes.csv {'written' if changed_c else 'unchanged'} (sha256 {classes_sha[:16]}…)")

    # 5. the manifest.upstream block (paste into benchmark.yaml).
    report = {
        "manifest": {"sha256": manifest_sha, "classes_sha256": classes_sha, "rows": len(rows_out),
                     "smoke_rows": {f: sum(1 for r, m in zip(upstream, smoke, strict=True) if m and r["split"] == f) for f in FOLDS}},
        "upstream": {
            "source": UPSTREAM_SOURCE,
            "sha256": meta_sha,
            "rows": TOTAL_UPSTREAM,
            "upstream_files": {"UrbanSound8K/metadata/UrbanSound8K.csv": meta_sha},
            "curation": {
                "total_upstream": TOTAL_UPSTREAM,
                "per_split": {
                    f: {"listed": fold_counts[f], "staged": fold_counts[f] - missing_per_fold[f], "missing": missing_per_fold[f]} for f in FOLDS
                },
                "excluded": {},
                "short_clips": short,
                "leakage_audit": {"against": leakage_against, "excluded": 0},
            },
        },
        "derived": {
            "fsid_groups": len(src_folds),
            "cross_fold_sources": {s: sorted({f"{r['split']}:{r['labels']}" for r in leak_clips if r["fsid"] == s}) for s in leaking_sources},
            "class_counts": dict(sorted(Counter(r["labels"] for r in upstream).items())),
            "salience_counts": dict(sorted(Counter(r["salience"] for r in upstream).items())),
            "short_by_start_end": n_short_meta,
            "wav_headers": {f"{k[0]}Hzx{k[1]}chx{k[2]}": v for k, v in sorted(header_counts.items())},
            "budget_media_gb": round(wav_bytes / 1e9, 3) if wav_bytes else None,
            "chance_acc": 1.0 / NUM_CLASSES,
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
