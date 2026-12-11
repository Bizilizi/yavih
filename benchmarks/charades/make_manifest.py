#!/usr/bin/env python
"""Freeze the yavih ``charades`` manifest from the official Charades v1 annotation files.

Inputs (all read-only; each sha256 asserted before anything is written), from ``Charades.zip`` of the official
release (AI2, https://prior.allenai.org/projects/charades;
https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades.zip, 3 519 822 B, sha256
``c616913e…``), extracted by ``yavih bench prepare charades 02`` into ``<media_root>/Charades/``:

* ``Charades_v1_train.csv`` (3 622 045 B, sha256 ``59273c6d…``): 7 985 videos;
* ``Charades_v1_test.csv`` (1 173 833 B, sha256 ``8b8b207b…``): 1 863 videos;
  columns ``id, subject, scene, quality, relevance, verified, script, objects, descriptions, actions, length``,
  RFC 4180 quoting (``script`` and ``descriptions`` hold commas and newlines: read with ``csv.DictReader``);
  ``actions`` is ``"c092 11.90 21.20;c147 0.00 12.60"`` (class, start s, end s);
* ``Charades_v1_classes.txt`` (4 672 B, sha256 ``7b95127e…``): 157 lines ``c000 Holding some clothes``;
* with media, the staged ``<media_root>/Charades_v1_480/`` (the directory of ``Charades_v1_480.zip``) for
  presence only (one ``os.scandir``).

The task is the official video-level classification of ``Charades_v1_classify.m`` (in the same zip): a video's
labels are the set of classes in its ``actions`` field, and MAP is the mean over the 157 classes of the AP over
the test videos. The script gives a test video with an empty ``actions`` field no id (it is scored ``-inf`` with
no label, i.e. it never ranks above a positive), so in effect it scores the labelled test videos only; SEVERE's
PySlowFast frame lists (``train.csv`` 7 811 and ``val.csv`` 1 814 videos) are the same population.

Each labelled video becomes one row, in file order, train file first: ``clip_id`` = ``id`` (5 characters),
``rel_media`` = ``Charades_v1_480/<id>.mp4``, ``labels`` = the distinct classes of ``actions`` as class ids
(``c000``-``c156``, ``manifest.label.class_key: mid``) sorted by index and joined with ``;``, ``split`` =
``train`` / ``test``, ``length_s`` = the official ``length`` column (seconds, as published), ``verified`` =
the ``verified`` column (``Yes`` / ``No``; provenance, never handed over). ``classes.csv`` is ``index,name,mid``
in file order of ``Charades_v1_classes.txt`` (``mid`` = ``c000``, ``name`` = the description).

Curation: the 174 train and 49 test videos whose ``actions`` field is empty are excluded
(``curation.excluded``: ``train_no_actions``, ``test_no_actions``), as the official scorer and SEVERE's frame
lists drop them. Nothing else is excluded; ``verified = No`` videos stay, as in every protocol. The train split is
not capped (``protocol.train_draw: null``). Asserted: unique ids, no id and no subject in both splits
(``leakage_audit``), every class with a positive in both splits.

The ``smoke`` column (``yavih.freeze.smoke_marks``, outside every hash) marks, per split in file order, rows until
every class has one positive, at most 32 rows per split.

Outputs, byte-identical on re-run (``yavih.freeze``: gzip ``mtime=0``, no file name, ``\\n`` line ends):
``manifest.csv.gz`` (``clip_id,rel_media,labels,split,length_s,verified,smoke``) and ``classes.csv``; the
``manifest.upstream`` block (``source``, ``sha256``, ``rows``, ``upstream_files``, ``curation``) and the manifest
digests are printed as JSON on stdout for ``benchmark.yaml``.

Usage::

    python "$(yavih bench path charades)/make_manifest.py" --media-root "$(yavih config get charades.media_root)"
    python "$(yavih bench path charades)/make_manifest.py" --check     # re-derive, compare, write nothing
    python "$(yavih bench path charades)/make_manifest.py" --no-media --metadata DIR --check

``--media-root`` defaults to the configured ``[data.charades] media_root``
(``YAVIH_DATA__CHARADES__MEDIA_ROOT``); the three annotation files are read from ``--metadata DIR`` (default:
``<media_root>/Charades``). ``--no-media`` re-freezes from the annotation files alone (no presence check).
``--check`` exits 1 when the re-derived ``manifest.csv.gz`` or ``classes.csv`` differs from the committed files.
Writing rewrites the folder, so run it in a git checkout of https://github.com/Bizilizi/yavih;
``yavih bench prepare charades 03`` runs it with the checks, then ``yavih bench verify``.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from yavih import config
from yavih.freeze import csv_bytes, gzip_bytes, smoke_marks, write_if_changed

HERE = Path(__file__).resolve().parent

# Pinned upstream files: the members of Charades.zip (sha256 ARCHIVE_SHA256) the freeze reads.
ARCHIVE = "Charades.zip"
ARCHIVE_SHA256 = "c616913ef79c2ddde06d9c562eae57bb8901d459d7568a0d27bf09cbf33ae866"
UPSTREAM_FILES = {
    "Charades_v1_train.csv": "59273c6dc2139ec7eb95b980fd26bc8529774b1ede0602f6ca90b546ed12f0fc",
    "Charades_v1_test.csv": "8b8b207b55fb95b949018027f69d83bd46cd844d15834f8f592ee8e7446173eb",
    "Charades_v1_classes.txt": "7b95127e60300d6a69849d161869eb3e9657fa320fc9e92b6f2c9403b49c1887",
}
SPLIT_FILES = (("train", "Charades_v1_train.csv"), ("test", "Charades_v1_test.csv"))
UPSTREAM_ROWS = {"train": 7985, "test": 1863}
NO_ACTIONS = {"train": 174, "test": 49}
TOTAL_UPSTREAM = sum(UPSTREAM_ROWS.values())
NUM_CLASSES = 157
META_DIR = "Charades"
MEDIA_DIR = "Charades_v1_480"
UPSTREAM_SOURCE = ("official Charades v1 release (AI2), Charades.zip: Charades_v1_train.csv + Charades_v1_test.csv "
                   "+ Charades_v1_classes.txt")
CSV_COLUMNS = ["id", "subject", "scene", "quality", "relevance", "verified", "script", "objects", "descriptions",
               "actions", "length"]

MANIFEST_COLUMNS = ["clip_id", "rel_media", "labels", "split", "length_s", "verified", "smoke"]
CLASSES_COLUMNS = ["index", "name", "mid"]
ID_RE = re.compile(r"[A-Z0-9]{5}")
CLASS_RE = re.compile(r"(c\d{3}) (\S.*)")
ACTION_RE = re.compile(r"(c\d{3}) (\d+(?:\.\d+)?) (\d+(?:\.\d+)?)")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_inputs(metadata: Path, pins: dict[str, str] | None = None) -> dict[str, bytes]:
    pins = UPSTREAM_FILES if pins is None else pins
    blobs = {}
    for name, want in pins.items():
        p = metadata / name
        if not p.is_file():
            raise SystemExit(f"{p} not found: pass --metadata <dir holding {', '.join(pins)}>")
        blobs[name] = p.read_bytes()
        got = sha256_bytes(blobs[name])
        if got != want:
            raise SystemExit(f"{p} has sha256 {got}, expected {want}; refusing to freeze from a different file")
    return blobs


def parse_classes(data: bytes) -> list[tuple[str, str]]:
    """``Charades_v1_classes.txt`` -> ``[(mid, name)]`` in file order (``c000`` … ``c156``)."""
    out = []
    for i, line in enumerate(data.decode("utf-8").splitlines()):
        m = CLASS_RE.fullmatch(line.rstrip())
        if not m or m.group(1) != f"c{i:03d}":
            raise SystemExit(f"Charades_v1_classes.txt line {i + 1} {line!r} is not 'c{i:03d} <description>'")
        out.append((m.group(1), m.group(2)))
    if len(out) != NUM_CLASSES or len({n for _, n in out}) != NUM_CLASSES:
        raise SystemExit(f"Charades_v1_classes.txt: {len(out)} classes, expected {NUM_CLASSES} distinct")
    return out


def video_labels(actions: str, index: dict[str, int], where: str) -> list[str]:
    """``"c092 11.90 21.20;c147 0.00 12.60"`` -> the distinct class ids sorted by index (``[]`` when empty)."""
    if not actions:
        return []
    mids = set()
    for a in actions.split(";"):
        m = ACTION_RE.fullmatch(a)
        if not m or m.group(1) not in index:
            raise SystemExit(f"{where}: action {a!r} is not '<class> <start> <end>' with a known class")
        mids.add(m.group(1))
    return sorted(mids, key=index.__getitem__)


def derive(blobs: dict[str, bytes]) -> dict:
    """Rows and classes from the parsed upstream files (file order), with the invariants asserted."""
    classes = parse_classes(blobs["Charades_v1_classes.txt"])
    index = {mid: i for i, (mid, _) in enumerate(classes)}
    rows: list[list[str]] = []
    excluded: dict[str, int] = {}
    per_split_classes: dict[str, Counter] = {}
    subjects: dict[str, set[str]] = {}
    verified_no: Counter = Counter()
    for split, fname in SPLIT_FILES:
        reader = csv.DictReader(io.StringIO(blobs[fname].decode("utf-8"), newline=""))
        if reader.fieldnames != CSV_COLUMNS:
            raise SystemExit(f"{fname}: columns {reader.fieldnames} != {CSV_COLUMNS}")
        entries = list(reader)
        if len(entries) != UPSTREAM_ROWS[split]:
            raise SystemExit(f"{fname}: {len(entries)} videos, expected {UPSTREAM_ROWS[split]}")
        counts: Counter = Counter()
        empty = 0
        subjects[split] = set()
        for e in entries:
            vid = e["id"]
            if not ID_RE.fullmatch(vid):
                raise SystemExit(f"{fname}: id {vid!r} is not 5 characters [A-Z0-9]")
            if e["verified"] not in ("Yes", "No"):
                raise SystemExit(f"{fname}: {vid} has verified {e['verified']!r}")
            if not float(e["length"]) > 0:
                raise SystemExit(f"{fname}: {vid} has length {e['length']!r}")
            subjects[split].add(e["subject"])
            labels = video_labels(e["actions"], index, f"{fname} {vid}")
            if not labels:
                empty += 1
                continue
            counts.update(labels)
            verified_no[split] += e["verified"] == "No"
            rows.append([vid, f"{MEDIA_DIR}/{vid}.mp4", ";".join(labels), split, e["length"], e["verified"]])
        if empty != NO_ACTIONS[split]:
            raise SystemExit(f"{fname}: {empty} videos without actions, expected {NO_ACTIONS[split]}")
        excluded[f"{split}_no_actions"] = empty
        if len(counts) != NUM_CLASSES:
            raise SystemExit(f"{fname}: {NUM_CLASSES - len(counts)} classes have no labelled video")
        per_split_classes[split] = counts
    ids = [r[0] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("an id appears twice across Charades_v1_train.csv and Charades_v1_test.csv")
    if subjects["train"] & subjects["test"]:
        raise SystemExit(f"subjects in both splits: {sorted(subjects['train'] & subjects['test'])[:5]}")
    smoke = smoke_marks([r[3] for r in rows], [r[2].split(";") for r in rows])
    rows = [r + [s] for r, s in zip(rows, smoke, strict=True)]
    return {"rows": rows, "classes": classes, "excluded": excluded, "per_split_classes": per_split_classes,
            "verified_no": dict(verified_no), "subjects": {s: len(v) for s, v in subjects.items()}}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--media-root", type=Path, default=None, help="the staged Charades root (Charades/, Charades_v1_480/); default the configured [data.charades] media_root")
    p.add_argument("--metadata", type=Path, default=None, help="directory holding the three annotation files (default: <media root>/Charades)")
    p.add_argument("--no-media", action="store_true", help="skip the presence check (re-freeze from --metadata alone)")
    p.add_argument("--out", type=Path, default=HERE, help="benchmark folder to write (default: this folder)")
    p.add_argument("--check", action="store_true", help="re-derive and compare with the committed manifest.csv.gz and classes.csv; write nothing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None, *, pins: dict[str, str] | None = None) -> int:
    """``pins`` replaces the pinned sha256s (the folder test's stand-in files only)."""
    args = parse_args(argv)
    if args.no_media and args.metadata is None:
        raise SystemExit("--no-media needs --metadata (a directory holding the three annotation files)")
    media_root = None
    if not args.no_media:
        try:
            media_root = config.folder_root(HERE, "media_root", args.media_root)
        except config.ConfigError as e:
            raise SystemExit(f"pass --media-root or configure the Charades root ([data.charades] media_root): {e}") from None
    metadata: Path = args.metadata or media_root / META_DIR
    log = lambda m: print(f"[make_manifest charades] {m}", file=sys.stderr)  # noqa: E731

    blobs = read_inputs(metadata, pins)
    d = derive(blobs)
    rows = d["rows"]
    log(f"annotations: {len(rows)} labelled videos, {NUM_CLASSES} classes; excluded {d['excluded']}")

    missing: Counter = Counter()
    if args.no_media:
        log("--no-media: presence assumed (staged == listed)")
    else:
        media_dir = media_root / MEDIA_DIR
        present = {e.name for e in os.scandir(media_dir)} if media_dir.is_dir() else set()
        for r in rows:
            if r[1].split("/", 1)[1] not in present:
                missing[r[3]] += 1
        log(f"presence: {len(present)} files in {media_dir}; missing per split {dict(missing) or 0}")

    manifest_data = csv_bytes(MANIFEST_COLUMNS, rows)
    classes_data = csv_bytes(CLASSES_COLUMNS, [[str(i), name, mid] for i, (mid, name) in enumerate(d["classes"])])
    manifest_sha, classes_sha = sha256_bytes(manifest_data), sha256_bytes(classes_data)
    if args.check:
        same_m = gzip.decompress((args.out / "manifest.csv.gz").read_bytes()) == manifest_data
        same_c = (args.out / "classes.csv").read_bytes() == classes_data
        log(f"--check: manifest.csv {'identical' if same_m else 'DIFFERS'} (sha256 {manifest_sha[:16]}…); "
            f"classes.csv {'identical' if same_c else 'DIFFERS'} (sha256 {classes_sha[:16]}…)")
        if not (same_m and same_c):
            return 1
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        cm = write_if_changed(args.out / "manifest.csv.gz", gzip_bytes(manifest_data))
        cc = write_if_changed(args.out / "classes.csv", classes_data)
        log(f"manifest.csv.gz {'written' if cm else 'unchanged'} ({len(rows)} rows); classes.csv {'written' if cc else 'unchanged'}")

    n = {s: sum(1 for r in rows if r[3] == s) for s in UPSTREAM_ROWS}
    pos = d["per_split_classes"]
    report = {
        "manifest": {"sha256": manifest_sha, "classes_sha256": classes_sha, "rows": len(rows)},
        "upstream": {
            "source": UPSTREAM_SOURCE,
            "sha256": UPSTREAM_FILES["Charades_v1_test.csv"],
            "rows": TOTAL_UPSTREAM,
            "upstream_files": {ARCHIVE: ARCHIVE_SHA256, **UPSTREAM_FILES},
            "curation": {
                "total_upstream": TOTAL_UPSTREAM,
                "per_split": {s: {"listed": n[s], "staged": n[s] - missing[s], "missing": missing[s]} for s in UPSTREAM_ROWS},
                "excluded": d["excluded"],
                "short_clips": 0,
                "leakage_audit": {"against": "train/test id and subject overlap of the two CSVs (asserted empty)", "excluded": 0},
            },
        },
        "derived": {
            "positives_per_class": {s: {"min": min(c.values()), "max": max(c.values())} for s, c in pos.items()},
            "labels_per_video": {s: round(sum(c.values()) / n[s], 4) for s, c in pos.items()},
            "verified_no": d["verified_no"],
            "subjects": d["subjects"],
            "map_floor_test": round(sum(pos["test"].values()) / (NUM_CLASSES * n["test"]), 6),
            "smoke_rows": {s: sum(1 for r in rows if r[3] == s and r[-1]) for s in UPSTREAM_ROWS},
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
