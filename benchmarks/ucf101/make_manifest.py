#!/usr/bin/env python
"""Freeze the yavih ``ucf101`` manifest from the official UCF101 action-recognition split lists.

Inputs (all read-only; each sha256 asserted before anything is written): the seven text files of
``UCF101TrainTestSplits-RecognitionTask.zip`` (113 943 B, sha256 ``5c0d1a53…``, Last-Modified 2013-10-18), linked
as "The Train/Test Splits for Action Recognition" on the official page https://www.crcv.ucf.edu/data/UCF101.php
and unpacked by ``yavih bench prepare ucf101 02`` into ``<media_root>/ucfTrainTestlist/``:

* ``classInd.txt`` (sha256 ``d7abbb76…``): ``<id> <ClassName>``, ids 1-101 in alphabetical order;
* ``trainlist0{1,2,3}.txt`` (``f7a4d7ab…``, ``3ea71453…``, ``c75af014…``): ``<Class>/<file>.avi <id>``, 9 537 /
  9 586 / 9 624 lines;
* ``testlist0{1,2,3}.txt`` (``81be4765…``, ``c9eec18f…``, ``f9cc029b…``): ``<Class>/<file>.avi``, 3 783 / 3 734 /
  3 696 lines;
* with media, the staged ``<media_root>/UCF-101/<Class>/`` directories (the RAR's tree) for presence only.

Every file has CRLF line ends; every line is read as is (the class directory ``HandstandPushups`` holds files named
``v_HandStandPushups_*``: paths are taken verbatim from the lists, class names from ``classInd.txt``).

The protocol is the authors' "Three Train/Test Splits" (the official page: "In order to keep the reported results
consistent, please follow Three Train/Test Splits"): accuracy on each split's test list, averaged over the three.
Each clip ``v_<Class>_g<GG>_c<CC>.avi`` belongs to one of 25 groups (clips of one group come from one long video),
and every split is a group partition: split k tests groups 7k-6..7k (``g01-07``, ``g08-14``, ``g15-21``) and trains
on the 18 other groups; ``g22-25`` are always trained on, never tested. The manifest therefore stores the group
block as the ``split`` value (``g01_07``, ``g08_14``, ``g15_21``, ``g22_25``, ``splits.folds``), and the folder's
scorer (``eval.py``) trains split k on every block but its held-out one. Asserted, so that this encoding is exactly
the six lists: for k = 1..3, ``testlist0k`` == the rows of block k and ``trainlist0k`` == every other row, in file
order; every list label equals the ``classInd.txt`` id of the path's class directory; the 13 320 paths of each
split are the same set.

Each clip becomes one row, in the order of the lists (class id, then group, then clip number, which is also the
archive's order): ``clip_id`` = the file name without ``.avi`` (``v_ApplyEyeMakeup_g01_c01``), ``rel_media`` =
``UCF-101/<list path>``, ``label`` = the ``classInd.txt`` name of the class directory, ``split`` = the group block,
``group`` = the group number (1-25; ``role: extra``), and ``smoke`` = the rows of the smoke run
(``yavih.freeze.smoke_marks`` over the class of each row, at most 16 per block: the first clip of each of the first
16 classes in every block, so the smoke run trains and scores the same classes). ``classes.csv`` is ``index,name``
with ``index`` = the ``classInd.txt`` id - 1.

Curation: none. All 13 320 clips are listed, nothing is excluded, no train split is capped
(``protocol.train_draw: null``).

Outputs, byte-identical on re-run (``yavih.freeze``: gzip ``mtime=0``, no file name, ``\\n`` line ends):
``manifest.csv.gz`` (``clip_id,rel_media,label,split,group,smoke``) and ``classes.csv``; the ``manifest.upstream``
block (``source``, ``sha256``, ``rows``, ``upstream_files``, ``curation``) and the manifest digests are printed as
JSON on stdout for ``benchmark.yaml``.

Usage::

    python "$(yavih bench path ucf101)/make_manifest.py" --media-root "$(yavih config get ucf101.media_root)"
    python "$(yavih bench path ucf101)/make_manifest.py" --check     # re-derive, compare, write nothing
    python "$(yavih bench path ucf101)/make_manifest.py" --no-media --metadata DIR --check

``--media-root`` defaults to the configured ``[data.ucf101] media_root`` (``YAVIH_DATA__UCF101__MEDIA_ROOT``); the
seven list files are read from ``--metadata DIR`` (default: ``<media root>/ucfTrainTestlist``). ``--no-media``
re-freezes from the list files alone (no presence check). ``--check`` exits 1 when the re-derived
``manifest.csv.gz`` or ``classes.csv`` differs from the committed files. Writing rewrites the folder, so run it in a
git checkout of https://github.com/Bizilizi/yavih; ``yavih bench prepare ucf101 03`` runs it with the checks, then
``yavih bench verify``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from yavih import config
from yavih.freeze import csv_bytes, gzip_bytes, smoke_marks, write_if_changed

HERE = Path(__file__).resolve().parent

# The official split archive (https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip) and the
# seven files it holds under ucfTrainTestlist/ (see setup.md "Obtain the data").
SPLITS_ZIP = "UCF101TrainTestSplits-RecognitionTask.zip"
SPLITS_ZIP_SHA256 = "5c0d1a53b8ed364a2ac830a73f405e51bece7d98ce1254fd19ed4a36b224bd27"
LIST_DIR = "ucfTrainTestlist"
UPSTREAM_FILES = {
    "classInd.txt": "d7abbb76074d04e80c62ad8a61529bb8eec32ef978569601b2890edec3af0359",
    "trainlist01.txt": "f7a4d7abc05147b921c17fc227d731197c3583f29945d1f1d46bce830d1b9f12",
    "trainlist02.txt": "3ea7145317098bdb4a999f69fb3b53ca3d3831d692602fc5dc8cd5c5e3eb8ca9",
    "trainlist03.txt": "c75af0148b3b0e70d5d881ad71b0a5fbb685bf2d3278908278658435c3f1bf0f",
    "testlist01.txt": "81be4765084d72739dca4d11658f7ec369c441ad9e227f11d9468fe2a1c14890",
    "testlist02.txt": "c9eec18f3f312153cda441f93e30bc9cffef1941367ebc06996e40c9cd056c91",
    "testlist03.txt": "f9cc029b0598c63f5cc07d070ae1fa4666d1d3901cc79a93490ea0742ca097db",
}
UPSTREAM_SOURCE = (f"official UCF101 action-recognition splits ({SPLITS_ZIP}): "
                   f"{LIST_DIR}/classInd.txt, trainlist0{{1,2,3}}.txt, testlist0{{1,2,3}}.txt")
NUM_CLASSES = 101
TOTAL_UPSTREAM = 13320
MEDIA_DIR = "UCF-101"
# split value -> the groups it holds; the official split k (1..3) tests HELD_OUT[k - 1] and trains on the other three
BLOCKS = {"g01_07": range(1, 8), "g08_14": range(8, 15), "g15_21": range(15, 22), "g22_25": range(22, 26)}
HELD_OUT = ("g01_07", "g08_14", "g15_21")  # official splits 1, 2, 3
ROWS = {"g01_07": 3783, "g08_14": 3734, "g15_21": 3696, "g22_25": 2107}
LIST_ROWS = {"train": (9537, 9586, 9624), "test": (3783, 3734, 3696)}
SMOKE_PER_BLOCK = 16

MANIFEST_COLUMNS = ["clip_id", "rel_media", "label", "split", "group", "smoke"]
CLASSES_COLUMNS = ["index", "name"]
PATH_RE = re.compile(r"(?P<cls>[A-Za-z]+)/(?P<stem>v_(?P<fcls>[A-Za-z]+)_g(?P<g>\d\d)_c(?P<c>\d\d))\.avi")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_inputs(metadata: Path) -> dict[str, bytes]:
    blobs = {}
    for name, want in UPSTREAM_FILES.items():
        p = metadata / name
        if not p.is_file():
            raise SystemExit(f"{p} not found: pass --metadata <dir holding {', '.join(UPSTREAM_FILES)}>")
        blobs[name] = p.read_bytes()
        got = sha256_bytes(blobs[name])
        if got != want:
            raise SystemExit(f"{p} has sha256 {got}, expected {want}; refusing to freeze from a different file")
    return blobs


def _lines(data: bytes, name: str) -> list[str]:
    """The lines of one list file: every line ends with CRLF, none is empty."""
    text = data.decode("ascii")
    if not text.endswith("\r\n") or "\n" in text.replace("\r\n", ""):
        raise SystemExit(f"{name}: expected CRLF line ends throughout")
    lines = text[:-2].split("\r\n")
    if any(not ln or ln != ln.strip() for ln in lines):
        raise SystemExit(f"{name}: an empty line or surrounding whitespace")
    return lines


def block_of(group: int) -> str:
    for split, groups in BLOCKS.items():
        if group in groups:
            return split
    raise SystemExit(f"group {group} outside 1..25")


def derive(blobs: dict[str, bytes]) -> dict:
    """Rows and classes from the parsed upstream files (list order), with the invariants asserted."""
    names: list[str] = []
    for i, ln in enumerate(_lines(blobs["classInd.txt"], "classInd.txt")):
        idx, name = ln.split(" ")
        if int(idx) != i + 1 or not re.fullmatch(r"[A-Za-z]+", name):
            raise SystemExit(f"classInd.txt line {i + 1}: {ln!r}")
        names.append(name)
    if len(names) != NUM_CLASSES or len(set(names)) != NUM_CLASSES:
        raise SystemExit(f"classInd.txt has {len(names)} entries ({len(set(names))} distinct), expected {NUM_CLASSES}")
    index = {n: i for i, n in enumerate(names)}

    def parse(path: str, list_name: str) -> dict:
        m = PATH_RE.fullmatch(path)
        if m is None or m["cls"] not in index or m["fcls"].lower() != m["cls"].lower():
            raise SystemExit(f"{list_name}: unexpected path {path!r}")
        return {"path": path, "stem": m["stem"], "label": m["cls"], "group": int(m["g"])}

    rows: list[dict] | None = None
    for k, held in enumerate(HELD_OUT, start=1):
        train_name, test_name = f"trainlist0{k}.txt", f"testlist0{k}.txt"
        train = []
        for ln in _lines(blobs[train_name], train_name):
            path, lab = ln.split(" ")
            r = parse(path, train_name)
            if int(lab) != index[r["label"]] + 1:
                raise SystemExit(f"{train_name}: {path} labelled {lab}, classInd.txt says {index[r['label']] + 1}")
            train.append(r)
        test = [parse(ln, test_name) for ln in _lines(blobs[test_name], test_name)]
        if (len(train), len(test)) != (LIST_ROWS["train"][k - 1], LIST_ROWS["test"][k - 1]):
            raise SystemExit(f"split {k}: {len(train)} train / {len(test)} test lines, expected "
                             f"{LIST_ROWS['train'][k - 1]} / {LIST_ROWS['test'][k - 1]}")
        if any(block_of(r["group"]) != held for r in test) or any(block_of(r["group"]) == held for r in train):
            raise SystemExit(f"split {k}: the test list is not exactly the groups of {held}")
        order = sorted(train + test, key=lambda r: (index[r["label"]], r["group"], r["stem"]))
        if [r["path"] for r in train] != [r["path"] for r in order if block_of(r["group"]) != held] or \
                [r["path"] for r in test] != [r["path"] for r in order if block_of(r["group"]) == held]:
            raise SystemExit(f"split {k}: a list is not in class, group, clip order")
        if rows is None:
            rows = order
        elif [r["path"] for r in order] != [r["path"] for r in rows]:
            raise SystemExit(f"split {k} lists another set of clips than split 1")
    assert rows is not None
    if len(rows) != TOTAL_UPSTREAM or len({r["stem"] for r in rows}) != TOTAL_UPSTREAM:
        raise SystemExit(f"{len(rows)} clips ({len({r['stem'] for r in rows})} distinct names), expected {TOTAL_UPSTREAM}")
    splits = [block_of(r["group"]) for r in rows]
    per_block = Counter(splits)
    if dict(per_block) != ROWS:
        raise SystemExit(f"rows per group block {dict(per_block)}, expected {ROWS}")
    for b in BLOCKS:
        present = {r["label"] for r, s in zip(rows, splits, strict=True) if s == b}
        if len(present) != NUM_CLASSES:
            raise SystemExit(f"block {b} holds {len(present)} classes, expected all {NUM_CLASSES}")
    smoke = smoke_marks(splits, [[r["label"]] for r in rows], at_most=SMOKE_PER_BLOCK)
    out = [[r["stem"], f"{MEDIA_DIR}/{r['path']}", r["label"], s, str(r["group"]), m]
           for r, s, m in zip(rows, splits, smoke, strict=True)]
    return {"rows": out, "names": names, "per_block": per_block}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--media-root", type=Path, default=None, help="the staged UCF101 root (UCF-101/, ucfTrainTestlist/); default the configured [data.ucf101] media_root")
    p.add_argument("--metadata", type=Path, default=None, help="directory holding the seven list files (default: <media root>/ucfTrainTestlist)")
    p.add_argument("--no-media", action="store_true", help="skip the presence check (re-freeze from --metadata alone)")
    p.add_argument("--out", type=Path, default=HERE, help="benchmark folder to write (default: this folder)")
    p.add_argument("--check", action="store_true", help="re-derive and compare with the committed manifest.csv.gz and classes.csv; write nothing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.no_media and args.metadata is None:
        raise SystemExit("--no-media needs --metadata (a directory holding the seven list files)")
    media_root = None
    if not args.no_media:
        try:
            media_root = config.folder_root(HERE, "media_root", args.media_root)
        except config.ConfigError as e:
            raise SystemExit(f"pass --media-root or configure the UCF101 root ([data.ucf101] media_root): {e}") from None
    metadata: Path = args.metadata or (media_root / LIST_DIR)
    log = lambda m: print(f"[make_manifest ucf101] {m}", file=sys.stderr)  # noqa: E731

    d = derive(read_inputs(metadata))
    rows, names = d["rows"], d["names"]
    log(f"three official splits: {len(rows)} clips, {NUM_CLASSES} classes, rows per group block {dict(d['per_block'])}")

    missing: Counter = Counter()
    if args.no_media:
        log("--no-media: presence assumed (staged == listed)")
    else:
        media_dir = media_root / MEDIA_DIR
        present: set[str] = set()
        if media_dir.is_dir():
            for e in os.scandir(media_dir):
                if e.is_dir():
                    present.update(f"{MEDIA_DIR}/{e.name}/{f.name}" for f in os.scandir(e.path))
        for r in rows:
            if r[1] not in present:
                missing[r[3]] += 1
        log(f"presence: {len(present)} files under {media_dir}; missing per block {dict(missing) or 0}")

    manifest_data = csv_bytes(MANIFEST_COLUMNS, rows)
    classes_data = csv_bytes(CLASSES_COLUMNS, [[str(i), n] for i, n in enumerate(names)])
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

    n = dict(d["per_block"])
    train_counts = {held: Counter(r[2] for r in rows if r[3] != held) for held in HELD_OUT}
    test_counts = {held: Counter(r[2] for r in rows if r[3] == held) for held in HELD_OUT}
    report = {
        "manifest": {"sha256": manifest_sha, "classes_sha256": classes_sha, "rows": len(rows)},
        "upstream": {
            "source": UPSTREAM_SOURCE,
            "sha256": SPLITS_ZIP_SHA256,
            "rows": TOTAL_UPSTREAM,
            "upstream_files": dict(UPSTREAM_FILES),
            "curation": {
                "total_upstream": TOTAL_UPSTREAM,
                "per_split": {s: {"listed": n[s], "staged": n[s] - missing[s], "missing": missing[s]} for s in BLOCKS},
                "excluded": {},
                "short_clips": 0,
                "leakage_audit": None,
            },
        },
        "derived": {
            "smoke_rows": {s: sum(1 for r in rows if r[3] == s and r[5]) for s in BLOCKS},
            "train_per_class": {h: {"min": min(c.values()), "max": max(c.values())} for h, c in train_counts.items()},
            "test_majority_class_share": {h: round(max(c.values()) / sum(c.values()), 6) for h, c in test_counts.items()},
            "chance_acc": round(1.0 / NUM_CLASSES, 6),
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
