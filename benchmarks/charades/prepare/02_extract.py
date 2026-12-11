#!/usr/bin/env python
"""charades step 2/3 — extract the two official zips (step 01) into the media root and check what was extracted.

    yavih bench prepare charades 02                                  # in $(yavih config get charades.media_root)
    yavih bench prepare charades 02 -- --root /path/to/datasets/charades
    yavih bench prepare charades 02 -- --delete-archive              # remove Charades_v1_480.zip once all checks out

Layout after this step (what benchmark.yaml ``data.roots.media_root`` describes)::

    <root>/Charades/Charades_v1_{train,test}.csv, Charades_v1_classes.txt, Charades_v1_classify.m, license.txt, ...
                                                       the 13 files of Charades.zip
    <root>/Charades_v1_480/<id>.mp4                    9 848 files (16 588 858 990 B), one flat directory
    <root>/Charades.zip, <root>/Charades_v1_480.zip    (step 01; the video archive is kept unless --delete-archive)

Every member is written to a temporary name and renamed into place; Python's ``zipfile`` checks each member's CRC-32
while it extracts. A file already present with the member's size is kept (the step resumes after an interruption);
``--recheck`` reads those again and compares their CRC-32 with the archive's. Afterwards the three annotation
files ``make_manifest.py`` reads are checked against its pinned sha256s, and the number and total size of the
extracted mp4 files against the archive's central directory. Exit 1 on any mismatch. Only the standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import zipfile
import zlib
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1]
ANNOTATIONS = "Charades.zip"
VIDEOS = "Charades_v1_480.zip"
VIDEO_DIR = "Charades_v1_480"
WANT_VIDEOS = 9848
WANT_VIDEO_BYTES = 16588858990
PINNED = {  # make_manifest.py UPSTREAM_FILES (the folder test checks the two agree)
    "Charades/Charades_v1_train.csv": "59273c6dc2139ec7eb95b980fd26bc8529774b1ede0602f6ca90b546ed12f0fc",
    "Charades/Charades_v1_test.csv": "8b8b207b55fb95b949018027f69d83bd46cd844d15834f8f592ee8e7446173eb",
    "Charades/Charades_v1_classes.txt": "7b95127e60300d6a69849d161869eb3e9657fa320fc9e92b6f2c9403b49c1887",
}


def _crc(path: Path) -> int:
    c = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            c = zlib.crc32(chunk, c)
    return c


def extract(archive: Path, root: Path, *, recheck: bool) -> tuple[int, int, int]:
    """Extract every file member of ``archive`` under ``root``; returns (written, kept, members)."""
    written = kept = 0
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.infolist() if not m.is_dir()]
        for i, m in enumerate(members):
            if m.filename.startswith("/") or ".." in Path(m.filename).parts:
                raise SystemExit(f"{archive.name}: unsafe member name {m.filename!r}")
            dst = root / m.filename
            if dst.is_file() and dst.stat().st_size == m.file_size and (not recheck or _crc(dst) == m.CRC):
                kept += 1
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".part")
            with z.open(m) as src, open(tmp, "wb") as out:  # zipfile raises BadZipFile on a CRC mismatch
                while chunk := src.read(1 << 22):
                    out.write(chunk)
            os.replace(tmp, dst)
            written += 1
            if (i + 1) % 1000 == 0:
                print(f"  {archive.name}: {i + 1}/{len(members)} members", flush=True)
    return written, kept, len(members)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=None, help="the media root (default: the configured charades.media_root)")
    ap.add_argument("--recheck", action="store_true", help="re-read files already extracted and compare their CRC-32")
    ap.add_argument("--delete-archive", action="store_true", help=f"delete {VIDEOS} once every check passes")
    a = ap.parse_args(argv)
    if a.root is None:
        from yavih.config import folder_root

        a.root = folder_root(FOLDER, "media_root")
    root: Path = a.root
    for name in (ANNOTATIONS, VIDEOS):
        if not (root / name).is_file():
            print(f"FAIL: {root / name} missing: run yavih bench prepare charades 01 first", file=sys.stderr)
            return 1
    for name in (ANNOTATIONS, VIDEOS):
        w, k, n = extract(root / name, root, recheck=a.recheck)
        print(f"=== {name}: {n} files, {w} extracted, {k} already present")
    bad = 0
    for rel, want in PINNED.items():
        got = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        if got != want:
            print(f"FAIL: {rel} sha256 {got} != pinned {want}", file=sys.stderr)
            bad += 1
    vids = [e for e in os.scandir(root / VIDEO_DIR) if e.name.endswith(".mp4")]
    total = sum(e.stat().st_size for e in vids)
    if (len(vids), total) != (WANT_VIDEOS, WANT_VIDEO_BYTES):
        print(f"FAIL: {root / VIDEO_DIR} holds {len(vids)} mp4 files, {total} B; expected {WANT_VIDEOS}, {WANT_VIDEO_BYTES} B",
              file=sys.stderr)
        bad += 1
    if bad:
        return 1
    print(f"=== {len(vids)} mp4 files ({total} B) in {VIDEO_DIR}/; annotation files match their pinned sha256")
    if a.delete_archive:
        (root / VIDEOS).unlink()
        print(f"=== {VIDEOS} deleted (--delete-archive)")
    print("=== OK; next: yavih bench prepare charades 03")
    return 0


if __name__ == "__main__":
    sys.exit(main())
