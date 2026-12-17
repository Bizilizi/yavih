#!/usr/bin/env python
"""dcase2016_sed step 2/3: extract the 72 mixtures (18 development + 54 public-test scenes) and their annotations.

    yavih bench prepare dcase2016_sed 02                 # root = $(yavih config get dcase2016_sed.media_root)
    ROOT=/path/to/datasets/dcase2016_sed yavih bench prepare dcase2016_sed 02
    KEEP_ZIPS=0 yavih bench prepare dcase2016_sed 02     # delete the two archives after a complete extraction

Reads ``$ROOT/downloads/dcase2016_task2_{train_dev,test_public}.zip`` (step 01) with Python's ``zipfile`` (each
member is checked against its CRC-32 while it is read) and writes, unchanged:

* ``$ROOT/sound/<stem>.wav``: the 72 mixtures (44.1 kHz mono 16-bit PCM, 120 s each, 0.76 GB);
* ``$ROOT/annotation/<stem>.txt``: their annotation files (``onset<TAB>offset<TAB>label`` per line, seconds).

The 220 isolated training samples of the development archive (``dcase2016_task2_train/``) are not extracted: the
HEAR protocol does not read them. A file already present with the member's size and CRC-32 is skipped.
"""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

ARCHIVES = {
    "dcase2016_task2_train_dev.zip": "dcase2016_task2_train_dev/dcase2016_task2_dev/",
    "dcase2016_task2_test_public.zip": "dcase2016_task2_test_public/",
}
EXPECTED = {"dcase2016_task2_train_dev.zip": 18, "dcase2016_task2_test_public.zip": 54}


def _root() -> Path:
    root = os.environ.get("ROOT")
    if not root:
        root = subprocess.run(["yavih", "config", "get", "dcase2016_sed.media_root"], check=True, capture_output=True,
                              text=True).stdout.strip()
    return Path(root)


def _crc(path: Path) -> int:
    crc = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            crc = zlib.crc32(chunk, crc)
    return crc


def main() -> int:
    root = _root()
    written = skipped = 0
    for archive, prefix in ARCHIVES.items():
        zpath = root / "downloads" / archive
        if not zpath.is_file():
            print(f"FAIL: {zpath} is missing: run step 01 first", file=sys.stderr)
            return 1
        n_mix = 0
        with zipfile.ZipFile(zpath) as zf:
            for info in zf.infolist():
                name = info.filename
                if not name.startswith(prefix) or info.is_dir():
                    continue
                sub, _, base = name[len(prefix):].partition("/")
                if sub not in ("sound", "annotation") or "/" in base or not base.endswith((".wav", ".txt")):
                    continue
                n_mix += sub == "sound"
                dst = root / sub / base
                if dst.is_file() and dst.stat().st_size == info.file_size and _crc(dst) == info.CRC:
                    skipped += 1
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".part")
                with zf.open(info) as src, tmp.open("wb") as out:
                    for chunk in iter(lambda: src.read(1 << 20), b""):
                        out.write(chunk)
                tmp.replace(dst)
                written += 1
        if n_mix != EXPECTED[archive]:
            print(f"FAIL: {archive} holds {n_mix} mixtures, expected {EXPECTED[archive]}", file=sys.stderr)
            return 1
    n_wav = len(list((root / "sound").glob("*.wav")))
    n_txt = len(list((root / "annotation").glob("*.txt")))
    if n_wav != 72 or n_txt != 72:
        print(f"FAIL: {n_wav} wavs and {n_txt} annotations under {root}, expected 72 of each", file=sys.stderr)
        return 1
    if os.environ.get("KEEP_ZIPS", "1") == "0":
        for archive in ARCHIVES:
            (root / "downloads" / archive).unlink(missing_ok=True)
    print(f"=== DONE: 72 mixtures and 72 annotations under {root} ({written} written, {skipped} already present)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
