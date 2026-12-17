#!/usr/bin/env python
"""intphys2019, step 3: encode every movie's PNG frames into one lossless video (``input_contract.materialize``).

The dev archive stores a movie as 100 PNG frames (``dev/<block>/<scene>/<movie>/scene/scene_001.png`` ..
``scene_100.png``, 288 x 288 RGB); a bridge is handed one video file per movie. For every manifest row this script
runs the pinned ffmpeg recipe of ``benchmark.yaml`` ``input_contract.materialize`` (kind ``png_frames_to_ffv1``): the
frames of ``rel_frames`` in file order at 15 fps (the paper's frame rate) into ``<media_root>/<rel_video>``, FFV1
(lossless) in Matroska, pixel format ``bgr0``. Every output is VERIFIED by decoding it (PyAV): exactly 100 frames,
each equal pixel for pixel to its PNG, at 15 fps; only a verified output is renamed into place. The depth maps, the
masks and ``status.json`` are not encoded: they are never handed over.

Because the encoding is lossless and checked, the decoded frames are the archive's whatever the ffmpeg build; the
bytes of the file may differ between builds, so no output sha256 ships. A build other than ``tool.version_pin`` is
reported and accepted. An existing output is kept (``--force`` re-encodes; ``--verify`` re-checks every existing
file against its PNGs).

Usage::

    yavih bench prepare intphys2019 03                       # every row; workers: YAVIH_CPUS, else 4
    yavih bench prepare intphys2019 03 -- --verify           # also re-check the files already there
    yavih bench prepare intphys2019 03 -- --rows 12          # the first 12 rows only

Root: ``--root`` (default: the folder's ``media_root``, ``yavih config get intphys2019.media_root``). Needs ffmpeg on
PATH and PyAV, Pillow and numpy (``yavih[media]``).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1]
NAME = "intphys2019"
N_FRAMES = 100


def _recipe() -> dict:
    import yaml

    y = yaml.safe_load((FOLDER / "benchmark.yaml").read_text(encoding="utf-8"))
    mat = y["input_contract"]["materialize"]
    if mat["kind"] != "png_frames_to_ffv1":
        raise SystemExit(f"benchmark.yaml input_contract.materialize.kind is {mat['kind']!r}, this script runs png_frames_to_ffv1")
    return mat


def _rows(mat: dict) -> list[tuple[str, str, str]]:
    with gzip.open(FOLDER / "manifest.csv.gz", "rt", encoding="utf-8", newline="") as f:
        return [(r["clip_id"], r[mat["source_column"]], r[mat["output_column"]]) for r in csv.DictReader(f)]


def _ffmpeg_version() -> str | None:
    try:
        out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    first = out.splitlines()[0] if out else ""
    return first.split()[2] if first.startswith("ffmpeg version ") else None


def verify(video: Path, frames_dir: Path, *, fps: float) -> str | None:
    """``None`` when ``video`` decodes to exactly the PNGs of ``frames_dir`` at ``fps``, else what differs."""
    import av
    import numpy as np
    from PIL import Image

    pngs = sorted(frames_dir.glob("*.png"))
    if len(pngs) != N_FRAMES:
        return f"{frames_dir}: {len(pngs)} PNG frames, expected {N_FRAMES}"
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        rate = float(s.average_rate) if s.average_rate else None
        decoded = [f.to_ndarray(format="rgb24") for f in c.decode(s)]
    if rate is None or abs(rate - fps) > 1e-6:
        return f"{video}: {rate} fps, expected {fps}"
    if len(decoded) != len(pngs):
        return f"{video}: {len(decoded)} frames, expected {len(pngs)}"
    for i, (frame, png) in enumerate(zip(decoded, pngs, strict=True)):
        with Image.open(png) as im:
            ref = np.asarray(im.convert("RGB"))
        if frame.shape != ref.shape or not np.array_equal(frame, ref):
            return f"{video}: frame {i + 1} differs from {png.name}"
    return None


def encode_one(root: str, clip_id: str, rel_frames: str, rel_video: str, args: list[str], fps: float, force: bool, check_existing: bool) -> tuple[str, str]:
    """``(clip_id, status)``: ``kept`` / ``verified`` / ``encoded``, or ``ERROR: ...``."""
    src, out = Path(root) / rel_frames, Path(root) / rel_video
    if out.is_file() and not force:
        if not check_existing:
            return clip_id, "kept"
        problem = verify(out, src, fps=fps)
        return clip_id, "verified" if problem is None else f"ERROR: {problem}"
    if not src.is_dir():
        return clip_id, f"ERROR: {src} is missing (run yavih bench prepare {NAME} 02)"
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.stem + ".part.mkv")
    cmd = ["ffmpeg", *[a.replace("{frames}", str(src)).replace("{out}", str(part)) for a in args]]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        part.unlink(missing_ok=True)
        return clip_id, f"ERROR: ffmpeg exited {proc.returncode}: {proc.stderr.strip()[-400:]}"
    problem = verify(part, src, fps=fps)
    if problem is not None:
        part.unlink(missing_ok=True)
        return clip_id, f"ERROR: {problem}"
    os.replace(part, out)
    return clip_id, "encoded"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=None, help="the media_root holding dev/ (default: the folder's configured media_root)")
    ap.add_argument("--rows", type=int, default=None, help="only the first N manifest rows")
    ap.add_argument("--workers", type=int, default=None, help="parallel encodes (default: YAVIH_CPUS, else 4)")
    ap.add_argument("--force", action="store_true", help="re-encode outputs that already exist")
    ap.add_argument("--verify", action="store_true", help="re-check every existing output against its PNG frames")
    ns = ap.parse_args(argv)
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is not on PATH")
    root = ns.root
    if root is None:
        from yavih import config

        try:
            root = config.folder_root(FOLDER, "media_root", None)
        except config.ConfigError as e:
            raise SystemExit(f"pass --root or configure [data.{NAME}] media_root: {e}") from None
    mat = _recipe()
    tool = mat["tool"]
    found = _ffmpeg_version()
    if found != tool["version_pin"]:
        print(f"note: ffmpeg {found} here, the recipe pins {tool['version_pin']}; every output is verified frame by frame, so another build "
              "gives the same decoded frames", file=sys.stderr)
    rows = _rows(mat)[: ns.rows] if ns.rows else _rows(mat)
    workers = ns.workers or int(os.environ.get("YAVIH_CPUS") or 4)
    counts: dict[str, int] = {}
    errors = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(encode_one, str(root), cid, rf, rv, list(tool["args"]), float(mat["fps"]), ns.force, ns.verify) for cid, rf, rv in rows]
        for i, fut in enumerate(as_completed(futs), 1):
            cid, status = fut.result()
            key = "error" if status.startswith("ERROR") else status
            counts[key] = counts.get(key, 0) + 1
            if key == "error":
                errors.append(f"{cid}: {status}")
            if i % 60 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} {counts}", file=sys.stderr)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"video/: {len(rows)} movies ok {counts}; next: yavih bench prepare {NAME} 04")
    return 0


if __name__ == "__main__":
    sys.exit(main())
