"""ravdess_emotion step 2/3 — extract the 1 440 audio-video mp4s from the zips of step 01.

    yavih bench prepare ravdess_emotion 02                      # media root = $(yavih config get ravdess_emotion.media_root)
    yavih bench prepare ravdess_emotion 02 -- --remove-zips     # then delete <root>/zips/ (13.4 GB)

Writes, under the media root:

* ``video/Actor_<AA>/01-01-EE-II-SS-RR-AA.mp4`` (the full audio-video speech files of ``Video_Speech_Actor_<AA>.zip``,
  the one stored file of both streams; its 60 video-only ``02-01-*`` members are not extracted);
* ``members.txt``: the 1 440 member names ``Actor_<AA>/<file>``, sorted, one per line (``make_manifest.py --no-media
  --metadata``).

A file already present with its zip member's size is kept. Then it checks the staged tree: the sha256 of
``members.txt`` (``make_manifest.py`` ``NAMES_SHA256``) and the sha256 of the ``sha256sum`` listing of the 1 440 files
(``<sha256>  video/Actor_<AA>/<file>``, sorted by path, C locale; ``benchmark.yaml``
``source.sha256["media.sha256sum"]``). Success ends with ``=== OK: 1440 mp4 ... ===``.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FOLDER = Path(os.environ.get("FOLDER") or Path(__file__).resolve().parents[1])
N_ACTORS = 24
VIDEO_ZIPS = [f"Video_Speech_Actor_{a:02d}.zip" for a in range(1, N_ACTORS + 1)]
NAMES_SHA256 = "3fcd728f3e56e62a9c94aac53cdea9c1fb78261c6f1668679fae1d844d08fcd4"
MEDIA_SHA256SUM = "b0c26dd891aa0b972eb2eb6a182b71b74d571384dc57dbe072a73705158cd9cc"


def media_root(arg: Path | None) -> Path:
    if arg is not None:
        return arg
    if os.environ.get("ROOT"):
        return Path(os.environ["ROOT"])
    from yavih import config

    try:
        return config.folder_root(FOLDER, "media_root", None)
    except config.ConfigError as e:
        raise SystemExit(f"pass --root or configure ravdess_emotion.media_root: {e}") from None


def extract(zpath: Path, prefix: str, ext: str, dest: Path) -> list[str]:
    """Extract the members ``Actor_<AA>/<prefix>*<ext>`` of one zip into ``dest/Actor_<AA>/``; their names."""
    names = []
    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            parts = info.filename.split("/")
            if info.is_dir() or len(parts) != 2 or not parts[1].startswith(prefix) or not parts[1].endswith(ext):
                continue
            out = dest / parts[0] / parts[1]
            names.append(info.filename)
            if out.is_file() and out.stat().st_size == info.file_size:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".part")
            with zf.open(info) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 22)
            os.replace(tmp, out)
    return names


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=None, help="the media root (default $ROOT, else the configured ravdess_emotion.media_root)")
    p.add_argument("--remove-zips", action="store_true", help="delete <root>/zips/ once the staged tree checks out")
    p.add_argument("--workers", type=int, default=4, help="threads (zips extracted and files hashed in parallel)")
    args = p.parse_args(argv)
    root = media_root(args.root)
    zips = root / "zips"
    missing = [z for z in VIDEO_ZIPS if not (zips / z).is_file()]
    have_tree = (root / "members.txt").is_file()
    if missing and not have_tree:
        raise SystemExit(f"{len(missing)} zips missing under {zips} (e.g. {missing[:2]}): run `yavih bench prepare ravdess_emotion 01`")

    if not missing:
        jobs = [(zips / z, "01-01-", ".mp4", root / "video") for z in VIDEO_ZIPS]
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            names = sorted(n for got in pool.map(lambda j: extract(*j), jobs) for n in got)
        (root / "members.txt").write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
        print(f"extracted: {sum(n.endswith('.mp4') for n in names)} mp4")
    names = [n for n in (root / "members.txt").read_text(encoding="utf-8").splitlines() if n]

    digest = hashlib.sha256((root / "members.txt").read_bytes()).hexdigest()
    if digest != NAMES_SHA256:
        raise SystemExit(f"FAIL: members.txt has sha256 {digest}, expected {NAMES_SHA256}")
    rels = sorted(f"video/{n}" for n in names)
    absent = [r for r in rels if not (root / r).is_file()]
    if absent:
        raise SystemExit(f"FAIL: {len(absent)} files missing (e.g. {absent[:3]}): rerun with the zips staged")
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        sums = list(pool.map(lambda r: sha256_file(root / r), rels))
    listing = "".join(f"{s}  {r}\n" for s, r in zip(sums, rels, strict=True))
    tree = hashlib.sha256(listing.encode("utf-8")).hexdigest()
    if tree != MEDIA_SHA256SUM:
        print(listing[:400], file=sys.stderr)
        raise SystemExit(f"FAIL: the media tree digest is {tree}, expected {MEDIA_SHA256SUM}")
    size = sum((root / r).stat().st_size for r in rels)
    print(f"=== OK: {sum(r.endswith('.mp4') for r in rels)} mp4, {size / 1e9:.3f} GB, member list and media digest match ===")
    if args.remove_zips and zips.is_dir():
        shutil.rmtree(zips)
        print(f"removed {zips}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
