#!/usr/bin/env python
"""Freeze the ``intphys2019`` manifest from the public IntPhys 2019 dev archive.

Inputs (read only, nothing is downloaded; pinned, a different input is refused):

- ``dev.tar.gz`` of the IntPhys download page (https://intphys.cognitive-ml.fr/download.html, served at
  https://download-intphys.cognitive-ml.fr/dev.tar.gz; 3 203 229 667 bytes, md5 ``6a72715007f2f3b0e9546bfa8d8fc39b``
  as the page lists, sha256 ``441eebe09f6583a18dbcd9d2b6c6b5667c66bac99e3875622e0768dc22e16a0a``), extracted under
  ``<media_root>/dev/`` by ``prepare/02_extract.sh``: ``dev/<block>/<scene>/<movie>/`` for blocks ``O1``, ``O2``,
  ``O3``, scenes ``01`` .. ``30`` and movies ``1`` .. ``4``, each with ``scene/scene_001.png`` ..
  ``scene_100.png`` (288 x 288 RGB), ``depth/``, ``masks/`` and ``status.json`` (``{"header": {"is_possible": ...}}``).
  When ``<media_root>/raw/dev.tar.gz`` is present its sha256 is checked too.
- From the extracted tree the script derives the METADATA, one line per movie: ``movie`` (``O1/01/1``),
  ``is_possible`` (``true`` / ``false``, from its ``status.json``) and ``breaking_point`` (the first frame of the
  sampled sequence, frames 0, 2, .., 96, where the movie differs from movie 1 of its quadruplet; 49 for movie 1
  itself: V-JEPA's ``get_breaking_points``, ``vjepa_metrics.py``). Its sha256 is pinned (``METADATA_SHA256``);
  ``--write-metadata FILE`` writes it, and ``--no-media --metadata FILE`` freezes from it alone.

The rules (every row is one movie; the order is the archive's, block, scene, movie):

1. **Labels** from the archive's own ``status.json`` (the V-JEPA evaluation reads the same field). The dev archive
   is shuffled within each quadruplet (two possible and two impossible movies in any of the six orders), unlike the
   starting kit's ``dev/reference.txt``, which names scenes ``O1/01_test_visible_static_nobj1`` and orders every
   quadruplet possible, possible, impossible, impossible: those scene names and labels do not describe this archive
   (its directories are ``O1/01`` .. ``O3/30``; 188 of its 360 ``status.json`` labels disagree with the file), so the
   kit's per-visibility split (``visible`` / ``occluded``) has no source here and is not frozen.
2. **Pairs** (``pair``: ``<quadruplet>_a`` holds movie 1 and its match, ``<quadruplet>_b`` the other two): V-JEPA's
   ``get_matches`` on the breaking points (movie 1 is matched with the movie that differs from it latest). Asserted:
   every pair holds one possible and one impossible movie.
3. **Columns** ``clip_id,split,block,quadruplet,movie,possible,pair,breaking_point,rel_frames,rel_video,smoke``:
   ``clip_id`` ``O1_01_1``, split ``dev``, ``quadruplet`` ``O1_01``, ``possible`` 1 / 0, ``rel_frames`` the PNG
   directory (``dev/O1/01/1/scene``, read by ``prepare/03_materialize.py`` only), ``rel_video`` the lossless video
   ``prepare/03_materialize.py`` writes from it (``video/O1/01/1.mkv``, the handed-over file). ``smoke`` marks the
   first quadruplet of each block (``yavih.freeze.smoke_marks`` over the groups ``<block>:<movie>``): 12 movies, two
   complete pairs and one quadruplet per block, which every metric needs.
4. Asserted: 90 quadruplets, 30 per block, two possible and two impossible movies each, 100 frames per movie.
5. Writes ``manifest.csv.gz`` (byte-identical re-runs, ``yavih.freeze``) and prints the ``manifest.upstream`` block and
   the digests ``benchmark.yaml`` carries. ``--check`` re-derives, compares with the committed manifest and the yaml
   facts, writes nothing and exits 1 on drift.

Usage::

    python "$(yavih bench path intphys2019)/make_manifest.py"                  # re-freeze from the configured media_root
    python "$(yavih bench path intphys2019)/make_manifest.py" --check          # re-derive and compare, write nothing
    python "$(yavih bench path intphys2019)/make_manifest.py" --write-metadata dev_metadata.csv   # export the metadata
    python "$(yavih bench path intphys2019)/make_manifest.py" --no-media --metadata dev_metadata.csv --check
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
from pathlib import Path
from typing import Any

from yavih import config
from yavih.freeze import csv_bytes, gzip_bytes, smoke_marks, write_if_changed

HERE = Path(__file__).resolve().parent
NAME = "intphys2019"
SPLIT = "dev"
BLOCKS = ("O1", "O2", "O3")
SCENES = 30
MOVIES = ("1", "2", "3", "4")
N_FRAMES = 100
FRAME_SIZE = (288, 288)
#: V-JEPA's frame sampling for the breaking points: frames 0, 2, .., 96 (``frame_step`` 2, ``99 // 2`` frames)
SAMPLED = tuple(range(0, 98, 2))
ARCHIVE = "dev.tar.gz"
ARCHIVE_URL = "https://download-intphys.cognitive-ml.fr/dev.tar.gz"
ARCHIVE_SHA256 = "441eebe09f6583a18dbcd9d2b6c6b5667c66bac99e3875622e0768dc22e16a0a"
ARCHIVE_MD5 = "6a72715007f2f3b0e9546bfa8d8fc39b"
ARCHIVE_BYTES = 3203229667
METADATA_HEADER = ("movie", "is_possible", "breaking_point")
METADATA_SHA256 = "2c5ab6ef46cde6f63c4b1ca8d36f2f8898cdd1dc2588c99f98ef6f0cfdc1f637"
HEADER = ("clip_id", "split", "block", "quadruplet", "movie", "possible", "pair", "breaking_point", "rel_frames", "rel_video", "smoke")


def _vjepa():
    path = HERE / "vjepa_metrics.py"
    spec = importlib.util.spec_from_file_location(f"yavih_folder_{NAME}_vjepa_metrics_mm", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def movies() -> list[tuple[str, str, str]]:
    """``(block, scene, movie)`` of every movie, in the archive's order."""
    return [(b, f"{s:02d}", m) for b in BLOCKS for s in range(1, SCENES + 1) for m in MOVIES]


def metadata_from_media(media_root: Path) -> bytes:
    """The metadata CSV derived from the extracted archive (labels from ``status.json``, breaking points from the
    sampled frames)."""
    import numpy as np
    from PIL import Image

    vj = _vjepa()
    lines = []
    for b in BLOCKS:
        for s in range(1, SCENES + 1):
            scene = f"{s:02d}"
            clip, labels = [], []
            for m in MOVIES:
                d = media_root / "dev" / b / scene / m
                frames = sorted(p.name for p in (d / "scene").iterdir())
                if frames != [f"scene_{i:03d}.png" for i in range(1, N_FRAMES + 1)]:
                    raise SystemExit(f"{d}/scene: expected scene_001.png .. scene_{N_FRAMES:03d}.png, found {len(frames)} files")
                seq = []
                for i in SAMPLED:
                    with Image.open(d / "scene" / frames[i]) as im:
                        if im.size != FRAME_SIZE or im.mode != "RGB":
                            raise SystemExit(f"{d}/scene/{frames[i]}: {im.mode} {im.size}, expected RGB {FRAME_SIZE}")
                        seq.append(np.asarray(im))
                clip.append(np.stack(seq))
                header = json.loads((d / "status.json").read_text(encoding="utf-8"))["header"]
                labels.append(bool(header["is_possible"]))
            bps = vj.get_breaking_points(np.stack(clip))
            for j, m in enumerate(MOVIES):
                bp = len(SAMPLED) if j == 0 else bps[j - 1]
                lines.append((f"{b}/{scene}/{m}", "true" if labels[j] else "false", bp))
    return csv_bytes(METADATA_HEADER, lines)


def read_metadata(data: bytes) -> dict[str, tuple[bool, int]]:
    rd = csv.reader(io.StringIO(data.decode("utf-8")))
    if tuple(next(rd)) != METADATA_HEADER:
        raise SystemExit(f"metadata: the header must be {','.join(METADATA_HEADER)}")
    out = {}
    for movie, possible, bp in rd:
        if possible not in ("true", "false"):
            raise SystemExit(f"metadata: {movie}: is_possible must be true or false, got {possible!r}")
        out[movie] = (possible == "true", int(bp))
    want = [f"{b}/{s}/{m}" for b, s, m in movies()]
    if list(out) != want:
        raise SystemExit(f"metadata: expected the {len(want)} movies O1/01/1 .. O3/30/4 in order")
    return out


def freeze(meta: dict[str, tuple[bool, int]], *, staged: int) -> dict[str, Any]:
    vj = _vjepa()
    rows, groups = [], []
    for b in BLOCKS:
        for s in range(1, SCENES + 1):
            scene = f"{s:02d}"
            q = f"{b}_{scene}"
            ms = [meta[f"{b}/{scene}/{m}"] for m in MOVIES]
            labels = [p for p, _ in ms]
            if sorted(labels) != [False, False, True, True]:
                raise SystemExit(f"{b}/{scene}: expected two possible and two impossible movies, got {labels}")
            matches = vj.get_matches([bp for _, bp in ms[1:]])
            pair_of = {}
            for name, (i, j) in zip(("a", "b"), matches, strict=True):
                if labels[i] == labels[j]:
                    raise SystemExit(f"{b}/{scene}: pair {name} = movies {i + 1}, {j + 1} has two {'possible' if labels[i] else 'impossible'} movies")
                pair_of[i] = pair_of[j] = f"{q}_{name}"
            for j, m in enumerate(MOVIES):
                rows.append([f"{q}_{m}", SPLIT, b, q, int(m), int(labels[j]), pair_of[j], ms[j][1], f"dev/{b}/{scene}/{m}/scene", f"video/{b}/{scene}/{m}.mkv"])
                groups.append([f"{b}:{m}"])
    marks = smoke_marks([SPLIT] * len(rows), groups)
    data = csv_bytes(HEADER, [r + [mk] for r, mk in zip(rows, marks, strict=True)])
    n = len(rows)
    upstream = {
        "source": f"{ARCHIVE} of the IntPhys 2019 download page ({ARCHIVE_URL}): the status.json labels and the scene frames of its 360 movies",
        "sha256": ARCHIVE_SHA256,
        "rows": n,
        "note": ("One row per movie, 90 quadruplets (30 per block O1, O2, O3) of two possible and two impossible movies. Labels from each "
                 "movie's status.json (the archive is shuffled within each quadruplet); pairs from V-JEPA's get_matches on the breaking "
                 f"points (metadata sha256 {METADATA_SHA256}). The starting kit's dev/reference.txt names other scenes and is not used."),
        "upstream_files": {ARCHIVE: ARCHIVE_SHA256},
        "curation": {"total_upstream": n, "per_split": {SPLIT: {"listed": n, "staged": staged, "missing": n - staged}}, "excluded": {}},
    }
    return {"manifest_bytes": data, "manifest": {"sha256": hashlib.sha256(data).hexdigest(), "rows": n},
            "budget_clips": {SPLIT: n}, "upstream": upstream, "smoke_rows": int(sum(1 for mk in marks if mk))}


def _yaml_facts() -> dict[str, Any]:
    import yaml

    y = yaml.safe_load((HERE / "benchmark.yaml").read_text(encoding="utf-8"))
    return {"sha256": y["manifest"]["sha256"], "budget_clips": y["budget"]["clips"], "upstream": y["manifest"]["upstream"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--media-root", type=Path, default=None, help="the directory holding dev/ (default: the folder's configured media_root)")
    ap.add_argument("--metadata", type=Path, default=None, help="freeze from this metadata CSV (movie,is_possible,breaking_point)")
    ap.add_argument("--no-media", action="store_true", help="freeze from --metadata alone: no media read (staged = listed)")
    ap.add_argument("--write-metadata", type=Path, default=None, help="write the metadata derived from the media to this file and exit")
    ap.add_argument("--check", action="store_true", help="re-derive and compare with the committed manifest and yaml facts; write nothing")
    ap.add_argument("--out", type=Path, default=HERE, help="where to write manifest.csv.gz (default: this folder)")
    ns = ap.parse_args(argv)
    if ns.no_media and ns.metadata is None:
        raise SystemExit("--no-media needs --metadata (the CSV --write-metadata writes)")
    media_root = None
    if not ns.no_media:
        try:
            media_root = config.folder_root(HERE, "media_root", ns.media_root)
        except config.ConfigError as e:
            raise SystemExit(f"pass --media-root or configure [data.{NAME}] media_root: {e}") from None
        archive = media_root / "raw" / ARCHIVE
        if archive.is_file():
            got = _sha256(archive)
            if got != ARCHIVE_SHA256:
                raise SystemExit(f"{archive}: sha256 {got}, pinned {ARCHIVE_SHA256}")
    if ns.metadata is not None:
        data = ns.metadata.read_bytes()
    else:
        data = metadata_from_media(media_root)
    got = hashlib.sha256(data).hexdigest()
    if ns.write_metadata is not None:
        ns.write_metadata.write_bytes(data)
        print(f"metadata written to {ns.write_metadata} (sha256 {got})", file=sys.stderr)
        return 0 if got == METADATA_SHA256 else 1
    if got != METADATA_SHA256:
        raise SystemExit(f"metadata sha256 {got}, pinned {METADATA_SHA256}: another archive or another derivation")
    meta = read_metadata(data)
    staged = len(meta)
    if media_root is not None:
        staged = sum(1 for b, s, m in movies() if (media_root / "dev" / b / s / m / "scene").is_dir())
    out = freeze(meta, staged=staged)
    report = {k: v for k, v in out.items() if k != "manifest_bytes"}
    if ns.check:
        committed = gzip.decompress((HERE / "manifest.csv.gz").read_bytes())
        facts = _yaml_facts()
        drift = []
        if committed != out["manifest_bytes"]:
            drift.append("manifest.csv.gz differs")
        if facts["sha256"] != out["manifest"]["sha256"]:
            drift.append("benchmark.yaml manifest.sha256 differs")
        if facts["budget_clips"] != out["budget_clips"]:
            drift.append(f"budget.clips {facts['budget_clips']} != {out['budget_clips']}")
        if facts["upstream"] != out["upstream"]:
            drift.append(f"manifest.upstream differs: {facts['upstream']} != {out['upstream']}")
        print(json.dumps(report, indent=1))
        print("manifest matches" if not drift else "DRIFT: " + "; ".join(drift), f"({out['manifest']['sha256']})", file=sys.stderr)
        return 0 if not drift else 1
    ns.out.mkdir(parents=True, exist_ok=True)
    wrote = write_if_changed(ns.out / "manifest.csv.gz", gzip_bytes(out["manifest_bytes"]))
    print(json.dumps(report, indent=1))
    print(f"manifest.csv.gz {'written' if wrote else 'unchanged'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
