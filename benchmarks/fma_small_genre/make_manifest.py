#!/usr/bin/env python
"""Freeze the yavih ``fma_small_genre`` manifest from the official FMA metadata.

Inputs (all read-only):

* ``fma_metadata/tracks.csv`` from the official ``fma_metadata.zip`` (mdeff/fma, the archive the repository README
  links at ``https://os.unil.cloud.switch.ch/fma/fma_metadata.zip``; zip sha256 ``d9527a52…``, tracks.csv sha256
  ``f73260fd…``, both pinned below). Its three-row header names each column by two levels; the columns read are
  ``('set', 'subset')``, ``('set', 'split')``, ``('track', 'genre_top')`` and ``('artist', 'id')``, keyed by
  ``track_id``, exactly as ``utils.load`` of mdeff/fma @ ``607364e`` reads them. The rows are the 8 000 tracks with
  ``('set', 'subset') == 'small'``, in file order (ascending ``track_id``): ``clip_id`` = the six-digit track id,
  ``labels`` = ``genre_top``, ``split`` = ``('set', 'split')`` as upstream names it (``training`` 6 400,
  ``validation`` 800, ``test`` 800; the official artist-filtered split), ``rel_path`` =
  ``fma_small/<id[:3]>/<id>.mp3`` (``utils.get_audio_path``), ``artist_id`` = ``('artist', 'id')``.
* with the media staged (not with ``--no-media``): ``<media_root>/fma_small/`` for presence (one ``os.scandir`` per
  directory) and the size of every mp3, and ``fma_small/checksums`` (the archive's own sha1 of every mp3) for the
  duplicate-audio audit.

Outputs, byte-identical on re-run: ``manifest.csv.gz`` (gzip ``mtime=0``, no file name), ``classes.csv`` (the eight
top-level genres in the order of X-ARES's ``class_label_maps``, ``src/tasks/freemusicarchive_genre_task.py`` of
``xares`` 0.1.3), and the ``manifest.upstream`` block (hashes, ``upstream_files``, ``curation``) printed as JSON on
stdout (paste into ``benchmark.yaml``; ``tests/test_folder.py`` re-checks the sums). The last column, ``smoke``,
marks the rows of ``yavih plan smoke``: within each split the first row of each genre (and, in ``training``, the
first of the three sub-two-second clips).

Curation (the counts go under ``manifest.upstream.curation``):

* three ``training`` mp3s of the archive hold no audio (``099134``, ``108925``, ``133297``; 0 s in the mdeff/fma wiki
  errata). They are excluded (``excluded.no_audio``), so ``training`` keeps 6 397 rows; with the media staged the
  script asserts that these three, and only these, are smaller than ``NO_AUDIO_MAX_BYTES``.
* three more ``training`` clips are short (``098565`` 1.6 s, ``098567`` 0.5 s, ``098569`` 1.5 s in the errata) and
  kept; ``short_clips`` counts them (``SHORT_TRACKS``). Other excerpts end a few milliseconds before 30 s; they are
  not counted (``protocol.clip_seconds`` 30 is the nominal excerpt length, never used to cut or pad).
* leakage audit: no artist has tracks in two splits (asserted; the split is artist-filtered upstream), and no mp3 of
  one split has the same bytes as an mp3 of another (asserted from ``fma_small/checksums`` when the media is staged).
* no train draw: every usable ``training`` track trains the probe, which chooses its epoch on the official
  ``validation`` split (``splits.validation``) and is scored on ``test``.

Usage::

    python "$(yavih bench path fma_small_genre)/make_manifest.py" --media-root "$(yavih config get fma_small_genre.media_root)"
    python "$(yavih bench path fma_small_genre)/make_manifest.py" --check     # re-derive, compare, write nothing
    python "$(yavih bench path fma_small_genre)/make_manifest.py" --no-media --metadata /path/to/fma_metadata/tracks.csv --check

``--media-root`` defaults to the configured ``[data.fma_small_genre] media_root``
(``YAVIH_DATA__FMA_SMALL_GENRE__MEDIA_ROOT``); ``--metadata`` defaults to ``<media_root>/fma_metadata/tracks.csv``.
``--no-media`` re-freezes from ``--metadata`` alone (no presence, size or checksum checks). ``--check`` exits 1 when
the re-derived ``manifest.csv.gz`` or ``classes.csv`` differs from the committed files. Writing rewrites the folder,
so run it in a git checkout of https://github.com/Bizilizi/yavih; ``yavih bench prepare fma_small_genre 03`` runs the
re-freeze check with ``bench verify``.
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
from pathlib import Path

from yavih import config
from yavih.freeze import csv_bytes, gzip_bytes, smoke_marks, write_if_changed

HERE = Path(__file__).resolve().parent

# Pinned upstream files (the official FMA object store, linked from the mdeff/fma README).
UPSTREAM_COMMIT = "607364e7d8263f890d23c838802f29637600611f"   # mdeff/fma: utils.load, utils.get_audio_path, baselines.ipynb
METADATA_ZIP_SHA256 = "d9527a5297a65da31c5676484d5047c3e2b8a8060ce72a46e26158be736bf265"   # fma_metadata.zip (sha1 f0df49ff…, as the README lists)
SMALL_ZIP_SHA256 = "f923bbef327820456d50965c3c320c3c7b6dab8456449429fd78f7ec96a5d02c"      # fma_small.zip (sha1 ade154f7…, as the README lists)
TRACKS_SHA256 = "f73260fd112b8cd42bcd4f7c8918fc66b19d9d4c7b97f4faedce524b59e95d6b"         # fma_metadata/tracks.csv
UPSTREAM_SOURCE = f"mdeff/fma @ {UPSTREAM_COMMIT[:7]}: fma_metadata.zip tracks.csv, ('set', 'subset') == 'small'"

# The X-ARES class map (xares 0.1.3, src/tasks/freemusicarchive_genre_task.py `class_label_maps`): the logit order.
CLASSES = ("Hip-Hop", "Pop", "Folk", "Experimental", "Rock", "International", "Electronic", "Instrumental")
SPLITS = {"training": 6400, "validation": 800, "test": 800}   # the official split of fma_small, 800 / 100 / 100 per genre
READ_SPLITS = ("training", "validation", "test")              # train, selection and eval rows (benchmark.yaml splits)
TOTAL_UPSTREAM = 8000

# The mdeff/fma wiki errata (fma_small): three mp3s hold no audio, three are under two seconds; all six are training.
NO_AUDIO_TRACKS = ("099134", "108925", "133297")
SHORT_TRACKS = ("098565", "098567", "098569")
NO_AUDIO_MAX_BYTES = 2000     # the no-audio files are a few hundred bytes; every other mp3 of the archive is far larger

MANIFEST_COLUMNS = ["clip_id", "labels", "split", "rel_path", "artist_id", "smoke"]
CLASSES_COLUMNS = ["index", "name"]
TRACKS_COLUMNS = {"subset": ("set", "subset"), "split": ("set", "split"), "genre_top": ("track", "genre_top"), "artist_id": ("artist", "id")}
LEAKAGE_AGAINST = ("artist ids across the three official splits (tracks.csv: none shared) and identical mp3 bytes across "
                   "splits (fma_small/checksums sha1: none)")


# ----------------------------------------------------------------------------- helpers


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_tracks(path: Path) -> list[dict[str, str]]:
    """``{track_id, subset, split, genre_top, artist_id}`` of every row of ``tracks.csv``, file order.

    The file has a three-row header (level 0, level 1, then ``track_id``), as ``utils.load`` reads it with
    ``pd.read_csv(filepath, index_col=0, header=[0, 1])``."""
    csv.field_size_limit(1 << 30)   # some free-text cells (artist bios) are long
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        level0, level1, level2 = next(reader), next(reader), next(reader)
        if level2[0] != "track_id" or len(level0) != len(level1):
            raise SystemExit(f"{path}: not the FMA tracks.csv layout (three header rows, first column track_id)")
        where = {(a, b): i for i, (a, b) in enumerate(zip(level0, level1, strict=True))}
        idx = {}
        for key, col in TRACKS_COLUMNS.items():
            if col not in where:
                raise SystemExit(f"{path}: column {col} not found")
            idx[key] = where[col]
        return [{"track_id": r[0], **{key: r[i] for key, i in idx.items()}} for r in reader]


def derive(tracks: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """``(kept, excluded)`` rows of the small subset in file order; asserts the release's counts and balance."""
    small = [t for t in tracks if t["subset"] == "small"]
    if len(small) != TOTAL_UPSTREAM:
        raise SystemExit(f"{len(small)} tracks have ('set', 'subset') == 'small', expected {TOTAL_UPSTREAM}")
    ids = [int(t["track_id"]) for t in small]
    if ids != sorted(ids) or len(set(ids)) != len(ids):
        raise SystemExit("tracks.csv is not in ascending, unique track_id order")
    rows = []
    for t in small:
        tid = f"{int(t['track_id']):06d}"
        rows.append({"clip_id": tid, "labels": t["genre_top"], "split": t["split"], "rel_path": f"fma_small/{tid[:3]}/{tid}.mp3",
                     "artist_id": str(int(t["artist_id"]))})
    counts = Counter(r["split"] for r in rows)
    if dict(counts) != SPLITS:
        raise SystemExit(f"split counts {dict(counts)} differ from the release {SPLITS}")
    per = Counter((r["split"], r["labels"]) for r in rows)
    if {r["labels"] for r in rows} != set(CLASSES) or any(per[(s, c)] != n // len(CLASSES) for s, n in SPLITS.items() for c in CLASSES):
        raise SystemExit(f"fma_small is balanced (800 / 100 / 100 per genre and split); this is not: {dict(per)}")
    by_id = {r["clip_id"]: r for r in rows}
    for tid in NO_AUDIO_TRACKS + SHORT_TRACKS:
        if by_id[tid]["split"] != "training":
            raise SystemExit(f"errata track {tid} is in {by_id[tid]['split']}, expected training")
    excluded = [r for r in rows if r["clip_id"] in NO_AUDIO_TRACKS]
    kept = [r for r in rows if r["clip_id"] not in NO_AUDIO_TRACKS]
    return kept, excluded


def artist_audit(rows: list[dict[str, str]]) -> int:
    """Number of artists with tracks in more than one split (0: the split is artist-filtered)."""
    splits_of: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        splits_of[r["artist_id"]].add(r["split"])
    return sum(1 for s in splits_of.values() if len(s) > 1)


def smoke_column(rows: list[dict[str, str]]) -> list[str]:
    """``smoke`` marks: the first row of each genre in every split, and the first short training clip."""
    splits = [r["split"] for r in rows]
    groups = [[r["labels"]] + (["short"] if r["clip_id"] in SHORT_TRACKS else []) for r in rows]
    marks = smoke_marks(splits, groups, at_least=1)
    return [m if s in READ_SPLITS else "" for s, m in zip(splits, marks, strict=True)]


def manifest_rows(rows: list[dict[str, str]]) -> list[list[str]]:
    smoke = smoke_column(rows)
    return [[r["clip_id"], r["labels"], r["split"], r["rel_path"], r["artist_id"], m] for r, m in zip(rows, smoke, strict=True)]


def classes_bytes() -> bytes:
    return csv_bytes(CLASSES_COLUMNS, [[str(i), name] for i, name in enumerate(CLASSES)])


def media_audit(media_root: Path, kept: list[dict[str, str]], excluded: list[dict[str, str]]) -> tuple[Counter, dict]:
    """Missing mp3s per split, the size check of the no-audio files, and identical mp3s (``fma_small/checksums``)."""
    sizes: dict[str, int] = {}
    for d in sorted({r["rel_path"].rsplit("/", 1)[0] for r in kept + excluded}):
        p = media_root / d
        if p.is_dir():
            for e in os.scandir(p):
                sizes[f"{d}/{e.name}"] = e.stat().st_size
    missing = Counter(r["split"] for r in kept if r["rel_path"] not in sizes)
    tiny = sorted(r["clip_id"] for r in kept + excluded if sizes.get(r["rel_path"], NO_AUDIO_MAX_BYTES) < NO_AUDIO_MAX_BYTES)
    if tiny != sorted(NO_AUDIO_TRACKS):
        raise SystemExit(f"mp3s under {NO_AUDIO_MAX_BYTES} B: {tiny}, expected exactly the no-audio tracks {list(NO_AUDIO_TRACKS)}")
    split_of = {r["rel_path"].split("/", 1)[1]: r["split"] for r in kept}
    splits_of_digest: dict[str, list[str]] = defaultdict(list)
    with open(media_root / "fma_small" / "checksums", encoding="utf-8") as fh:
        for line in fh:
            digest, _, name = line.strip().partition("  ")
            if name in split_of:
                splits_of_digest[digest].append(split_of[name])
    audit = {
        "checksummed": sum(len(v) for v in splits_of_digest.values()),
        "identical_mp3_groups": sum(1 for v in splits_of_digest.values() if len(v) > 1),
        "cross_split_identical_mp3": sum(1 for v in splits_of_digest.values() if len(set(v)) > 1),
    }
    return missing, audit


# ----------------------------------------------------------------------------- main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--media-root", type=Path, default=None, help="the staged root (fma_small/, fma_metadata/); default the configured [data.fma_small_genre] media_root")
    p.add_argument("--metadata", type=Path, default=None, help="fma_metadata/tracks.csv (default: <media-root>/fma_metadata/tracks.csv)")
    p.add_argument("--no-media", action="store_true", help="skip presence, size and checksum checks (re-freeze from --metadata alone)")
    p.add_argument("--out", type=Path, default=HERE, help="benchmark folder to write (default: this folder)")
    p.add_argument("--check", action="store_true", help="re-derive and compare against the committed manifest.csv.gz and classes.csv; write nothing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.no_media and args.metadata is None:
        raise SystemExit("--no-media needs --metadata (a copy of fma_metadata/tracks.csv)")
    media_root = None
    if not args.no_media:
        try:
            media_root = config.folder_root(HERE, "media_root", args.media_root)
        except config.ConfigError as e:
            raise SystemExit(f"pass --media-root or configure the staged FMA root: {e}") from None
    tracks_path = args.metadata or (media_root / "fma_metadata" / "tracks.csv")
    log = lambda m: print(f"[make_manifest fma_small_genre] {m}", file=sys.stderr)  # noqa: E731

    # 1. the official metadata, sha-pinned, file order.
    if not tracks_path.is_file():
        raise SystemExit(f"{tracks_path} not found: the manifest is derived from fma_metadata/tracks.csv (prepare step 01)")
    got = sha256_file(tracks_path)
    if got != TRACKS_SHA256:
        raise SystemExit(f"{tracks_path} has sha256 {got}, expected {TRACKS_SHA256} (the official fma_metadata.zip)")
    kept, excluded = derive(read_tracks(tracks_path))
    log(f"tracks.csv: {len(kept)} rows kept, {len(excluded)} excluded (no audio)")

    # 2. leakage audit: artists across splits.
    cross_artists = artist_audit(kept + excluded)
    if cross_artists:
        raise SystemExit(f"{cross_artists} artists have tracks in two splits; the official split is artist-filtered")

    # 3. the staged media: presence, the no-audio files, identical mp3s across splits.
    missing: Counter = Counter()
    if args.no_media:
        log("--no-media: presence assumed (staged == listed); size and checksum audits not run")
    else:
        missing, audit = media_audit(media_root, kept, excluded)
        log(f"media: missing {dict(missing) or 0}; {audit}")
        if audit["cross_split_identical_mp3"]:
            raise SystemExit(f"{audit['cross_split_identical_mp3']} identical mp3s sit in two splits (fma_small/checksums)")

    # 4. manifest.csv.gz + classes.csv (fixed column and row order).
    rows_out = manifest_rows(kept)
    manifest_data = csv_bytes(MANIFEST_COLUMNS, rows_out)
    classes_data = classes_bytes()
    manifest_sha = hashlib.sha256(manifest_data).hexdigest()
    classes_sha = hashlib.sha256(classes_data).hexdigest()
    if args.check:
        same_m = gzip.decompress((HERE / "manifest.csv.gz").read_bytes()) == manifest_data
        same_c = (HERE / "classes.csv").read_bytes() == classes_data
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

    # 5. the manifest.upstream block (paste into benchmark.yaml).
    listed = Counter(r["split"] for r in kept)
    report = {
        "manifest": {"sha256": manifest_sha, "classes_sha256": classes_sha, "rows": len(rows_out)},
        "upstream": {
            "source": UPSTREAM_SOURCE,
            "sha256": TRACKS_SHA256,
            "rows": TOTAL_UPSTREAM,
            "upstream_files": {"fma_metadata/tracks.csv": TRACKS_SHA256},
            "curation": {
                "total_upstream": TOTAL_UPSTREAM,
                "per_split": {s: {"listed": listed[s], "staged": listed[s] - missing[s], "missing": missing[s]} for s in SPLITS},
                "excluded": {"no_audio": len(excluded)},
                "short_clips": len(SHORT_TRACKS),
                "leakage_audit": {"against": LEAKAGE_AGAINST, "excluded": 0},
            },
        },
        "derived": {
            "per_split_genre": {s: dict(sorted(Counter(r["labels"] for r in kept if r["split"] == s).items())) for s in SPLITS},
            "artists": len({r["artist_id"] for r in kept + excluded}),
            "smoke_rows": dict(Counter(r[2] for r in rows_out if r[5])),
            "chance_acc": 1.0 / len(CLASSES),
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
