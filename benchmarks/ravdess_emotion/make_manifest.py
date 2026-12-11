#!/usr/bin/env python
"""Freeze the yavih ``ravdess_emotion`` manifest: RAVDESS emotional speech in MVEB's five folds.

Protocol source: MVEB's ``RAVDESSAVClassification`` (mteb @ ``9ce1378a``,
``mteb/tasks/classification/eng/ravdess_av_classification.py``): the 1 440 audio-visual speech clips of RAVDESS, the
label ``emotion`` (8 classes), ``is_cross_validation = True`` over the one ``test`` split, i.e.
``mteb/abstasks/classification.py`` ``_evaluate_subset_cross_validation``: ``KFold(n_splits=5, shuffle=True,
random_state=42)`` (``AbsTask`` seed 42) over the dataset's rows, ``main_score = "accuracy"``, the mean over the five
held-out folds. mteb reads its re-upload of the clips (HF ``mteb/RAVDESS_AV`` @ ``13af0838``); this folder reads the
owner's release (Zenodo record 1188976, v1.0.0) and rebuilds the same rows in the same order:

1. the clip list: the 1 440 full audio-video speech files ``01-01-EE-II-SS-RR-AA.mp4`` of
   ``Video_Speech_Actor_01.zip`` … ``Video_Speech_Actor_24.zip`` (each zip also holds the 60 video-only ``02-01-*``
   files, not read). The mp4 is the one stored file of both streams: ``video`` is its H.264 track and ``audio`` its
   own AAC track, which is what mteb's ``audio`` column holds (decoded to mono 16 kHz). The owner also publishes an
   audio-only file of every performance (``03-01-*.wav``, ``Audio_Speech_Actors_01-24.zip``); those are not read
   (X-ARES reads them);
2. the row order: actor ``01`` … ``24``, then file name, which is the row order of ``mteb/RAVDESS_AV``'s 14 parquet
   shards (checked by ``--mteb``, below);
3. the folds: scikit-learn's ``KFold(5, shuffle=True, random_state=42)`` over that order (its index arithmetic copied
   below, ``kfold_test_indices``; when scikit-learn is importable the result is also asserted equal to its own
   ``KFold``): test fold ``k`` of mteb's loop is split ``fold<k>``, 288 clips each;
4. the label: the emotion code ``EE`` of the file name (01 neutral, 02 calm, 03 happy, 04 sad, 05 angry, 06 fearful,
   07 disgust, 08 surprised; the owner's README), ``classes.csv`` in code order. The extras ``actor``, ``sex`` (odd
   actor numbers are male), ``statement`` (01 "Kids are talking by the door", 02 "Dogs are sitting by the door"),
   ``intensity`` (01 normal, 02 strong; neutral has no strong intensity) and ``repetition`` are the other fields of
   the name.

Inputs (read-only). The rows depend on the 1 440 member names only: ``Actor_<AA>/01-01-*.mp4`` of the 24 video zips,
whose sorted list (one name per line, each line ending in a newline) has sha256 ``NAMES_SHA256`` (pinned below; a
list with another digest is refused). With media, they are listed from the staged ``<media_root>/video/Actor_<AA>/``
(``yavih bench prepare ravdess_emotion 02`` extracts them from the zips, which ``01`` downloads and checks against
Zenodo's md5 and the pinned sha256, ``ZIP_SHA256``); their facts are read by ``yavih bench verify --census``, not
here. ``--no-media --metadata FILE`` reads the list from FILE instead (02 writes it as ``<media_root>/members.txt``;
the folder test rebuilds it from the committed manifest).

Outputs, byte-identical on re-run: ``manifest.csv.gz`` (gzip ``mtime=0``, no file name), ``classes.csv``, and the
``manifest.upstream`` block printed as JSON on stdout (paste into ``benchmark.yaml``; ``tests/test_folder.py``
re-checks it). The last column, ``smoke``, marks the rows of ``yavih plan smoke``: in every fold, in manifest
order, the first row of each emotion (8 per fold, 40 rows). No train draw: every clip of the four other folds trains
each fold's probe.

Usage::

    yavih bench prepare ravdess_emotion 01      # download the 24 zips (13.4 GB) and check them
    yavih bench prepare ravdess_emotion 02      # extract the 1 440 mp4, write members.txt
    python "$(yavih bench path ravdess_emotion)/make_manifest.py" --media-root "$(yavih config get ravdess_emotion.media_root)"
    python "$(yavih bench path ravdess_emotion)/make_manifest.py" --check     # re-derive, compare, write nothing
    python "$(yavih bench path ravdess_emotion)/make_manifest.py" --no-media --metadata members.txt --check

Cross-check against MVEB's dataset (writes nothing)::

    python "$(yavih bench path ravdess_emotion)/make_manifest.py" --mteb hf          # ranged reads over HTTPS
    python "$(yavih bench path ravdess_emotion)/make_manifest.py" --mteb DIR         # a local copy of data/*.parquet

It reads only the ``video_id``, ``emotion`` and ``gender`` columns of ``data/test-000{00..13}-of-00014.parquet``
(pyarrow; ``hf`` also needs fsspec and reads a few MB of the 6.98 GB), checks a local shard against its pinned
LFS sha256 (``MTEB_SHARD_SHA256``), and exits 0 only when mteb's rows are the committed manifest's rows in the same
order (so mteb's ``KFold`` puts every clip in the manifest's fold) with the same emotion (mteb's integer is the
index of the sorted emotion names) and sex (``gender`` 0 male, 1 female). Run 2026-12-08 over HTTPS: all 1 440 rows agree (same order, fold, emotion and sex).

mteb's ``audio`` column is the mp4's own audio track: on 60 rows of shards 3, 7 and 12 (2026-12-08), its cell (RIFF,
16 kHz, mono) has exactly the length of the staged mp4's track decoded by ``ffmpeg -vn -ac 1 -ar 16000`` and
correlates 1.0 with it at lag 0 on all 60; against the owners' audio-only wav of the same recording no length matches
and the best lag is 533 samples at 16 kHz (correlation 0.973-0.997).

``--media-root`` defaults to the configured ``[data.ravdess_emotion] media_root``
(``YAVIH_DATA__RAVDESS_EMOTION__MEDIA_ROOT``). ``--check`` exits 1 when the re-derived ``manifest.csv.gz`` or
``classes.csv`` differs from the committed files. Writing rewrites the folder, so run it in a git checkout of
https://github.com/Bizilizi/yavih installed with ``pip install -e``; ``yavih bench prepare ravdess_emotion 03`` runs
the full re-freeze with ``bench verify``.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from yavih import config
from yavih.freeze import csv_bytes, gzip_bytes, smoke_marks, write_if_changed

HERE = Path(__file__).resolve().parent

N_ACTORS = 24
PER_ACTOR = 60
TOTAL_UPSTREAM = N_ACTORS * PER_ACTOR        # 1 440 audio-video speech recordings
N_SPLITS = 5                                 # mteb AbsTaskClassification.n_splits
SEED = 42                                    # mteb AbsTask seed (KFold random_state)
FOLDS = tuple(f"fold{k}" for k in range(N_SPLITS))
PER_FOLD = TOTAL_UPSTREAM // N_SPLITS        # 288

# The owner's emotion codes (RAVDESS README, Zenodo 1188976) in code order = classes.csv order.
EMOTIONS = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad",
            "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"}
STATEMENTS = {"01": "kids", "02": "dogs"}    # "Kids are talking by the door" / "Dogs are sitting by the door"
INTENSITIES = {"01": "normal", "02": "strong"}

ZENODO_RECORD = "1188976"
ZENODO_VERSION = "1.0.0"
VIDEO_ZIPS = tuple(f"Video_Speech_Actor_{a:02d}.zip" for a in range(1, N_ACTORS + 1))
# sha256 of the sorted member list (1 440 names, one per line, each line ending "\n"): Actor_<AA>/01-01-*.mp4 of the
# 24 video zips, as staged by prepare/02_extract.py.
NAMES_SHA256 = "3fcd728f3e56e62a9c94aac53cdea9c1fb78261c6f1668679fae1d844d08fcd4"
# sha256 of the zips themselves (prepare/01_download.sh checks them, and Zenodo's md5)
ZIP_SHA256: dict[str, str] = {
    "Video_Speech_Actor_01.zip": "72352ae8afd4d36dd1efc22327167c79afb4a8c7d5dc30072b2500afe1f5729b",
    "Video_Speech_Actor_02.zip": "149b862a0081af6bc800ed17cdf1cd7d2a93e2b51a0712000325c5f6407568a7",
    "Video_Speech_Actor_03.zip": "4f71c4ae5e0cd652f3dcf7f3df7b2565624f6eccffb36a51b652d879e4abc15e",
    "Video_Speech_Actor_04.zip": "8c8cb60406e6c48281d08ee8ce9f2607422860c1f42b664844db75c28fb924d5",
    "Video_Speech_Actor_05.zip": "7d1bda3841b4cc05bb2dad7d430bfe3d5d27c45ede3e14d045a51229f4800eae",
    "Video_Speech_Actor_06.zip": "2dc6e79db84fae061449f80af5d39654d997f4641d40ca47c85d7efebb54bc2a",
    "Video_Speech_Actor_07.zip": "b2103e2444638473f12e82d9e01dc8643cdeb18f9dfbc747827dcbab563e0e08",
    "Video_Speech_Actor_08.zip": "722000c6bde802339157a7f335b6f8b2e619c88c5fc428e1a02a60b30bab0621",
    "Video_Speech_Actor_09.zip": "03499a4ca77a31f112ceb311b0bf4102161f3fa04ea3acbec860235e4d4a90f5",
    "Video_Speech_Actor_10.zip": "031dfb79ad3edbecf83f79c5aa604cf3ca2c55603291ad3ee1ac9a87408fd6ea",
    "Video_Speech_Actor_11.zip": "430295a66e947a0778d4f9f2c8b47619f8807f9926bf194f06e874506e56cb25",
    "Video_Speech_Actor_12.zip": "098ae75446ac9f84851e0b2a6f0bc008917a7d99f4bb79c20b239368c6a35eda",
    "Video_Speech_Actor_13.zip": "c19561779b1defd732499d47916def659a59fa119ef48a62a8d7a1bfec20924b",
    "Video_Speech_Actor_14.zip": "92139adc3bb60213b3a998f999244b16b44950aaab02778e726167d3bf91066f",
    "Video_Speech_Actor_15.zip": "0ba147f1d9912452894cd816947ae27cca6742df0be5faa2f93effa3cf504574",
    "Video_Speech_Actor_16.zip": "81eb9b2d2152d246cc8c26e3b76cfcd6ba9d6767dfec91f49497502de0c0e9ae",
    "Video_Speech_Actor_17.zip": "14a2ff4a3ba73b840f9624bce89a8e7296cd5b13feb27f2d266f77a8380a513b",
    "Video_Speech_Actor_18.zip": "ab51f97fd0b279c3292d7224ebc577c270421feb69f58893274855bd6728aeac",
    "Video_Speech_Actor_19.zip": "ee9e1c4ba4f25e8a8997dee610aa659a7cfb4b0c673a617d6073323d6a928b3d",
    "Video_Speech_Actor_20.zip": "54573480667cf41fc10296a4f9d9a4bd4eefd872e31f78ea1ce88a615e039292",
    "Video_Speech_Actor_21.zip": "3f4499c282d704e0e6ba055557126f27512941e5ee7b6375419db19838527274",
    "Video_Speech_Actor_22.zip": "4ec3bee8ae2875b0f5170c8e902c8651de708c491c7365993acaa7e41429c47e",
    "Video_Speech_Actor_23.zip": "55e68278ff74fb82d52a6c88d768fd34fb9962b43f7e9f502d3b7ad23c8a52a7",
    "Video_Speech_Actor_24.zip": "dd582021cda20dce2225363c8ead648deb7c2891d59173e0ee3c8e32ec9b9438",
}
UPSTREAM_SOURCE = (f"RAVDESS, Zenodo record {ZENODO_RECORD} v{ZENODO_VERSION}: the 01-01-*.mp4 members of "
                   "Video_Speech_Actor_01..24.zip")

# MVEB's copy (the cross-check only, --mteb): HF dataset mteb/RAVDESS_AV, its 14 parquet shards' LFS sha256.
MTEB_REPO = "mteb/RAVDESS_AV"
MTEB_REVISION = "13af08387c3ce5e86c179a3718eb158669268d65"
MTEB_SHARD_SHA256 = {
    "test-00000-of-00014.parquet": "d0abc8520289f426fc4540a0b3ee580aeb0972703654b0c0fcb987e210fdf7d3",
    "test-00001-of-00014.parquet": "8b491334f558969703e7a05ae01d790e3125589cc1cf23a618d60cb16c15ffaf",
    "test-00002-of-00014.parquet": "9aad4a6f2197b941d8f91bdfeed95edc2ed6009fd68e2158210a0f131b8fc575",
    "test-00003-of-00014.parquet": "56c4c0917694e9bb25d6f10ba42ae0fb0def287d3f0d59e27e8b672dba78aabd",
    "test-00004-of-00014.parquet": "4cf585164d770168e2bb02c15a09e20d599ee9abfc53fecc9b54c20ca8f87c67",
    "test-00005-of-00014.parquet": "e7580b5d121c5b648085421edad96072bc4a29fa8dbe8be3d7ff9b1907c5cde1",
    "test-00006-of-00014.parquet": "e843e258f0e0a8e26245ea7a6b9d7202993a67c48e1df35808b43f390e7e242f",
    "test-00007-of-00014.parquet": "451ca2499d320092f2af622fafb2b5dd99063220e0cb8faeee07ac7d951cd032",
    "test-00008-of-00014.parquet": "ef4f80533a5cf92969e278a5566ab36bae66ba3b090c04ea2ef34958ffa29045",
    "test-00009-of-00014.parquet": "055a55e19b59620a1e2c1983fbde7b7217486e2c5c71aa53c1653b1b780bb7b9",
    "test-00010-of-00014.parquet": "5add7a73621adb80e37e4bf8d63384e4853beb4b67aa91e3043159b346eb6ac5",
    "test-00011-of-00014.parquet": "8b442b8dd912c000a6ef9570f466899cf05ae453adc66b76aff753f9169d617f",
    "test-00012-of-00014.parquet": "9faacfe5f84a4e64e6ddf88000bc08366bc4eda881d226e11e32391697dd8e2d",
    "test-00013-of-00014.parquet": "28a1f06227bcf69ecf18f7e39e86bdf0028c274459cce45f796d9f18ea34474e",
}

MANIFEST_COLUMNS = ["clip_id", "labels", "split", "rel_video", "actor", "sex", "statement", "intensity", "repetition",
                    "smoke"]
CLASSES_COLUMNS = ["index", "name"]


# ----------------------------------------------------------------------------- the folds
#
# Copied from scikit-learn (https://github.com/scikit-learn/scikit-learn, BSD-3-Clause), tag 1.9.0,
# sklearn/model_selection/_split.py KFold._iter_test_indices, with check_random_state(int) written out as
# np.random.RandomState(int) (sklearn/utils/validation.py). Changes: a function of n_samples instead of a method; it
# returns the list of test-index arrays. mteb @ 9ce1378a (mteb/abstasks/classification.py,
# _evaluate_subset_cross_validation) calls it as KFold(n_splits=self.n_splits, shuffle=True,
# random_state=self.seed).split(range(num_samples)) with n_splits 5 and seed 42, and scores test fold i of the loop.


def kfold_test_indices(n_samples: int, n_splits: int = N_SPLITS, random_state: int = SEED) -> list[np.ndarray]:
    indices = np.arange(n_samples)
    np.random.RandomState(random_state).shuffle(indices)

    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=int)
    fold_sizes[: n_samples % n_splits] += 1
    current = 0
    out = []
    for fold_size in fold_sizes:
        start, stop = current, current + fold_size
        out.append(indices[start:stop])
        current = stop
    return out


def fold_of_rows(n_samples: int) -> list[str]:
    """``fold<k>`` of every row, ``k`` the position of its test fold in mteb's loop."""
    fold = [""] * n_samples
    for k, test in enumerate(kfold_test_indices(n_samples)):
        for i in test.tolist():
            fold[i] = FOLDS[k]
    try:  # the copy against the library itself, when it is installed (it is not a dependency)
        from sklearn.model_selection import KFold
    except ImportError:
        return fold
    for k, (_, test) in enumerate(KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(range(n_samples))):
        if any(fold[i] != FOLDS[k] for i in test.tolist()):
            raise SystemExit(f"the copied KFold differs from scikit-learn's own on fold {k}")
    return fold


# ----------------------------------------------------------------------------- names


def parse_name(stem: str) -> dict[str, str]:
    """``MM-VC-EE-II-SS-RR-AA`` -> its fields (RAVDESS README)."""
    parts = stem.split("-")
    if len(parts) != 7 or not all(len(p) == 2 and p.isdigit() for p in parts):
        raise SystemExit(f"{stem!r} is not a RAVDESS file name MM-VC-EE-II-SS-RR-AA")
    keys = ("modality", "vocal_channel", "emotion", "intensity", "statement", "repetition", "actor")
    return dict(zip(keys, parts, strict=True))


def names_digest(names: list[str]) -> str:
    return hashlib.sha256("".join(f"{n}\n" for n in sorted(names)).encode("utf-8")).hexdigest()


def staged_names(media_root: Path) -> list[str]:
    """The member names as staged: ``Actor_<AA>/<file>`` of the 01-01 mp4s under ``video/``."""
    base = media_root / "video"
    if not base.is_dir():
        raise SystemExit(f"{base} not found: run `yavih bench prepare ravdess_emotion 02`")
    names: list[str] = []
    for actor_dir in sorted(e.name for e in os.scandir(base) if e.is_dir()):
        names += [f"{actor_dir}/{e.name}" for e in os.scandir(base / actor_dir)
                  if e.name.startswith("01-01-") and e.name.endswith(".mp4")]
    return sorted(names)


def derive(names: list[str]) -> list[dict[str, str]]:
    """Manifest rows, in mteb's order (actor, then file name), from the member names."""
    videos = sorted(n for n in names if n.endswith(".mp4"))
    if len(videos) != TOTAL_UPSTREAM or len(videos) != len(names):
        raise SystemExit(f"{len(videos)} mp4 of {len(names)} names, expected {TOTAL_UPSTREAM} mp4 and nothing else")
    rows = []
    for v in videos:
        actor_dir, fname = v.split("/")
        stem = fname[:-4]
        f = parse_name(stem)
        if (f["modality"], f["vocal_channel"]) != ("01", "01") or actor_dir != f"Actor_{f['actor']}":
            raise SystemExit(f"{v}: not a full audio-video speech file of its actor")
        rows.append({
            "clip_id": stem, "labels": EMOTIONS[f["emotion"]], "rel_video": f"video/{v}",
            "actor": f["actor"], "sex": "male" if int(f["actor"]) % 2 else "female",
            "statement": STATEMENTS[f["statement"]], "intensity": INTENSITIES[f["intensity"]],
            "repetition": str(int(f["repetition"])),
        })
    rows.sort(key=lambda r: (int(r["actor"]), r["clip_id"]))   # mteb/RAVDESS_AV's row order
    for r, fold in zip(rows, fold_of_rows(len(rows)), strict=True):
        r["split"] = fold
    return rows


# ----------------------------------------------------------------------------- the mteb cross-check


def read_mteb_columns(source: str) -> tuple[list[dict], dict[str, str | None]]:
    """``video_id``, ``emotion``, ``gender`` of mteb/RAVDESS_AV's 14 shards in shard order, read with pyarrow from a
    local directory (each shard checked against its pinned sha256) or, for ``hf``, by ranged HTTPS reads."""
    import pyarrow.parquet as pq

    rows: list[dict] = []
    digests: dict[str, str | None] = {}
    for name in sorted(MTEB_SHARD_SHA256):
        if source == "hf":
            import fsspec

            url = f"https://huggingface.co/datasets/{MTEB_REPO}/resolve/{MTEB_REVISION}/data/{name}"
            with fsspec.filesystem("http").open(url, block_size=1 << 20, cache_type="readahead") as fh:
                table = pq.ParquetFile(fh).read(columns=["video_id", "emotion", "gender"])
            digests[name] = None
        else:
            base = Path(source)
            path = base / name if (base / name).is_file() else base / "data" / name
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 22), b""):
                    h.update(chunk)
            digests[name] = h.hexdigest()
            if digests[name] != MTEB_SHARD_SHA256[name]:
                raise SystemExit(f"{path} has sha256 {digests[name]}, pinned {MTEB_SHARD_SHA256[name]} ({MTEB_REPO} @ {MTEB_REVISION[:8]})")
            table = pq.read_table(path, columns=["video_id", "emotion", "gender"])
        rows += table.to_pylist()
    return rows, digests


def compare_mteb(mteb_rows: list[dict], ours: list[dict[str, str]]) -> dict:
    """mteb's rows (``video_id``, ``emotion``, ``gender``, in mteb's order) against the manifest's rows."""
    sorted_names = sorted(EMOTIONS.values())          # mteb's emotion integer indexes the sorted names
    by_id = {r["video_id"]: r for r in mteb_rows}
    order_ok = [f"{r['clip_id']}.mp4" for r in ours] == [r["video_id"] for r in mteb_rows]
    mine = [(r, by_id.get(f"{r['clip_id']}.mp4")) for r in ours]
    emotion_bad = [r["clip_id"] for r, m in mine if m is not None and sorted_names[int(m["emotion"])] != r["labels"]]
    sex_bad = [r["clip_id"] for r, m in mine if m is not None and ("male", "female")[int(m["gender"])] != r["sex"]]
    # mteb's own folds, drawn over mteb's rows, against the manifest's split
    mteb_fold = {mteb_rows[i]["video_id"]: FOLDS[k]
                 for k, t in enumerate(kfold_test_indices(len(mteb_rows))) for i in t.tolist()}
    fold_bad = [r["clip_id"] for r in ours if mteb_fold.get(f"{r['clip_id']}.mp4") != r["split"]]
    missing = [r["clip_id"] for r, m in mine if m is None]
    ok = order_ok and len(mteb_rows) == len(ours) and not (emotion_bad or sex_bad or fold_bad or missing)
    return {"manifest_rows": len(ours), "mteb_rows": len(mteb_rows), "same_order": order_ok,
            "fold_mismatch": len(fold_bad), "emotion_mismatch": len(emotion_bad), "sex_mismatch": len(sex_bad),
            "missing_from_mteb": len(missing),
            "examples": {"fold": fold_bad[:5], "emotion": emotion_bad[:5], "sex": sex_bad[:5], "missing": missing[:5]},
            "ok": ok}


def check_mteb(source: str, manifest_path: Path, log) -> int:
    """``--mteb``: the committed manifest against mteb's rows; 0 when order, folds, emotion and sex all agree."""
    mteb_rows, digests = read_mteb_columns(source)
    ours = list(csv.DictReader(io.StringIO(gzip.decompress(manifest_path.read_bytes()).decode("utf-8"))))
    result = compare_mteb(mteb_rows, ours)
    print(json.dumps({"mteb": {"repo": MTEB_REPO, "revision": MTEB_REVISION, "source": source, "shard_sha256": digests},
                      **result}, indent=2))
    log(f"--mteb: {result['mteb_rows']} rows, same order {result['same_order']}; {result['fold_mismatch']} fold / "
        f"{result['emotion_mismatch']} emotion / {result['sex_mismatch']} sex mismatches; "
        f"{'agree' if result['ok'] else 'DISAGREE'}")
    return 0 if result["ok"] else 1


# ----------------------------------------------------------------------------- main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--media-root", type=Path, default=None, help="the staged RAVDESS (video/); default the configured [data.ravdess_emotion] media_root")
    p.add_argument("--metadata", type=Path, default=None, help="the member list (members.txt) instead of listing the staged media (with --no-media)")
    p.add_argument("--no-media", action="store_true", help="read no media: the member names come from --metadata; no presence check")
    p.add_argument("--out", type=Path, default=HERE, help="benchmark folder to write (default: this folder)")
    p.add_argument("--check", action="store_true", help="re-derive and compare against the committed manifest.csv.gz and classes.csv; write nothing")
    p.add_argument("--mteb", default=None, metavar="hf|DIR",
                   help="cross-check only: compare the committed manifest with mteb/RAVDESS_AV's rows (hf = ranged HTTPS reads; DIR = local parquet shards); writes nothing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    log = lambda m: print(f"[make_manifest ravdess_emotion] {m}", file=sys.stderr)  # noqa: E731
    if args.mteb is not None:
        return check_mteb(args.mteb, HERE / "manifest.csv.gz", log)
    if args.no_media != (args.metadata is not None):
        raise SystemExit("--no-media and --metadata go together (the member list replaces the staged media)")
    media_root = None
    if args.no_media:
        if not args.metadata.is_file():
            raise SystemExit(f"{args.metadata} not found")
        names = sorted(line for line in args.metadata.read_text(encoding="utf-8").splitlines() if line)
    else:
        try:
            media_root = config.folder_root(HERE, "media_root", args.media_root)
        except config.ConfigError as e:
            raise SystemExit(f"pass --media-root or configure the staged RAVDESS: {e}") from None
        names = staged_names(media_root)

    # 1. the pinned member list.
    digest = names_digest(names)
    if digest != NAMES_SHA256:
        raise SystemExit(f"the member list ({len(names)} names) has sha256 {digest}, expected {NAMES_SHA256} "
                         f"(Zenodo {ZENODO_RECORD} v{ZENODO_VERSION}; prepare/02_extract.py)")
    log(f"members: {len(names)} names, sha256 {digest[:16]}…")

    # 2. rows, folds and the invariants the protocol rests on.
    rows = derive(names)
    fold_counts = Counter(r["split"] for r in rows)
    if [fold_counts[f] for f in FOLDS] != [PER_FOLD] * N_SPLITS:
        raise SystemExit(f"fold counts {dict(fold_counts)} are not {N_SPLITS} x {PER_FOLD}")
    if Counter(r["actor"] for r in rows) != Counter({f"{a:02d}": PER_ACTOR for a in range(1, N_ACTORS + 1)}):
        raise SystemExit("every actor must have 60 speech clips")
    per_fold_class = Counter((r["split"], r["labels"]) for r in rows)
    if len(per_fold_class) != N_SPLITS * len(EMOTIONS):
        raise SystemExit("a fold misses an emotion")
    actor_folds: dict[str, set] = defaultdict(set)
    pair_folds: dict[tuple, set] = defaultdict(set)
    for r in rows:
        actor_folds[r["actor"]].add(r["split"])
        pair_folds[(r["actor"], r["labels"], r["intensity"], r["statement"])].add(r["split"])
    actors_all = sum(1 for v in actor_folds.values() if len(v) == N_SPLITS)
    pairs_split = sum(1 for v in pair_folds.values() if len(v) > 1)
    log(f"folds {dict(sorted(fold_counts.items()))}; {actors_all} of {len(actor_folds)} actors in all {N_SPLITS} folds; "
        f"{pairs_split} of {len(pair_folds)} repetition pairs split across folds")

    # 3. presence (the mp4s are listed only; bench verify --census reads their facts).
    media_bytes = 0
    if args.no_media:
        log("--no-media: presence assumed (staged == listed)")
    else:
        media_bytes = sum(os.path.getsize(media_root / r["rel_video"]) for r in rows)
        log(f"staged media {media_bytes / 1e9:.3f} GB")

    # 4. manifest.csv.gz + classes.csv; the smoke rows: the first clip of each emotion in every fold.
    smoke = smoke_marks([r["split"] for r in rows], [[r["labels"]] for r in rows])
    rows_out = [[r[c] for c in MANIFEST_COLUMNS[:-1]] + [m] for r, m in zip(rows, smoke, strict=True)]
    manifest_data = csv_bytes(MANIFEST_COLUMNS, rows_out)
    classes_data = csv_bytes(CLASSES_COLUMNS, [[str(i), name] for i, name in enumerate(EMOTIONS.values())])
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
        args.out.mkdir(parents=True, exist_ok=True)
        changed_m = write_if_changed(args.out / "manifest.csv.gz", gzip_bytes(manifest_data))
        changed_c = write_if_changed(args.out / "classes.csv", classes_data)
        log(f"manifest.csv.gz {'written' if changed_m else 'unchanged'} ({len(rows_out)} rows, sha256 {manifest_sha[:16]}…); "
            f"classes.csv {'written' if changed_c else 'unchanged'} (sha256 {classes_sha[:16]}…)")

    # 5. the manifest.upstream block (paste into benchmark.yaml).
    report = {
        "manifest": {"sha256": manifest_sha, "classes_sha256": classes_sha, "rows": len(rows_out)},
        "upstream": {
            "source": UPSTREAM_SOURCE,
            "sha256": digest,
            "rows": TOTAL_UPSTREAM,
            "upstream_files": {f"zenodo/{ZENODO_RECORD}/{k}": v for k, v in sorted(ZIP_SHA256.items())},
            "curation": {
                "total_upstream": TOTAL_UPSTREAM,
                "per_split": {f: {"listed": fold_counts[f], "staged": fold_counts[f], "missing": 0} for f in FOLDS},
                "excluded": {},
                "short_clips": 0,
                "leakage_audit": {
                    "against": (f"actors and repetition pairs across mteb's {N_SPLITS} folds (drawn over files): "
                                f"{actors_all} of {len(actor_folds)} actors in every fold, {pairs_split} of "
                                f"{len(pair_folds)} repetition pairs split; kept, MVEB's protocol"),
                    "excluded": 0,
                },
            },
        },
        "derived": {
            "per_class": dict(Counter(r["labels"] for r in rows)),
            "per_fold_class": {f: {e: per_fold_class[(f, e)] for e in EMOTIONS.values()} for f in FOLDS},
            "smoke_rows": {f: sum(1 for r, m in zip(rows, smoke, strict=True) if m and r["split"] == f) for f in FOLDS},
            "media_gb": round(media_bytes / 1e9, 3) if media_bytes else None,
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
