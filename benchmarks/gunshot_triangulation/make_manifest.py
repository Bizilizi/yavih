#!/usr/bin/env python
"""Freeze the yavih ``gunshot_triangulation`` manifest: which microphone heard a gunshot, in HEAR 2021's seven folds.

Protocol source: HEAR 2021's secret task ``gunshot_triangulation`` (hear-preprocess @ ``610d864``, v2021.1.1,
``hearpreprocess/secrettasks/hearsecrettasks/gunshot_triangulation.py``, task version ``v1.0``: scene, multiclass,
``split_mode: new_split_kfold``, ``nfolds: 7``, ``sample_duration: 1.5``, primary score ``top1_acc``). HEAR cuts its
88 clips out of the four raw recordings of Zenodo record 3997406 (Cooper and Shaw, Montana State University, CC0)
and publishes the built task in Zenodo record 6332517 (``hear2021-gunshot_triangulation-v1.0-full-48000.tar.gz``,
8 065 368 B, md5 ``44da3ab63bd0eb24fcbb93fe70495c12``, CC BY 4.0), with its fold files. The manifest is frozen from
those fold files and checked against the copied hear-preprocess code of ``hear_split.py``:

1. the rows: HEAR's 88 clip stems ``mic<m>_shot<s>_fid<f>`` in the order HEAR's ``GenerateTrainDataset`` writes
   them (shot 0 … 21, microphones 1 … 4 within a shot); shot ``s`` belongs to firearm ``[1] + [s // 3 + 1 for s in
   range(21)]`` (4 shots of firearm 1, then 3 of each of firearms 2 … 7, the dataset readme's table). The fold files
   must list exactly these 88 stems;
2. the label: the microphone (``mic1`` … ``mic4``), as HEAR's ``get_requires_metadata`` reads it from the stem, and
   as the fold files list it;
3. the split: the clip's fold in HEAR's fold files ``fold00.json`` … ``fold06.json``. HEAR's split key is the firearm,
   so each fold is one firearm (fold00 fid3, fold01 fid2, fold02 fid5, fold03 fid4, fold04 fid1, fold05 fid7, fold06
   fid6; 12 clips, fold04 16) and every fold holds all four microphones. ``hear_split.split_k_folds`` (the sorted
   firearm ids shuffled with ``random.Random("split_k_folds")``, ``np.array_split`` into seven) re-derives the same
   folds, and a disagreement is refused;
4. ``classes.csv`` = HEAR's ``labelvocabulary.csv`` (``mic1`` … ``mic4`` at indices 0 … 3).

Inputs (all read-only): HEAR's archive ``<media_root>/hear/hear2021-gunshot_triangulation-v1.0-full-48000.tar.gz``
(or ``--metadata``; its sha256 is pinned and another file is refused; an extracted copy of its
``tasks/gunshot_triangulation-v1.0-full/`` directory works too, its task files checked against their pinned sha256)
and, unless ``--no-media``, the 88 clips ``<media_root>/clips/<stem>.wav`` that ``prepare/02_segment.py`` cuts from
the raw recordings (presence and header facts: 48 kHz, mono, PCM_16, 72 000 samples).

Rows, in that order: ``clip_id`` = the stem; ``labels`` = the microphone; ``split`` = HEAR's fold; ``rel_path`` =
``clips/<stem>.wav``; extras ``firearm_id`` (``fid1`` … ``fid7``), ``shot`` (0 … 21), ``source_file`` (the raw
recording the clip is cut from) and ``source_start`` (its first sample in that recording:
``micoffsets[m] - 48000 + onset - 6000``, from ``hear_split.SHOT_ONSETS``); ``smoke`` = the smoke run's rows
(``yavih.freeze.smoke_marks``: the first clip of each microphone in each fold, 28 rows). No exclusion, no train
draw: every clip of the six other folds trains each fold's probe.

Outputs, byte-identical on re-run: ``manifest.csv.gz`` (gzip ``mtime=0``, no file name), ``classes.csv``, and the
``manifest.upstream`` block printed as JSON on stdout (paste into ``benchmark.yaml``; ``tests/test_folder.py``
re-checks it).

Usage::

    yavih bench prepare gunshot_triangulation 01     # the raw recordings and HEAR's archive (0.76 GB)
    yavih bench prepare gunshot_triangulation 02     # cut the 88 clips (checked against HEAR's, sample for sample)
    python "$(yavih bench path gunshot_triangulation)/make_manifest.py" --media-root "$(yavih config get gunshot_triangulation.media_root)"
    python "$(yavih bench path gunshot_triangulation)/make_manifest.py" --check     # re-derive, compare, write nothing
    python "$(yavih bench path gunshot_triangulation)/make_manifest.py" --no-media \\
        --metadata hear2021-gunshot_triangulation-v1.0-full-48000.tar.gz --check

``--media-root`` defaults to the configured ``[data.gunshot_triangulation] media_root``
(``YAVIH_DATA__GUNSHOT_TRIANGULATION__MEDIA_ROOT``). ``--no-media`` re-freezes from ``--metadata`` alone, reading
no clip. ``--check`` exits 1 when the re-derived ``manifest.csv.gz`` or ``classes.csv`` differs from the committed
files. Writing rewrites the folder, so run it in a git checkout of https://github.com/Bizilizi/yavih installed with
``pip install -e``.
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
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from yavih import config
from yavih.freeze import csv_bytes, gzip_bytes, smoke_marks, write_if_changed

HERE = Path(__file__).resolve().parent

TOTAL_UPSTREAM = 88             # 22 shots x 4 microphones
FOLDS = ("fold00", "fold01", "fold02", "fold03", "fold04", "fold05", "fold06")
CLASSES = ("mic1", "mic2", "mic3", "mic4")
SAMPLE_RATE = 48000
N_SAMPLES = 72000               # 1.5 s, HEAR's sample_duration

HEAR_ARCHIVE_NAME = "hear2021-gunshot_triangulation-v1.0-full-48000.tar.gz"
HEAR_ARCHIVE_URL = f"https://zenodo.org/records/6332517/files/{HEAR_ARCHIVE_NAME}"
HEAR_ARCHIVE_MD5 = "44da3ab63bd0eb24fcbb93fe70495c12"     # Zenodo's listing (record 6332517, version 2021.3)
HEAR_ARCHIVE_SHA256 = "b0f20608b398c3d4d3e14329b5a453bc838909888eac131ecd170deba505b651"
HEAR_ARCHIVE_BYTES = 8065368
HEAR_TASK_DIR = "gunshot_triangulation-v1.0-full"         # hear-preprocess FinalCombine: tasks/<task>-<version>-<mode>/
HEAR_TASK_FILES = (*(f"{f}.json" for f in FOLDS), "labelvocabulary.csv", "task_metadata.json")
HEAR_TASK_SHA256 = {
    "fold00.json": "d5969288166d27bd41e337b83691bae720a916d69d81fbe583d7de725e22ec9c",
    "fold01.json": "8f88dea36e3726d6b1c8644ca517c26bc1f0f0e44a3331226ae8e780de557e37",
    "fold02.json": "13751b30b66aaf4548d140e2135ad6c98ec6412053b8c54c2f18de5e86c99302",
    "fold03.json": "6a236b1773fe9456a5cbd86eb3ebcd2a0cc4edd60f1039f68f1bcfd3e6d21127",
    "fold04.json": "08752ff353e8b7e911c712487b411c70f4038328345a8c913c526a6ac50a1f92",
    "fold05.json": "b90e46bf84c9b1e1e06bfb86862eee648ea37874b2864359761b1be1ad2c7a7e",
    "fold06.json": "3f9c60dc5f19f76d18b7776fcaf0fbab8396de13b8ca192b9abaf832b1204e45",
    "labelvocabulary.csv": "7aafea9b06ca0cd20d23c6d7f655ce676f8bfab9428ba31328138740cd363a1c",
    "task_metadata.json": "bf1d50a9e17c795a8c26dc4983e6c5ad6a4e5c58292807610478f44c58d25a0f",
}
UPSTREAM_SOURCE = f"Zenodo 6332517 {HEAR_ARCHIVE_NAME} (md5 {HEAR_ARCHIVE_MD5}): HEAR's fold files"
# the four raw recordings of Zenodo 3997406 (read by prepare/02_segment.py, which cuts the clips; not by the freeze)
RAW_SHA256 = {
    "mic1raw.wav": "ae1b102e15d074d4644dbee35a8529060a9ea906fdd0f985bc11eb4473e2f265",
    "mic2raw16b.wav": "04c7d0e6a78cea9e8930582bb677bb3f9f2e1096dbfbca0dd747b89e8424e723",
    "mic3raw.wav": "e20e3610972ea17bdd555e10ce5602ccd61c0b8f290c8e6eb24fb0622f8d718e",
    "mic4raw.wav": "3ed11574a456958d8f25afdf317abe7b81006fee416f3a47b06b75d679ae087b",
}

MANIFEST_COLUMNS = ["clip_id", "labels", "split", "rel_path", "firearm_id", "shot", "source_file", "source_start", "smoke"]
CLASSES_COLUMNS = ["index", "name"]


def _sibling(name: str):
    path = HERE / name
    spec = importlib.util.spec_from_file_location(f"gunshot_triangulation_make_manifest_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hear_split = _sibling("hear_split.py")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_hear_task(path: Path) -> dict[str, bytes]:
    """The task files of HEAR's archive (``.tar.gz``, sha256 pinned; streamed, the task files come first) or of an
    extracted copy (the task directory or any directory above it; each file's sha256 pinned)."""
    found: dict[str, bytes] = {}
    if path.is_dir():
        task_dir = path if (path / "fold00.json").is_file() else None
        if task_dir is None:
            hits = sorted(path.glob(f"**/{HEAR_TASK_DIR}"))
            if len(hits) != 1:
                raise SystemExit(f"{path}: expected one {HEAR_TASK_DIR}/ directory below it, found {len(hits)}")
            task_dir = hits[0]
        for name in HEAR_TASK_FILES:
            if (task_dir / name).is_file():
                found[name] = (task_dir / name).read_bytes()
    else:
        digest = sha256_file(path)
        if digest != HEAR_ARCHIVE_SHA256:
            raise SystemExit(f"{path} has sha256 {digest}, expected {HEAR_ARCHIVE_SHA256} ({HEAR_ARCHIVE_NAME}, Zenodo 6332517)")
        with tarfile.open(path, mode="r|gz") as tar:
            for member in tar:
                p = Path(member.name)
                if member.isfile() and p.parent.name == HEAR_TASK_DIR and p.name in HEAR_TASK_FILES:
                    found[p.name] = tar.extractfile(member).read()
                    if len(found) == len(HEAR_TASK_FILES):
                        break
    missing = [n for n in HEAR_TASK_FILES if n not in found]
    if missing:
        raise SystemExit(f"{path}: no {', '.join(missing)} in {HEAR_TASK_DIR}/ (is this HEAR's gunshot_triangulation task?)")
    for name, data in found.items():
        sha = hashlib.sha256(data).hexdigest()
        if sha != HEAR_TASK_SHA256[name]:
            raise SystemExit(f"{path}: {name} has sha256 {sha}, pinned {HEAR_TASK_SHA256[name]}")
    return found


def hear_folds(files: dict[str, bytes]) -> dict[str, tuple[str, str]]:
    """``{stem: (fold, label)}`` from HEAR's fold files (``{"<stem>.wav": [label]}``); a stem twice is refused."""
    out: dict[str, tuple[str, str]] = {}
    for fold in FOLDS:
        for filename, labels in json.loads(files[f"{fold}.json"]).items():
            stem = hear_split.relpath_to_unique_filestem(filename)
            if stem in out:
                raise SystemExit(f"{stem} is in {out[stem][0]} and {fold}")
            if len(labels) != 1:
                raise SystemExit(f"{filename}: {labels}, a multiclass task has one label per clip")
            out[stem] = (fold, str(labels[0]))
    return out


def wav_facts(path: Path) -> tuple[int, int, int, str]:
    import soundfile as sf

    i = sf.info(str(path))
    return i.frames, i.samplerate, i.channels, i.subtype


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--media-root", type=Path, default=None, help="the staged copy (raw/, hear/, clips/); default the configured [data.gunshot_triangulation] media_root")
    p.add_argument("--metadata", type=Path, default=None, help=f"HEAR's archive {HEAR_ARCHIVE_NAME} or an extracted copy (default: <media-root>/hear/{HEAR_ARCHIVE_NAME})")
    p.add_argument("--no-media", action="store_true", help="read no clip: no presence or header checks")
    p.add_argument("--out", type=Path, default=HERE, help="benchmark folder to write (default: this folder)")
    p.add_argument("--check", action="store_true", help="re-derive and compare against the committed manifest.csv.gz and classes.csv; write nothing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    log = lambda m: print(f"[make_manifest gunshot_triangulation] {m}", file=sys.stderr)  # noqa: E731
    if args.no_media and args.metadata is None:
        raise SystemExit(f"--no-media needs --metadata (HEAR's archive {HEAR_ARCHIVE_NAME})")
    media_root = None
    if not args.no_media:
        try:
            media_root = config.folder_root(HERE, "media_root", args.media_root)
        except config.ConfigError as e:
            raise SystemExit(f"pass --media-root or configure the staged Gunshot Triangulation copy: {e}") from None
    archive = args.metadata or (media_root / "hear" / HEAR_ARCHIVE_NAME)
    if not archive.exists():
        raise SystemExit(f"{archive} not found: the manifest is frozen from HEAR's fold files (yavih bench prepare gunshot_triangulation 01)")

    # 1-3. HEAR's fold files, against the copied hear-preprocess derivation.
    files = read_hear_task(archive)
    hear = hear_folds(files)
    stems = hear_split.clip_stems()
    if sorted(hear) != sorted(stems):
        extra, missing = sorted(set(hear) - set(stems)), sorted(set(stems) - set(hear))
        raise SystemExit(f"HEAR's fold files do not list the 88 stems: extra {extra[:5]}, missing {missing[:5]}")
    derived = hear_split.derive(stems)
    for r in derived:
        fold, label = hear[r["stem"]]
        if (fold, label) != (r["fold"], r["label"]):
            raise SystemExit(f"{r['stem']}: HEAR's fold files say {fold} / {label}, hear_split derives {r['fold']} / {r['label']}")
    fold_counts = Counter(r["fold"] for r in derived)
    fold_firearms = defaultdict(set)
    fold_mics: dict[str, Counter] = defaultdict(Counter)
    for r in derived:
        fold_firearms[r["fold"]].add(r["firearm_id"])
        fold_mics[r["fold"]][r["label"]] += 1
    if sorted(fold_counts) != list(FOLDS) or any(len(v) != 1 for v in fold_firearms.values()):
        raise SystemExit(f"folds {dict(fold_counts)}: expected seven folds of one firearm each")
    if any(sorted(c) != list(CLASSES) or len(set(c.values())) != 1 for c in fold_mics.values()):
        raise SystemExit("a fold does not hold every microphone equally often")
    meta = json.loads(files["task_metadata.json"])
    want = {"task_name": "gunshot_triangulation", "version": "v1.0", "split_mode": "new_split_kfold", "nfolds": 7,
            "embedding_type": "scene", "prediction_type": "multiclass", "sample_duration": 1.5}
    if any(meta.get(k) != v for k, v in want.items()):
        raise SystemExit(f"task_metadata.json {{{', '.join(f'{k}: {meta.get(k)!r}' for k in want)}}} differs from {want}")
    for k in ("task_name", "version", "split_mode", "nfolds", "sample_duration"):
        if hear_split.generic_task_config[k] != meta[k]:
            raise SystemExit(f"hear_split.generic_task_config[{k!r}] differs from HEAR's task_metadata.json")

    # 4. classes = HEAR's label vocabulary.
    vocab = [(r["idx"], r["label"]) for r in csv.DictReader(io.StringIO(files["labelvocabulary.csv"].decode("utf-8")))]
    if vocab != [(str(i), c) for i, c in enumerate(CLASSES)]:
        raise SystemExit(f"labelvocabulary.csv {vocab}, expected {list(CLASSES)} at 0..3")
    log(f"{archive.name}: 88 clips in HEAR's seven folds ({dict(sorted(fold_counts.items()))}), equal to hear_split's derivation")

    # media: presence and header facts of the clips 02_segment.py cut.
    if args.no_media:
        log("--no-media: no clip read; presence assumed (staged == listed)")
    else:
        paths = [media_root / "clips" / f"{s}.wav" for s in stems]
        absent = [str(p) for p in paths if not p.is_file()]
        if absent:
            raise SystemExit(f"{len(absent)} clips missing under {media_root / 'clips'} (e.g. {absent[:3]}): run `yavih bench prepare gunshot_triangulation 02`")
        facts = Counter(wav_facts(p) for p in paths)
        if set(facts) != {(N_SAMPLES, SAMPLE_RATE, 1, "PCM_16")}:
            raise SystemExit(f"clip headers {dict(facts)}: every clip must be 72 000 samples of 48 kHz mono PCM_16")
        log(f"clips: {dict(facts)} (frames, rate, channels, subtype)")

    # 5. manifest.csv.gz + classes.csv.
    smoke = smoke_marks([r["fold"] for r in derived], [[r["label"]] for r in derived])
    rows_out = []
    for r, mark in zip(derived, smoke, strict=True):
        mic = int(r["label"][3:]) - 1
        rows_out.append([r["stem"], r["label"], r["fold"], f"clips/{r['stem']}.wav", r["firearm_id"], r["shot"],
                         f"{hear_split.recordings_names[mic]}.wav", str(hear_split.clip_start(r["stem"])), mark])
    manifest_data = csv_bytes(MANIFEST_COLUMNS, rows_out)
    classes_data = csv_bytes(CLASSES_COLUMNS, [[str(i), name] for i, name in enumerate(CLASSES)])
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

    # 6. the manifest.upstream block (paste into benchmark.yaml).
    report = {
        "manifest": {"sha256": manifest_sha, "classes_sha256": classes_sha, "rows": len(rows_out)},
        "upstream": {
            "source": UPSTREAM_SOURCE,
            "sha256": HEAR_ARCHIVE_SHA256,
            "rows": TOTAL_UPSTREAM,
            "upstream_files": {
                f"zenodo/6332517/{HEAR_ARCHIVE_NAME}": HEAR_ARCHIVE_SHA256,
                **{f"hear2021/{HEAR_TASK_DIR}/{n}": s for n, s in HEAR_TASK_SHA256.items()},
                **{f"zenodo/3997406/{n}": s for n, s in RAW_SHA256.items()},
            },
            "curation": {
                "total_upstream": TOTAL_UPSTREAM,
                "per_split": {f: {"listed": fold_counts[f], "staged": fold_counts[f], "missing": 0} for f in FOLDS},
                "excluded": {},
                "short_clips": 0,
                "leakage_audit": {
                    "against": "firearms and shots across HEAR's 7 folds (split key: the firearm): each firearm, and so each "
                               "shot heard by the four microphones, in one fold only",
                    "excluded": 0,
                },
            },
        },
        "derived": {
            "fold_firearm": {f: sorted(fold_firearms[f])[0] for f in FOLDS},
            "fold_mic_counts": {f: dict(sorted(fold_mics[f].items())) for f in FOLDS},
            "smoke_rows": {f: sum(1 for r, m in zip(derived, smoke, strict=True) if m and r["fold"] == f) for f in FOLDS},
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
