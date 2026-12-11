#!/usr/bin/env python
"""Freeze the yavih ``voxlingua107`` manifest: HEAR 2021's ``vox_lingua_top10`` task in its five folds.

Protocol source: HEAR 2021's secret task ``vox_lingua_top10`` (hear-preprocess @ ``610d864``, v2021.1.1,
``hearpreprocess/secrettasks/hearsecrettasks/vox_lingua_top10.py``: input VoxLingua107's development set
``dev.zip`` only, md5 ``07fbd4732c97f28c10ec8dcfed4f600e``; label = the wav's parent folder; the 10 most frequent
labels kept; ``split_mode: new_split_kfold``, ``nfolds: 5``; multiclass, primary score ``top1_acc``). The folds are
re-derived here from the member names of ``dev.zip`` with the copied code of ``hear_split.py``:

1. every wav of ``dev.zip`` (1 609 clips, 33 languages), labelled with its folder;
2. the ten most frequent languages (``select_top_k_categories``): ar, fa, fr, hy, nl, sv (100 clips each), da (99),
   lv (95), fi (93), et (85): 972 clips; the eleventh, de (82), is out, so no tie at the cut;
3. HEAR's ``split_k_folds`` over the file stems (sorted, shuffled with ``random.Random("split_k_folds")``,
   ``np.array_split`` into ``fold00`` … ``fold04``: 195 / 195 / 194 / 194 / 194; the first seed already puts all ten
   languages in every fold).

HEAR publishes the built task (``hear2021-vox_lingua_top10-hear2021-full-48000.tar.gz``, 856 802 450 B, md5
``7fdbe75cbae48f30374c9186a3b841cf``, Zenodo record 6332517), and ``--hear-archive`` compares the manifest with its
fold files clip by clip: run on 2026-12-08 on the md5-checked archive, all 972 clips are in HEAR's fold with HEAR's
label, none missing or extra. ``dev.zip`` as served by the dataset page today (last modified 2023-03-30) has HEAR's
md5, so it is the very file HEAR built the task from.

Inputs (read-only): the member list of ``dev.zip`` (the dataset page
https://cs.taltech.ee/staff/tanel.alumae/data/voxlingua107/dev.zip, 444 130 458 B, sha256 ``54c352d2…``), read
from the archive itself (``<media_root>/dev.zip``, or ``--metadata dev.zip``) or from a list of its member names in
archive order (``--metadata names.txt``, as ``unzip -Z1 dev.zip`` prints it; sha256 of that text ``c8061d39…``);
unless ``--no-media``, the 972 extracted wavs ``<media_root>/dev/<language>/<stem>.wav`` (presence and the header
facts: 16 kHz mono PCM_16).

Rows, in archive order (the archive is sorted by path): ``clip_id`` = the file stem (HEAR's ``unique_filestem``, the
key of its fold files: ``<YouTube id>__U__S<n>---<start>-<end>``); ``labels`` = the language code; ``split`` = the
HEAR fold; ``rel_path`` = ``dev/<language>/<stem>.wav``; extra ``video_id`` (the source YouTube video: HEAR's folds
are drawn over files, so a video's clips can sit in several folds; the leakage audit counts them); ``smoke`` = the
rows of the smoke run (``yavih.freeze.smoke_marks``: in each fold, the first clip of each language in manifest
order until four rows are marked, so four languages per fold; where none of those four is longer than HEAR's 18.64 s,
also the fold's first clip that is, so that a clip fills the padded input: 4 or 5 rows per fold). ``classes.csv`` = the ten codes sorted, HEAR's
``labelvocabulary.csv`` order. No train draw: every row of the four other folds trains each fold's probe.

Outputs, byte-identical on re-run: ``manifest.csv.gz`` (gzip ``mtime=0``, no file name), ``classes.csv``, and the
``manifest.upstream`` block printed as JSON on stdout (paste into ``benchmark.yaml``; ``tests/test_folder.py``
re-checks the sums).

Usage::

    yavih bench prepare voxlingua107 01        # download dev.zip and extract the 972 wavs
    python "$(yavih bench path voxlingua107)/make_manifest.py" --media-root "$(yavih config get voxlingua107.media_root)"
    python "$(yavih bench path voxlingua107)/make_manifest.py" --check     # re-derive, compare, write nothing
    unzip -Z1 dev.zip > names.txt
    python "$(yavih bench path voxlingua107)/make_manifest.py" --no-media --metadata names.txt --check

Cross-check against HEAR's task (writes nothing; needs neither media nor dev.zip)::

    curl -L -o hear2021-vox_lingua_top10-hear2021-full-48000.tar.gz \\
        "https://zenodo.org/records/6332517/files/hear2021-vox_lingua_top10-hear2021-full-48000.tar.gz?download=1"
    python "$(yavih bench path voxlingua107)/make_manifest.py" --hear-archive hear2021-vox_lingua_top10-hear2021-full-48000.tar.gz

It reads ``tasks/vox_lingua_top10-hear2021-full/fold00.json`` … ``fold04.json`` (``{"<stem>.wav": [label]}``),
``labelvocabulary.csv`` and ``task_metadata.json`` from the archive (streamed, nothing extracted; an extracted copy
works too), checks the archive's md5 against Zenodo's listing (and, for that file, the pinned sha256 of the archive
and of each task file, ``HEAR_TASK_SHA256``), and exits 0 only when every one of the 972 clips of the committed
manifest is in HEAR's fold ``split`` with HEAR's label ``labels``, with no file missing or extra. Should the folds
ever disagree, HEAR's published fold files are the protocol: freeze the manifest from them instead. The folder test
``test_hear_archive_staged`` runs the same check when the archive is at ``<media_root>/hear/`` or
``$YAVIH_VOXLINGUA107_HEAR_ARCHIVE``.

``--media-root`` defaults to the configured ``[data.voxlingua107] media_root``
(``YAVIH_DATA__VOXLINGUA107__MEDIA_ROOT``). ``--no-media`` re-freezes from ``--metadata`` alone (no wav read).
``--check`` exits 1 when the re-derived ``manifest.csv.gz`` or ``classes.csv`` differs from the committed files.
Writing rewrites the folder, so run it in a git checkout of https://github.com/Bizilizi/yavih installed with
``pip install -e``; ``yavih bench prepare voxlingua107 03`` runs the full re-freeze with ``bench verify``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from yavih import config
from yavih.freeze import csv_bytes, gzip_bytes, smoke_marks, write_if_changed

HERE = Path(__file__).resolve().parent

TOTAL_UPSTREAM = 1609           # wavs in dev.zip (33 languages)
LISTED = 972                    # the ten most frequent languages
NUM_CLASSES = 10
FOLDS = ("fold00", "fold01", "fold02", "fold03", "fold04")
FOLD_SIZES = {"fold00": 195, "fold01": 195, "fold02": 194, "fold03": 194, "fold04": 194}
SAMPLE_RATE = 16000
HEAR_SAMPLE_SECONDS = 18.64     # HEAR's trim/pad length (a bridge default here, not applied to the media)
SMOKE_PER_FOLD = 4              # smoke rows per fold: the first clip of each language until four are marked, plus the
                                # fold's first clip longer than 18.64 s where none of the four is (4 or 5 rows per fold)

DEV_ZIP_URL = "https://cs.taltech.ee/staff/tanel.alumae/data/voxlingua107/dev.zip"
DEV_ZIP_BYTES = 444130458
DEV_ZIP_MD5 = "07fbd4732c97f28c10ec8dcfed4f600e"      # hear-preprocess vox_lingua_top10.py download_urls
DEV_ZIP_SHA256 = "54c352d2ecbcbc03a4bb24151750a287573a5c2738636387a2240700bb89d2d2"
# sha256 of the member names in archive order, one per line ("\n" after each): what `unzip -Z1 dev.zip` prints
MEMBERS_SHA256 = "c8061d397c8c0df2211c6bc1135cd8bc0ab0c9216a67377a0a581be571a92de9"
UPSTREAM_SOURCE = "VoxLingua107 dev.zip (cs.taltech.ee/staff/tanel.alumae/data/voxlingua107/dev.zip, HEAR's md5 07fbd473…): its member list"
EXCLUDED_REASON = "language not among the 10 most frequent of the dev set (HEAR's select_top_k_categories)"

# HEAR's published task (``--hear-archive``): Zenodo record 6332517 (version 2021.3) lists this file at
# 856 802 450 B with this md5.
HEAR_ARCHIVE_NAME = "hear2021-vox_lingua_top10-hear2021-full-48000.tar.gz"
HEAR_ARCHIVE_MD5 = "7fdbe75cbae48f30374c9186a3b841cf"
HEAR_ARCHIVE_BYTES = 856802450
HEAR_ARCHIVE_URL = f"https://zenodo.org/records/6332517/files/{HEAR_ARCHIVE_NAME}"
HEAR_ARCHIVE_SHA256 = "8bcdd670b5153192de9c00e4fba781b86959d858691c6ca6f65c72297a05a5c9"
HEAR_TASK_DIR = "vox_lingua_top10-hear2021-full"     # hear-preprocess FinalCombine: tasks/<task>-<version>-<mode>/
HEAR_TASK_FILES = (*(f"{f}.json" for f in FOLDS), "labelvocabulary.csv", "task_metadata.json")
# sha256 of the task files inside that archive (read 2026-12-08; they agree with the manifest, 972 of 972 clips)
HEAR_TASK_SHA256 = {
    "fold00.json": "2b7661e0305c026200368fedc0e3b672605e1a16643bb6f65d4d481bc5efab7d",
    "fold01.json": "bef795757cce60cdd83da18dfeaac24f485874b3d16216b40a12fc320dd72f54",
    "fold02.json": "4f2c9330766f8a161e5971e5c4b0c218c46a7c21a0b6c7698fca724588df37ae",
    "fold03.json": "96be3d8e59545c43d450e5f44ee5496ebb0d72f1893f0bb0ce3527830c68f8d6",
    "fold04.json": "e23b064a430793a9595e0511dac68a911483c9551336140a67d5e866901732cf",
    "labelvocabulary.csv": "25ccbd62c47586cd886b6021f6dd947d1fc46fc87bb4968c230fdfc48ec5a53c",
    "task_metadata.json": "551b979cf0fd67e19795a79da6f7c9d1ef2837268e2be096e1a2241fa751cf96",
}
# manifest.upstream.upstream_files entries of the cross-check (read by --hear-archive, not by the freeze)
HEAR_UPSTREAM_FILES = {f"zenodo/6332517/{HEAR_ARCHIVE_NAME}": HEAR_ARCHIVE_SHA256,
                       **{f"hear2021/{HEAR_TASK_DIR}/{n}": s for n, s in HEAR_TASK_SHA256.items()}}

MANIFEST_COLUMNS = ["clip_id", "labels", "split", "rel_path", "video_id", "smoke"]
CLASSES_COLUMNS = ["index", "name"]


def _sibling(name: str):
    path = HERE / name
    spec = importlib.util.spec_from_file_location(f"voxlingua107_make_manifest_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hear_split = _sibling("hear_split.py")


def sha256_file(path: Path) -> tuple[str, str]:
    """``(sha256, md5)`` of a file."""
    h, m = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
            m.update(chunk)
    return h.hexdigest(), m.hexdigest()


def members_digest(names: list[str]) -> str:
    return hashlib.sha256("".join(f"{n}\n" for n in names).encode("utf-8")).hexdigest()


def read_members(path: Path, log) -> list[str]:
    """The member names of ``dev.zip`` in archive order, from the archive (its sha256 checked) or from a list of
    them (its digest checked)."""
    if not path.is_file():
        raise SystemExit(f"{path} not found: the manifest is derived from the member list of dev.zip ({DEV_ZIP_URL})")
    if zipfile.is_zipfile(path):
        sha, md5 = sha256_file(path)
        if sha != DEV_ZIP_SHA256:
            raise SystemExit(f"{path} has sha256 {sha} (md5 {md5}), expected {DEV_ZIP_SHA256} (md5 {DEV_ZIP_MD5}, HEAR's)")
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
        log(f"{path.name}: sha256 {sha[:16]}…, md5 {md5} (HEAR's), {len(names)} members")
    else:
        names = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
        log(f"{path.name}: a list of {len(names)} member names")
    digest = members_digest(names)
    if digest != MEMBERS_SHA256:
        raise SystemExit(f"{path}: the member list has sha256 {digest}, expected {MEMBERS_SHA256} (dev.zip, md5 {DEV_ZIP_MD5})")
    return names


def stem_seconds(stem: str) -> float:
    """A clip's length in seconds, from its file stem ``<YouTube id>__U__S<n>---<start>-<end>``."""
    start, end = stem.rsplit("---", 1)[1].split("-")
    return round(float(end) - float(start), 3)


def wav_facts(path: str) -> tuple[int, int, int, str, str]:
    """``(frames, sample_rate, channels, subtype, format)`` of one wav (header only)."""
    import soundfile as sf

    i = sf.info(path)
    return i.frames, i.samplerate, i.channels, i.subtype, i.format


def read_hear_task(path: Path) -> tuple[dict[str, bytes], dict | None]:
    """The fold files of HEAR's published task, from its ``.tar.gz`` (streamed, nothing extracted; the fold files
    precede the audio) or an extracted copy (the task directory or any directory above it). Returns
    ``({file name: bytes}, {"bytes", "md5", "sha256"} of the archive, or None for a directory)``."""
    import tarfile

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
        digests = None
    else:
        sha, md5 = sha256_file(path)
        digests = {"bytes": path.stat().st_size, "md5": md5, "sha256": sha}
        with tarfile.open(path, mode="r|gz") as tar:
            for member in tar:
                p = Path(member.name)
                if member.isfile() and p.parent.name == HEAR_TASK_DIR and p.name in HEAR_TASK_FILES:
                    found[p.name] = tar.extractfile(member).read()
                    if len(found) == len(HEAR_TASK_FILES):
                        break
    missing = [n for n in HEAR_TASK_FILES[:len(FOLDS)] if n not in found]
    if missing:
        raise SystemExit(f"{path}: no {', '.join(missing)} in {HEAR_TASK_DIR}/ (is this HEAR's vox_lingua_top10 task?)")
    return found, digests


def compare_hear_folds(rows: list[dict[str, str]], hear: dict[str, dict[str, list[str]]]) -> dict:
    """Compare the manifest's ``clip_id`` (HEAR's file stem) -> (``split``, ``labels``) with HEAR's fold files
    (``{fold: {"<stem>.wav": [label]}}``): every clip must sit in the same fold with the same label."""
    hear_of: dict[str, tuple[str, str]] = {}
    duplicated = []
    for fold, entries in hear.items():
        for filename, labels in entries.items():
            stem = filename[:-4] if filename.endswith(".wav") else filename
            if stem in hear_of:
                duplicated.append(stem)
            hear_of[stem] = (fold, ";".join(labels))
    ours = {r["clip_id"]: (r["split"], r["labels"]) for r in rows}
    fold_mismatch = sorted((c, s, hear_of[c][0]) for c, (s, _) in ours.items() if c in hear_of and hear_of[c][0] != s)
    label_mismatch = sorted((c, lab, hear_of[c][1]) for c, (_, lab) in ours.items() if c in hear_of and hear_of[c][1] != lab)
    missing = sorted(c for c in ours if c not in hear_of)
    extra = sorted(c for c in hear_of if c not in ours)
    ok = not (fold_mismatch or label_mismatch or missing or extra or duplicated)
    return {
        "ok": ok,
        "manifest_rows": len(ours),
        "hear_files": len(hear_of),
        "hear_per_fold": {f: len(v) for f, v in sorted(hear.items())},
        "same_fold_and_label": sum(1 for c, v in ours.items() if hear_of.get(c) == v),
        "fold_mismatch": len(fold_mismatch),
        "label_mismatch": len(label_mismatch),
        "missing_from_hear": len(missing),
        "extra_in_hear": len(extra),
        "duplicated_in_hear": len(duplicated),
        "examples": {"fold_mismatch": fold_mismatch[:5], "label_mismatch": label_mismatch[:5],
                     "missing_from_hear": missing[:5], "extra_in_hear": extra[:5]},
    }


def check_hear_archive(path: Path, manifest_path: Path, log) -> int:
    """``--hear-archive``: the committed manifest against HEAR's published fold files; 0 when all 972 agree."""
    import csv
    import io

    files, digests = read_hear_task(path)
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(manifest_path.read_bytes()).decode("utf-8"))))
    hear = {f: json.loads(files[f"{f}.json"]) for f in FOLDS}
    result = compare_hear_folds(rows, hear)
    problems = []
    if digests is not None and path.name == HEAR_ARCHIVE_NAME and (digests["md5"], digests["bytes"]) != (HEAR_ARCHIVE_MD5, HEAR_ARCHIVE_BYTES):
        problems.append(f"{path.name} has md5 {digests['md5']} / {digests['bytes']} B, Zenodo lists "
                        f"{HEAR_ARCHIVE_MD5} / {HEAR_ARCHIVE_BYTES} B (record 6332517)")
    if "labelvocabulary.csv" in files:
        vocab = {r["label"] for r in csv.DictReader(io.StringIO(files["labelvocabulary.csv"].decode("utf-8")))}
        result["labelvocabulary"] = sorted(vocab)
        if vocab != {r["labels"] for r in rows}:
            problems.append(f"labelvocabulary.csv {sorted(vocab)} differs from the manifest's labels")
    if "task_metadata.json" in files:
        meta = json.loads(files["task_metadata.json"])
        result["task_metadata"] = {k: meta.get(k) for k in ("task_name", "version", "mode", "split_mode", "nfolds",
                                                             "embedding_type", "prediction_type", "sample_duration")}
    file_sha = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}
    if digests is not None and path.name == HEAR_ARCHIVE_NAME:
        if digests["sha256"] != HEAR_ARCHIVE_SHA256:
            problems.append(f"{path.name} has sha256 {digests['sha256']}, pinned {HEAR_ARCHIVE_SHA256}")
        problems += [f"{name} has sha256 {sha}, pinned {HEAR_TASK_SHA256[name]}"
                     for name, sha in file_sha.items() if HEAR_TASK_SHA256.get(name) not in (None, sha)]
    pin = {f"hear2021/{HEAR_TASK_DIR}/{name}": sha for name, sha in file_sha.items()}
    if digests is not None:
        pin = {f"zenodo/6332517/{path.name}": digests["sha256"], **pin}
    report = {"hear_archive": path.name, "archive": digests, "files_sha256": file_sha, "cross_check": result,
              "problems": problems, "upstream_files_to_pin": pin}
    print(json.dumps(report, indent=2))
    ok = result["ok"] and not problems
    log(f"--hear-archive: {result['same_fold_and_label']} of {result['manifest_rows']} clips in HEAR's fold with HEAR's label; "
        f"{result['fold_mismatch']} fold / {result['label_mismatch']} label mismatches, {result['missing_from_hear']} missing, "
        f"{result['extra_in_hear']} extra; {'agree' if ok else 'DISAGREE'}")
    return 0 if ok else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--media-root", type=Path, default=None,
                   help="the staged copy (dev.zip, dev/<language>/*.wav); default the configured [data.voxlingua107] media_root")
    p.add_argument("--metadata", type=Path, default=None,
                   help="dev.zip, or a list of its member names in archive order (unzip -Z1 dev.zip); default <media-root>/dev.zip")
    p.add_argument("--no-media", action="store_true", help="read no wav: no presence or header checks")
    p.add_argument("--out", type=Path, default=HERE, help="benchmark folder to write (default: this folder)")
    p.add_argument("--check", action="store_true", help="re-derive and compare against the committed manifest.csv.gz and classes.csv; write nothing")
    p.add_argument("--workers", type=int, default=4, help="threads reading wav headers")
    p.add_argument("--hear-archive", type=Path, default=None,
                   help=f"cross-check only: compare the committed manifest.csv.gz with HEAR's published fold files ({HEAR_ARCHIVE_NAME}, or an extracted copy); writes nothing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    log = lambda m: print(f"[make_manifest voxlingua107] {m}", file=sys.stderr)  # noqa: E731
    if args.hear_archive is not None:
        return check_hear_archive(args.hear_archive, HERE / "manifest.csv.gz", log)
    if args.no_media and args.metadata is None:
        raise SystemExit("--no-media needs --metadata (dev.zip, or the list of its member names)")
    media_root = None
    if not args.no_media:
        try:
            media_root = config.folder_root(HERE, "media_root", args.media_root)
        except config.ConfigError as e:
            raise SystemExit(f"pass --media-root or configure the VoxLingua107 staging directory: {e}") from None
    meta_path = args.metadata or (media_root / "dev.zip")

    # 1-3. dev.zip's member list -> HEAR's top-10 rows and their folds.
    names = read_members(meta_path, log)
    wavs = [n for n in names if n.endswith(".wav")]
    if len(names) != TOTAL_UPSTREAM or len(wavs) != TOTAL_UPSTREAM:
        raise SystemExit(f"{len(names)} members ({len(wavs)} wavs), expected {TOTAL_UPSTREAM} wavs")
    lang_counts = Counter(hear_split.label_of(n) for n in wavs)
    derived = hear_split.derive(wavs)
    fold_counts = Counter(r["fold"] for r in derived)
    if len(derived) != LISTED or dict(fold_counts) != FOLD_SIZES:
        raise SystemExit(f"{len(derived)} rows in folds {dict(fold_counts)}, expected {LISTED} in {FOLD_SIZES}")
    classes = sorted({r["label"] for r in derived})
    if len(classes) != NUM_CLASSES:
        raise SystemExit(f"{len(classes)} labels, expected {NUM_CLASSES}")
    if any({r["label"] for r in derived if r["fold"] == f} != set(classes) for f in FOLDS):
        raise SystemExit("a fold misses a language")
    ranked = sorted(lang_counts.items(), key=lambda kv: -kv[1])
    log(f"{len(wavs)} wavs, {len(lang_counts)} languages; kept {classes} ({len(derived)} clips); "
        f"cut between {ranked[NUM_CLASSES - 1]} and {ranked[NUM_CLASSES]}; folds {dict(sorted(fold_counts.items()))}")

    # the source videos across folds (the leakage audit: HEAR's folds are drawn over files)
    video_folds: dict[str, set] = defaultdict(set)
    for r in derived:
        video_folds[r["stem"].split("__U__")[0]].add(r["fold"])
    videos_multi = sum(1 for v in video_folds.values() if len(v) > 1)
    log(f"{len(video_folds)} source videos, {videos_multi} with clips in more than one fold")

    # media: presence and header facts of the 972 wavs
    pcm_bytes = 0
    longest = shortest = None
    over = 0
    if args.no_media:
        log("--no-media: presence assumed (staged == listed), no header read")
    else:
        paths = [media_root / "dev" / r["relpath"] for r in derived]
        absent = [str(p) for p in paths if not p.is_file()]
        if absent:
            raise SystemExit(f"{len(absent)} wavs missing (e.g. {absent[:2]}): run `yavih bench prepare voxlingua107 01`")
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            facts = list(pool.map(wav_facts, [str(p) for p in paths]))
        headers = Counter((rate, ch, sub, fmt) for _, rate, ch, sub, fmt in facts)
        if set(headers) != {(SAMPLE_RATE, 1, "PCM_16", "WAV")}:
            raise SystemExit(f"wav headers {dict(headers)}: every VoxLingua107 dev wav must be 16 kHz mono PCM_16")
        frames = [f[0] for f in facts]
        longest, shortest = max(frames) / SAMPLE_RATE, min(frames) / SAMPLE_RATE
        over = sum(1 for n in frames if n > HEAR_SAMPLE_SECONDS * SAMPLE_RATE)
        pcm_bytes = sum(p.stat().st_size for p in paths)
        log(f"wavs: {dict(headers)}; {shortest:.3f} to {longest:.3f} s; {over} longer than {HEAR_SAMPLE_SECONDS} s; {pcm_bytes} B")

    # 4. manifest.csv.gz + classes.csv.
    splits = [r["fold"] for r in derived]
    smoke = smoke_marks(splits, [[r["label"]] for r in derived], at_least=SMOKE_PER_FOLD, at_most=SMOKE_PER_FOLD)
    # every fold's smoke rows hold one clip longer than HEAR's 18.64 s: it fills the whole trimmed-and-padded input, so
    # no token position is zero padding in every smoke clip of a fold (features validate would refuse: E_DEAD_ROWS)
    for fold in FOLDS:
        idx = [i for i, r in enumerate(derived) if r["fold"] == fold]
        if not any(smoke[i] and stem_seconds(derived[i]["stem"]) > HEAR_SAMPLE_SECONDS for i in idx):
            smoke[next(i for i in idx if stem_seconds(derived[i]["stem"]) > HEAR_SAMPLE_SECONDS)] = "1"
    rows_out = [[r["stem"], r["label"], r["fold"], f"dev/{r['relpath']}", r["stem"].split("__U__")[0], s]
                for r, s in zip(derived, smoke, strict=True)]
    manifest_data = csv_bytes(MANIFEST_COLUMNS, rows_out)
    classes_data = csv_bytes(CLASSES_COLUMNS, [[str(i), name] for i, name in enumerate(classes)])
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
            "sha256": DEV_ZIP_SHA256,
            "rows": TOTAL_UPSTREAM,
            "upstream_files": {"voxlingua107/dev.zip": DEV_ZIP_SHA256,
                               "voxlingua107/dev.zip.members": MEMBERS_SHA256,
                               **HEAR_UPSTREAM_FILES},
            "curation": {
                "total_upstream": TOTAL_UPSTREAM,
                "per_split": {f: {"listed": fold_counts[f], "staged": fold_counts[f], "missing": 0} for f in FOLDS},
                "excluded": {EXCLUDED_REASON: TOTAL_UPSTREAM - LISTED},
                "short_clips": 0,
                "leakage_audit": {
                    "against": f"source YouTube videos across HEAR's 5 folds (drawn over files, not videos): {videos_multi} of {len(video_folds)} videos in several folds; kept, HEAR's protocol",
                    "excluded": 0,
                },
            },
        },
        "derived": {
            "languages_ranked": dict(ranked),
            "per_class": dict(sorted(Counter(r["label"] for r in derived).items())),
            "smoke_rows": dict(sorted(Counter(f for f, s in zip(splits, smoke, strict=True) if s).items())),
            "shortest_s": round(shortest, 4) if shortest is not None else None,
            "longest_s": round(longest, 4) if longest is not None else None,
            "longer_than_hear_s": over if not args.no_media else None,
            "media_bytes": pcm_bytes or None,
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
