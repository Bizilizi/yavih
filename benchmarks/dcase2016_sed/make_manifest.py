#!/usr/bin/env python
"""Freeze the yavih ``dcase2016_sed`` manifest: the 72 DCASE 2016 task 2 mixtures in HEAR 2021's train/valid/test.

Protocol source: HEAR 2021's ``dcase2016_task2`` task (hear-preprocess @ ``610d864``, v2021.1.1: ``split_mode:
trainvaltest``, 60/20/20 by file, ``sample_duration: 120.0``, multilabel event task, primary score
``event_onset_200ms_fms``). HEAR drops the 220 isolated training samples, pools the 18 development and the 54
public-test mixtures and re-partitions the 72 files with ``hear_split.split_train_test_val`` (the sorted file stems
shuffled with ``random.Random("split_train_test_val")``: 14 ``valid``, 14 ``test``, 44 ``train``). The split is
re-derived here from the file names alone; ``--hear-archive`` compares it with the split files of HEAR's published
task (see "Cross-check against HEAR's task" below).

Inputs (read-only, public, no account): the annotation files ``annotation/<stem>.txt`` of the two DCASE 2016 task 2
archives on archive.org (the challenge page's download links; the same URLs and md5 as hear-preprocess):

* ``dcase2016_task2_train_dev.zip`` (sha256 ``789563e5…``, md5 ``4e1b5e88…``): ``dcase2016_task2_dev/annotation/``,
  18 files ``dev_1_ebr_<e>_nec_<n>_poly_<p>.txt``;
* ``dcase2016_task2_test_public.zip`` (sha256 ``615d9300…``, md5 ``ac98768b…``): ``annotation/``, 54 files
  ``test_<k>_ebr_<e>_nec_<n>_poly_<p>.txt``.

Each line is ``onset<TAB>offset<TAB>label`` in seconds (2 376 events, 216 per class, all 72 files hold all 11
classes; the latest offset is 119.38 s, so HEAR's trim at 120 s changes nothing, which the freeze asserts). The set
of the 72 annotation files is pinned by ``ANNOTATIONS_DIGEST``: the sha256 of the ``sha256sum``-style listing
``<sha256>  <stem>.txt`` of every file, sorted by name. Unless ``--no-media``, the 72 wavs ``sound/<stem>.wav`` are
checked too: present, 44.1 kHz mono 16-bit PCM, 5 292 000 samples (120 s).

Rows, development files then public-test files, each in name order (the archives' order): ``clip_id`` = the file
stem; ``split`` = HEAR's split; ``labels`` = the classes occurring in the file (sorted, ``;``-joined);
``rel_audio`` = ``sound/<stem>.wav``; ``events`` = the annotation, ``onset:offset:label`` per event joined by ``;``
in file order, the time strings exactly as written; extras ``origin`` (``dev`` or ``test``: the 2016 partition),
``ebr``, ``nec``, ``poly`` (the name's simulation parameters); ``smoke`` (``yavih.freeze.smoke_marks``: two rows
per split, over two different background recordings: files of one background are sample-identical wherever
neither holds an event). ``classes.csv`` = the 11 labels sorted (HEAR's ``labelvocabulary.csv``); the label of the "keys dropped" class is ``keys`` in the files (the development README
says ``keysDrop``). No train draw, no exclusion.

Outputs, byte-identical on re-run: ``manifest.csv.gz`` (gzip ``mtime=0``, no file name), ``classes.csv``, and the
``manifest.upstream`` block printed as JSON on stdout (paste into ``benchmark.yaml``).

Usage::

    yavih bench prepare dcase2016_sed 01 && yavih bench prepare dcase2016_sed 02     # stage the archives and the 72 mixtures
    python "$(yavih bench path dcase2016_sed)/make_manifest.py" --media-root "$(yavih config get dcase2016_sed.media_root)"
    python "$(yavih bench path dcase2016_sed)/make_manifest.py" --check     # re-derive, compare, write nothing
    python "$(yavih bench path dcase2016_sed)/make_manifest.py" --no-media --metadata dcase2016_task2_train_dev.zip \\
        --metadata dcase2016_task2_test_public.zip --check                  # from the two archives alone (or a directory of the 72 .txt)

Cross-check against HEAR's task (writes nothing; needs neither media nor annotations)::

    curl -L -o hear2021-dcase2016_task2-hear2021-full-48000.tar.gz \\
        "https://zenodo.org/records/6332517/files/hear2021-dcase2016_task2-hear2021-full-48000.tar.gz?download=1"
    python "$(yavih bench path dcase2016_sed)/make_manifest.py" --hear-archive hear2021-dcase2016_task2-hear2021-full-48000.tar.gz

It reads ``hear-2021.0.6/tasks/dcase2016_task2-hear2021-full/{train,valid,test}.json`` (``{"<stem>.wav": [{"label", "start",
"end"}, ...]}``, times in milliseconds) and ``labelvocabulary.csv`` from the archive (streamed, nothing extracted;
518 MB, md5 ``a6d4026b…`` in Zenodo's listing) and exits 0 only when every one of the 72 rows of the committed
manifest is in HEAR's split with HEAR's events (label, start and end in milliseconds: equal to the exact decimal
value of the annotation within 1e-6 ms; HEAR's files hold the values pandas' C parser read, a few 1e-11 ms off in
some files) and the class list is HEAR's vocabulary. Should they ever disagree, HEAR's published split files are the protocol: freeze from them instead.

``--media-root`` defaults to the configured ``[data.dcase2016_sed] media_root`` (``YAVIH_DATA__DCASE2016_SED__MEDIA_ROOT``).
``--check`` exits 1 when the re-derived ``manifest.csv.gz`` or ``classes.csv`` differs from the committed files.
Writing rewrites the folder, so run it in a git checkout of https://github.com/Bizilizi/yavih.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import re
import sys
import tarfile
import wave
import zipfile
from collections import Counter
from pathlib import Path

from yavih import config
from yavih.freeze import csv_bytes, gzip_bytes, smoke_marks, write_if_changed

HERE = Path(__file__).resolve().parent

ARCHIVES = {
    "dcase2016_task2_train_dev.zip": ("789563e5631974cfa4d219cc7978f0059587e13b7fb84d4eb95ae1a8da7fece1",
                                      "dcase2016_task2_train_dev/dcase2016_task2_dev/annotation/", "dev", 18),
    "dcase2016_task2_test_public.zip": ("615d930026cf89de695057f9a9e48d77c07325059daf742c3dcc2ab780d0af8f",
                                        "dcase2016_task2_test_public/annotation/", "test", 54),
}
#: sha256 of the sorted ``<sha256>  <stem>.txt`` listing of the 72 annotation files (module docstring)
ANNOTATIONS_DIGEST = "b0998e755e024eabc076d5d113886c5f087adada196393f6a88d87729404910f"
NAME_RE = re.compile(r"^(dev|test)_(\d+)_ebr_(-?\d+)_nec_(\d+)_poly_([01])$")
#: the wav header every mixture carries (rate, channels, sample width in bytes, samples)
WAV_FACTS = (44100, 1, 2, 5292000)
HEAR_TASK_DIR = "tasks/dcase2016_task2-hear2021-full"
HEAR_ARCHIVE_MD5 = "a6d4026b6526372a0e5b0c83743110bb"
#: HEAR's task files hold the times as pandas' C parser read them, times 1000 (``32409.99999999999`` for ``32.41``
#: in some files): equal to the exact decimal millisecond within a few 1e-11 ms, never further than this
MS_TOL = 1e-6
MANIFEST_COLUMNS = ["clip_id", "split", "labels", "rel_audio", "events", "origin", "ebr", "nec", "poly", "smoke"]
CLASSES_COLUMNS = ["index", "name"]
SPLIT_ORDER = ("train", "valid", "test")


def _hear_split():
    path = HERE / "hear_split.py"
    spec = importlib.util.spec_from_file_location("dcase2016_sed_hear_split", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def annotations_digest(files: dict[str, bytes]) -> str:
    listing = "".join(f"{sha256_bytes(files[n])}  {n}\n" for n in sorted(files))
    return sha256_bytes(listing.encode("utf-8"))


def read_annotations(sources: list[Path]) -> tuple[dict[str, bytes], dict[str, str]]:
    """``({<stem>.txt: bytes}, {archive name: sha256})`` from the two archives and/or directories of ``.txt`` files."""
    files: dict[str, bytes] = {}
    archive_sha: dict[str, str] = {}
    for src in sources:
        if src.is_dir():
            for p in sorted(src.glob("*.txt")):
                files[p.name] = p.read_bytes()
            continue
        if src.name not in ARCHIVES:
            raise SystemExit(f"{src}: neither a directory of annotation files nor one of {sorted(ARCHIVES)}")
        want, prefix, _, n = ARCHIVES[src.name]
        got = sha256_file(src)
        if got != want:
            raise SystemExit(f"{src} has sha256 {got}, expected {want}")
        archive_sha[src.name] = got
        with zipfile.ZipFile(src) as zf:
            names = [m for m in zf.namelist() if m.startswith(prefix) and m.endswith(".txt") and "/" not in m[len(prefix):]]
            if len(names) != n:
                raise SystemExit(f"{src}: {len(names)} annotation files, expected {n}")
            for m in names:
                files[m[len(prefix):]] = zf.read(m)
    if len(files) != 72:
        raise SystemExit(f"{len(files)} annotation files, expected the 72 of both archives")
    got = annotations_digest(files)
    if got != ANNOTATIONS_DIGEST:
        raise SystemExit(f"the 72 annotation files have digest {got}, expected {ANNOTATIONS_DIGEST} (upstream changed?)")
    return files, archive_sha


def derive(files: dict[str, bytes]) -> tuple[list[dict[str, str]], list[str], dict]:
    hs = _hear_split()
    stems = sorted((n[:-4] for n in files), key=lambda s: (0 if s.startswith("dev_") else 1, s))
    split = hs.split_train_test_val([hs.relpath_to_unique_filestem(f"sound/{s}.wav") for s in stems])
    labels_all: list[str] = []
    rows: list[dict[str, str]] = []
    n_events = 0
    for stem in stems:
        m = NAME_RE.match(stem)
        if m is None:
            raise SystemExit(f"unexpected file name {stem!r}")
        text = files[f"{stem}.txt"].decode("utf-8")
        hear_events = hs.read_annotation(text)
        if hs.trim_event_metadata(hear_events, hs.TASK_CONFIG["sample_duration"]) != hear_events:
            raise SystemExit(f"{stem}: HEAR's trim at 120 s changes an event; the events column keeps the strings as written")
        toks = []
        for line in text.splitlines():
            if not line.strip():
                continue
            on, off, lab = line.split("\t")
            if ":" in lab or ";" in lab or lab != lab.strip() or float(off) < float(on):
                raise SystemExit(f"{stem}: unexpected annotation line {line!r}")
            toks.append(f"{on}:{off}:{lab}")
            labels_all.append(lab)
        n_events += len(toks)
        rows.append({"clip_id": stem, "split": split[stem], "labels": ";".join(sorted({e[2] for e in hear_events})),
                     "rel_audio": f"sound/{stem}.wav", "events": ";".join(toks), "origin": m.group(1), "ebr": m.group(3),
                     "nec": m.group(4), "poly": m.group(5)})
    classes = hs.label_vocabulary(labels_all)
    marks = smoke_marks([r["split"] for r in rows], [[f"background_{r['clip_id'].split('_ebr_')[0]}"] for r in rows], at_least=2, at_most=2)
    for r, s in zip(rows, marks, strict=True):
        r["smoke"] = s
    facts = {"events": n_events, "events_per_class": dict(sorted(Counter(labels_all).items())),
             "max_offset_s": max(float(t.split(":")[1]) for r in rows for t in r["events"].split(";"))}
    return rows, classes, facts


def check_media(media_root: Path, rows: list[dict[str, str]]) -> Counter:
    missing: Counter = Counter()
    for r in rows:
        p = media_root / r["rel_audio"]
        if not p.is_file():
            missing[r["split"]] += 1
            continue
        with wave.open(str(p)) as w:
            facts = (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes())
        if facts != WAV_FACTS:
            raise SystemExit(f"{p}: header (rate, channels, width, samples) {facts}, expected {WAV_FACTS}")
    return missing


def hear_check(archive: Path) -> int:
    """Compare the committed manifest with HEAR's published split files (module docstring)."""
    log = lambda m: print(f"[make_manifest dcase2016_sed --hear-archive] {m}", file=sys.stderr)  # noqa: E731
    want = {f"{HEAR_TASK_DIR}/{s}.json" for s in SPLIT_ORDER} | {f"{HEAR_TASK_DIR}/labelvocabulary.csv"}
    got: dict[str, bytes] = {}
    md5 = None
    if archive.is_dir():
        for name in want:
            p = archive / name
            if p.is_file():
                got[name] = p.read_bytes()
    else:
        h = hashlib.md5()

        class _Tee(io.RawIOBase):
            def __init__(self, fh):
                self.fh = fh

            def readable(self):
                return True

            def readinto(self, b):
                n = self.fh.readinto(b)
                if n:
                    h.update(memoryview(b)[:n])
                return n

        with open(archive, "rb") as raw, tarfile.open(fileobj=io.BufferedReader(_Tee(raw)), mode="r|gz") as tf:
            for member in tf:
                name = member.name[member.name.find(HEAR_TASK_DIR):] if HEAR_TASK_DIR in member.name else member.name
                if name in want and member.isfile():
                    got[name] = tf.extractfile(member).read()
            while raw.read(1 << 22):
                pass
        md5 = h.hexdigest()
        log(f"archive md5 {md5} ({'matches' if md5 == HEAR_ARCHIVE_MD5 else 'DIFFERS FROM'} Zenodo's listing {HEAR_ARCHIVE_MD5})")
    if set(got) != want:
        log(f"FAIL: the archive lacks {sorted(want - set(got))}")
        return 1
    with gzip.open(HERE / "manifest.csv.gz", "rt", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    head = lines[0].split(",")
    rows = [dict(zip(head, line.split(","), strict=True)) for line in lines[1:]]
    hs = _hear_split()
    bad = 0
    max_dev = 0.0
    hear_files: dict[str, tuple[str, list]] = {}
    for s in SPLIT_ORDER:
        for fname, evs in json.loads(got[f"{HEAR_TASK_DIR}/{s}.json"]).items():
            hear_files[fname] = (s, evs)
    for r in rows:
        fname = f"{r['clip_id']}.wav"
        if fname not in hear_files:
            log(f"MISSING in HEAR: {fname}")
            bad += 1
            continue
        s, evs = hear_files.pop(fname)
        ours = sorted(hs.read_annotation("\n".join(t.replace(":", "\t") for t in r["events"].split(";"))), key=lambda e: (e[0], e[1], e[2]))
        theirs = sorted(((float(e["start"]), float(e["end"]), str(e["label"])) for e in evs), key=lambda e: (e[0], e[1], e[2]))
        if s != r["split"]:
            log(f"SPLIT {fname}: ours {r['split']}, HEAR {s}")
            bad += 1
        same = len(ours) == len(theirs) and all(a[2] == b[2] and abs(a[0] - b[0]) <= MS_TOL and abs(a[1] - b[1]) <= MS_TOL
                                                for a, b in zip(ours, theirs, strict=True))
        if not same:
            log(f"EVENTS {fname}: {len(ours)} ours vs {len(theirs)} HEAR's, first difference "
                f"{next(((a, b) for a, b in zip(ours, theirs, strict=False) if a != b), None)}")
            bad += 1
        else:
            max_dev = max([max_dev] + [max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(ours, theirs, strict=True)])
    for fname in hear_files:
        log(f"EXTRA in HEAR: {fname}")
        bad += 1
    vocab = [line.split(",") for line in got[f"{HEAR_TASK_DIR}/labelvocabulary.csv"].decode().splitlines()[1:]]
    ours_classes = [line.split(",")[1] for line in (HERE / "classes.csv").read_text(encoding="utf-8").splitlines()[1:]]
    if [v[-1] for v in vocab] != ours_classes:
        log(f"VOCABULARY: HEAR {vocab} vs classes.csv {ours_classes}")
        bad += 1
    log(f"{len(rows)} rows compared, {bad} differences; event times agree within {max_dev:.3g} ms")
    print(json.dumps({"rows": len(rows), "differences": bad, "max_event_time_difference_ms": max_dev, "archive_md5": md5,
                      "task_files_sha256": {n: sha256_bytes(b) for n, b in sorted(got.items())}}, indent=2))
    return 0 if bad == 0 and (md5 is None or md5 == HEAR_ARCHIVE_MD5) else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--media-root", type=Path, default=None, help="the staged root (sound/, annotation/); default the configured [data.dcase2016_sed] media_root")
    p.add_argument("--metadata", type=Path, action="append", default=None,
                   help="an archive (dcase2016_task2_train_dev.zip, dcase2016_task2_test_public.zip) or a directory of annotation .txt files; repeatable (default <media-root>/annotation)")
    p.add_argument("--no-media", action="store_true", help="skip the wav checks (re-freeze from --metadata alone)")
    p.add_argument("--out", type=Path, default=HERE, help="benchmark folder to write (default: this folder)")
    p.add_argument("--check", action="store_true", help="re-derive and compare with the committed files; write nothing")
    p.add_argument("--hear-archive", type=Path, default=None, help="HEAR's dcase2016_task2 task archive (or its extracted root): compare and exit")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.hear_archive is not None:
        return hear_check(args.hear_archive)
    if args.no_media and not args.metadata:
        raise SystemExit("--no-media needs --metadata (the two archives or a directory of the 72 annotation files)")
    media_root = None
    if not args.no_media:
        try:
            media_root = config.folder_root(HERE, "media_root", args.media_root)
        except config.ConfigError as e:
            raise SystemExit(f"pass --media-root or configure [data.dcase2016_sed] media_root: {e}") from None
    log = lambda m: print(f"[make_manifest dcase2016_sed] {m}", file=sys.stderr)  # noqa: E731

    files, archive_sha = read_annotations(args.metadata or [media_root / "annotation"])
    rows, classes, facts = derive(files)
    n_split = Counter(r["split"] for r in rows)
    log(f"{len(rows)} mixtures ({dict(n_split)}), {facts['events']} events, {len(classes)} classes")

    missing: Counter = Counter()
    if args.no_media:
        log("--no-media: presence assumed (staged == listed)")
    else:
        missing = check_media(media_root, rows)
        log(f"presence: {sum(missing.values())} of {len(rows)} wavs missing {dict(missing)}")

    manifest_data = csv_bytes(MANIFEST_COLUMNS, [[r[c] for c in MANIFEST_COLUMNS] for r in rows])
    classes_data = csv_bytes(CLASSES_COLUMNS, [[str(i), c] for i, c in enumerate(classes)])
    manifest_sha = sha256_bytes(manifest_data)
    classes_sha = sha256_bytes(classes_data)
    if args.check:
        same_m = gzip.decompress((HERE / "manifest.csv.gz").read_bytes()) == manifest_data
        same_c = (HERE / "classes.csv").read_bytes() == classes_data
        log(f"--check: manifest.csv {'identical' if same_m else 'DIFFERS'} ({manifest_sha[:16]}…); classes.csv {'identical' if same_c else 'DIFFERS'} ({classes_sha[:16]}…)")
        if not (same_m and same_c):
            return 1
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        cm = write_if_changed(args.out / "manifest.csv.gz", gzip_bytes(manifest_data))
        cc = write_if_changed(args.out / "classes.csv", classes_data)
        log(f"manifest.csv.gz {'written' if cm else 'unchanged'}; classes.csv {'written' if cc else 'unchanged'}")

    upstream_files = {name: sha for name, (sha, *_rest) in ARCHIVES.items()}
    upstream_files["annotation/*.txt (sorted sha256sum listing of the 72 files)"] = ANNOTATIONS_DIGEST
    report = {
        "manifest": {"sha256": manifest_sha, "classes_sha256": classes_sha, "rows": len(rows)},
        "upstream": {
            "source": "DCASE 2016 task 2 annotation/*.txt of dcase2016_task2_train_dev.zip (18) and dcase2016_task2_test_public.zip (54), archive.org",
            "sha256": ANNOTATIONS_DIGEST,
            "rows": len(rows),
            "upstream_files": upstream_files,
            "curation": {
                "total_upstream": len(rows),
                "per_split": {s: {"listed": n_split[s], "staged": n_split[s] - missing[s], "missing": missing[s]} for s in SPLIT_ORDER},
                "excluded": {},
            },
        },
        "derived": facts,
        "archives_read": archive_sha,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
