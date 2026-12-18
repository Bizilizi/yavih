#!/usr/bin/env python
"""Gunshot Triangulation step 2/3 — cut HEAR's 88 clips out of the four raw recordings.

Runs HEAR 2021's own segmentation (hear-preprocess ``GenerateTrainDataset``, copied into ``hear_split.py``): each
recording is aligned at its fixed offset, the 22 shot onsets are found on microphone 1 (the first sample with
``|x| >= 0.8`` after a 25 000-sample hold-off, the rule of the dataset authors' ``create_data.m``), and a 1.5 s
clip starting 1/8 s before each onset is cut from all four recordings. Writes ``$ROOT/clips/mic<m>_shot<s>_fid<f>.wav``
(88 wavs, 48 kHz mono PCM_16, 72 000 samples each: the recording's own 16-bit samples, nothing rescaled).

Checks, each an error when it fails:

* the four recordings have the pinned sha256 (step 01) and are 48 kHz mono PCM_16;
* the onsets found equal ``hear_split.SHOT_ONSETS`` (the 22 onsets of the published ``mic1raw.wav``);
* the sha256 of the 88 clips' samples (int16 little-endian, concatenated in HEAR's writing order) equals
  ``CLIPS_PCM_SHA256``;
* when HEAR's archive is staged (``$ROOT/hear/``, step 01), every clip equals HEAR's published clip sample for sample.

Usage::

    yavih bench prepare gunshot_triangulation 02          # root = $(yavih config get gunshot_triangulation.media_root)
    ROOT=/path/to/datasets/gunshot_triangulation yavih bench prepare gunshot_triangulation 02

Re-running rewrites no clip whose samples are already right. Reads the four recordings whole: memory peaks at about
1.5 GB (0.75 GB as int16, plus two float32 copies of microphone 1, 0.34 GB each, while the input of the onset search
is built); the onset search takes about ten seconds.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import os
import sys
import tarfile
from pathlib import Path

import numpy as np

FOLDER = Path(os.environ.get("FOLDER") or Path(__file__).resolve().parents[1])
RAW_SHA256 = {
    "mic1raw": "ae1b102e15d074d4644dbee35a8529060a9ea906fdd0f985bc11eb4473e2f265",
    "mic2raw16b": "04c7d0e6a78cea9e8930582bb677bb3f9f2e1096dbfbca0dd747b89e8424e723",
    "mic3raw": "e20e3610972ea17bdd555e10ce5602ccd61c0b8f290c8e6eb24fb0622f8d718e",
    "mic4raw": "3ed11574a456958d8f25afdf317abe7b81006fee416f3a47b06b75d679ae087b",
}
CLIPS_PCM_SHA256 = "bb298fa9ec3552479b3b52a637f9dd1f6d6b4ddcdb307e135afab07180d77117"
HEAR_ARCHIVE = "hear2021-gunshot_triangulation-v1.0-full-48000.tar.gz"
HEAR_TASK_DIR = "gunshot_triangulation-v1.0-full"
N_SAMPLES = 72000


def _hear_split():
    path = FOLDER / "hear_split.py"
    spec = importlib.util.spec_from_file_location("gunshot_triangulation_hear_split", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def pcm_digest(stems, clips) -> str:
    h = hashlib.sha256()
    for s in stems:
        h.update(np.ascontiguousarray(clips[s], dtype="<i2").tobytes())
    return h.hexdigest()


def hear_clips(archive: Path) -> dict[str, np.ndarray]:
    """``{stem: int16 samples}`` of every clip in HEAR's published task archive."""
    import soundfile as sf

    out: dict[str, np.ndarray] = {}
    with tarfile.open(archive, mode="r:gz") as tar:
        for m in tar:
            p = Path(m.name)
            if m.isfile() and p.suffix == ".wav" and HEAR_TASK_DIR in p.parts:
                data, rate = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="int16")
                if rate != 48000:
                    raise SystemExit(f"{m.name}: {rate} Hz, expected 48 000 (the -48000 build)")
                out[p.stem] = data
    return out


def main(argv: list[str] | None = None) -> int:
    import soundfile as sf

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=None, help="the staged copy (default: $ROOT, else the configured media_root)")
    p.add_argument("--no-hear", action="store_true", help="skip the comparison with HEAR's published clips")
    args = p.parse_args(argv)
    root = args.root or (Path(os.environ["ROOT"]) if os.environ.get("ROOT") else None)
    if root is None:
        from yavih import config

        try:
            root = config.folder_root(FOLDER, "media_root")
        except config.ConfigError as e:
            raise SystemExit(f"pass --root or configure the staged copy: {e}") from None
    hs = _hear_split()
    log = lambda m: print(f"[02_segment] {m}", flush=True)  # noqa: E731

    recordings = []
    for name in hs.recordings_names:
        path = root / "raw" / f"{name}.wav"
        if not path.is_file():
            raise SystemExit(f"{path} not found: run `yavih bench prepare gunshot_triangulation 01`")
        digest = sha256_file(path)
        if digest != RAW_SHA256[name]:
            raise SystemExit(f"{path} has sha256 {digest}, expected {RAW_SHA256[name]} (Zenodo 3997406)")
        info = sf.info(str(path))
        if (info.samplerate, info.channels, info.subtype) != (48000, 1, "PCM_16"):
            raise SystemExit(f"{path}: {info.samplerate} Hz, {info.channels} channels, {info.subtype}; expected 48 kHz mono PCM_16")
        data, _ = sf.read(str(path), dtype="int16")
        recordings.append(data)
        log(f"{path.name}: {data.shape[0]} samples ({data.shape[0] / 48000 / 60:.1f} min), sha256 ok")

    onsets, clips = hs.cut_clips(recordings)
    del recordings
    if tuple(onsets) != tuple(hs.SHOT_ONSETS):
        raise SystemExit(f"onsets {onsets} differ from hear_split.SHOT_ONSETS {list(hs.SHOT_ONSETS)}")
    stems = hs.clip_stems()
    if list(clips) != stems or any(c.shape != (N_SAMPLES,) for c in clips.values()):
        raise SystemExit("the cut did not give 88 clips of 72 000 samples in HEAR's order")
    digest = pcm_digest(stems, clips)
    if digest != CLIPS_PCM_SHA256:
        raise SystemExit(f"the 88 clips' samples have sha256 {digest}, expected {CLIPS_PCM_SHA256}")
    log(f"22 onsets = SHOT_ONSETS; 88 clips of {N_SAMPLES} samples, PCM sha256 {digest[:16]}…")

    out_dir = root / "clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = kept = 0
    for stem in stems:
        dst = out_dir / f"{stem}.wav"
        if dst.is_file():
            try:
                old, rate = sf.read(str(dst), dtype="int16")
                if rate == 48000 and np.array_equal(old, clips[stem]) and sf.info(str(dst)).subtype == "PCM_16":
                    kept += 1
                    continue
            except RuntimeError:
                pass
        tmp = dst.with_name(dst.name + ".part")
        sf.write(str(tmp), clips[stem], 48000, subtype="PCM_16", format="WAV")
        os.replace(tmp, dst)
        written += 1
    log(f"{written} clips written, {kept} already in place, under {out_dir}")

    archive = root / "hear" / HEAR_ARCHIVE
    if args.no_hear:
        log("--no-hear: HEAR's clips not compared")
    elif not archive.is_file():
        log(f"{archive} not staged: HEAR's clips not compared (step 01 downloads it)")
    else:
        hear = hear_clips(archive)
        if sorted(hear) != sorted(stems):
            raise SystemExit(f"HEAR's archive holds {len(hear)} clips, not the 88 stems")
        differ = [s for s in stems if not np.array_equal(hear[s], clips[s])]
        if differ:
            raise SystemExit(f"{len(differ)} clips differ from HEAR's published clips, e.g. {differ[:3]}")
        log("all 88 clips equal HEAR's published clips sample for sample")
    print(f"=== OK: 88 clips in {out_dir} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
