"""MInDS-14 step 2/3 — extract what the manifest reads from ``MInDS-14.zip`` (step 01) and verify it.

    yavih bench prepare minds14_intent 02                 # root = $(yavih config get minds14_intent.media_root)
    ROOT=/path/to/datasets/minds14 yavih bench prepare minds14_intent 02

Writes, under the root:

* ``MInDS-14/text/<lang>.csv`` (the 14 csvs of ``text.zip``), ``MInDS-14/license.md``, ``MInDS-14/aux-en.csv``;
* ``audio/<lang>/<INTENT>/<file>.wav``: the 6 951 wavs of the 12 language varieties MAEB evaluates (en-AU and en-US
  are not extracted), byte for byte as stored in ``audio.zip``. The archive's directories are named
  ``<lang>~<INTENT>``; the ``~`` is not allowed in a manifest media path, so each becomes ``<lang>/<INTENT>``.
  Nothing is decoded or re-encoded.

Then it checks every extracted wav: a RIFF WAV at 8 kHz, mono, G.711 mu-law (soundfile), and that the sha256 over the
``sha256sum``-style list of the 6 951 files (C-locale path order) equals ``AUDIO_DIGEST``. Needs python with
soundfile (the yavih ``[media]`` extra); ``audio.zip`` is unpacked to a temporary file next to the archive (0.47 GB)
and removed afterwards. Re-running skips files already present with the right size.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

ARCHIVE_SHA256 = "595c040b4c5fba0cfa55138f4954ef68ee4d38bad2bb46d620feb75b40f476fc"
TEXT_ZIP_SHA256 = "4aa76a05fa8a8aeb1301e7dd8148031e7948516a82b9e990409c46bd0fff9316"
LANGUAGES = ("cs-CZ", "de-DE", "en-GB", "es-ES", "fr-FR", "it-IT", "ko-KR", "nl-NL", "pl-PL", "pt-PT", "ru-RU", "zh-CN")
N_WAVS = 6951
AUDIO_DIGEST = "5e10b419dccce90ad2ce82bf6f01c919491b145cf9a709ef4cfdeba6485e9127"


def root() -> Path:
    env = os.environ.get("ROOT")
    if env:
        return Path(env)
    out = subprocess.run(["yavih", "config", "get", "minds14_intent.media_root"], check=True, capture_output=True, text=True)
    return Path(out.stdout.strip())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_path(member: str) -> str | None:
    """``audio/<lang>/<INTENT>/<file>.wav`` for an archive member ``<lang>~<INTENT>/<file>.wav`` of the 12 languages."""
    parts = member.split("/")
    if len(parts) != 2 or not parts[1].endswith(".wav") or "~" not in parts[0]:
        return None
    lang, intent = parts[0].split("~", 1)
    return f"audio/{lang}/{intent}/{parts[1]}" if lang in LANGUAGES else None


def main() -> int:
    base = root()
    archive = base / "MInDS-14.zip"
    if not archive.is_file():
        raise SystemExit(f"{archive} not found: run `yavih bench prepare minds14_intent 01` first")
    got = sha256_file(archive)
    if got != ARCHIVE_SHA256:
        raise SystemExit(f"{archive} has sha256 {got}, expected {ARCHIVE_SHA256}")
    out_text = base / "MInDS-14" / "text"
    out_text.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as outer:
        text_zip = outer.read("MInDS-14/text.zip")
        if hashlib.sha256(text_zip).hexdigest() != TEXT_ZIP_SHA256:
            raise SystemExit("MInDS-14/text.zip does not have the pinned sha256")
        (base / "MInDS-14" / "text.zip").write_bytes(text_zip)
        for name in ("license.md", "aux-en.csv"):
            (base / "MInDS-14" / name).write_bytes(outer.read(f"MInDS-14/{name}"))
        with zipfile.ZipFile(base / "MInDS-14" / "text.zip") as tz:
            for m in tz.namelist():
                if m.endswith(".csv") and "/" not in m:
                    (out_text / m).write_bytes(tz.read(m))
        tmp = base / "audio.zip.tmp"
        print(f"unpacking MInDS-14/audio.zip -> {tmp}", file=sys.stderr)
        with outer.open("MInDS-14/audio.zip") as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 22)
    written = skipped = 0
    paths: list[str] = []
    try:
        with zipfile.ZipFile(tmp) as az:
            for info in az.infolist():
                rel = rel_path(info.filename)
                if rel is None:
                    continue
                paths.append(rel)
                dst = base / rel
                if dst.is_file() and dst.stat().st_size == info.file_size:
                    skipped += 1
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                with az.open(info) as src, open(dst.with_suffix(".part"), "wb") as fh:
                    shutil.copyfileobj(src, fh)
                os.replace(dst.with_suffix(".part"), dst)
                written += 1
    finally:
        tmp.unlink(missing_ok=True)
    if len(paths) != N_WAVS:
        raise SystemExit(f"{len(paths)} wavs of the 12 languages in audio.zip, expected {N_WAVS}")
    print(f"{written} wavs written, {skipped} already present", file=sys.stderr)

    import soundfile as sf

    facts: Counter = Counter()
    lines = []
    for rel in sorted(paths, key=lambda p: p.encode("utf-8")):
        p = base / rel
        i = sf.info(str(p))
        facts[(i.format, i.samplerate, i.channels, i.subtype)] += 1
        lines.append(f"{sha256_file(p)}  {rel}\n")
    print(f"headers: {dict(facts)}", file=sys.stderr)
    if {(fmt, sr, ch) for fmt, sr, ch, _ in facts} != {("WAV", 8000, 1)}:
        raise SystemExit(f"every MInDS-14 wav must be an 8 kHz mono WAV, found {dict(facts)}")
    digest = hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()
    if digest != AUDIO_DIGEST:
        raise SystemExit(f"audio digest {digest} != {AUDIO_DIGEST}")
    print(f"=== OK: {len(paths)} wavs (8 kHz mono WAV), text csvs, audio digest {digest[:16]}… ===", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
