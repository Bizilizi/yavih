"""vocal_imitations step 1/3: stage the 5 601 included imitations of the Vocal Imitation Set v1.1.3 from its Zenodo
record (https://zenodo.org/records/1340763, ``VocalImitationSet_v1.1.3.zip``, 7 587 649 790 B, md5
``386e7b1487fe0800ade4916c344086bc``, the file HEAR 2021 pinned). No account or agreement.

Two ways to the same files, both from that one archive:

* ``MODE=range`` (default): read the archive's central directory and ``vocal_imitations.txt`` by HTTP range, then
  the 5 601 members of ``VocalImitationSet/vocal_imitations/included/`` in one ranged request (they are contiguous
  in the archive: 2 396 745 263 B, about a third of it); every member is inflated and checked against the CRC-32 and
  size the central directory records. A handful of requests in all, so Zenodo's per-address rate limit is not hit.
  The archive's md5 cannot be checked this way: the member list's digest, ``vocal_imitations.txt``'s sha256 and
  step 02's digest of the 5 601 wavs pin the bytes instead.
* ``MODE=zip``: download the whole archive (7.6 GB) to ``<root>/VocalImitationSet_v1.1.3.zip`` (or reuse one of the
  pinned size already there), check its md5 and sha256, and extract the same members from it (``KEEP_ZIP=0`` deletes
  it afterwards).

    yavih bench prepare vocal_imitations 01                 # root = $(yavih config get vocal_imitations.media_root)
    ROOT=/path/to/datasets/vocal_imitations yavih bench prepare vocal_imitations 01
    MODE=zip yavih bench prepare vocal_imitations 01        # the whole archive, md5-checked

Layout written: ``<root>/included/<clip_id>.wav`` (the 5 601 wavs byte for byte, mono PCM_16 at 8 to 192 kHz,
3.38 GB), ``<root>/vocal_imitations.txt`` and ``<root>/VocalImitationSet.members`` (the archive's member names in
archive order, one per line, what ``unzip -Z1`` prints; ``make_manifest.py`` reads it). A wav is renamed on the way:
the archive calls it ``VocalImitationSet/vocal_imitations/included/<class id><category path>-<imitation id>.wav``,
a name with spaces, which a yavih media path may not hold; ``<clip_id>`` is ``<class id>-<imitation id>``
(``000-4808870065078272``), the manifest's key. Re-running skips every wav already present with the recorded size,
and in range mode resumes from the first member still missing.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import os
import shutil
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

URL = "https://zenodo.org/records/1340763/files/VocalImitationSet_v1.1.3.zip?download=1"
ZIP_NAME = "VocalImitationSet_v1.1.3.zip"
ZIP_BYTES = 7587649790
ZIP_MD5 = "386e7b1487fe0800ade4916c344086bc"        # hear-preprocess vocal_imitation.py download_urls (HEAR 2021)
ZIP_SHA256 = "cc3576b498dea00385601420aae5246000f9b46c59071f57e9aad139d2a05d50"
MEMBERS_SHA256 = "9c26dffa51f5341eeb3a2ec12d09a5d41777bd1ba2a906f19d0eba60e519afc9"   # the 14 550 member names
TXT = "VocalImitationSet/vocal_imitations.txt"     # the archive's path; staged as <root>/vocal_imitations.txt
TXT_SHA256 = "1d90e80b61c058f87dc511847ae7bc9dc18dda6127d60c38ef7377306b75f600"
INCLUDED = "VocalImitationSet/vocal_imitations/included/"
N_INCLUDED = 5601
USER_AGENT = "yavih-prepare"


def log(msg: str) -> None:
    print(f"[vocal_imitations 01] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def _open(start: int, end: int | None = None):
    rng = f"bytes={start}-{'' if end is None else end}"
    req = urllib.request.Request(URL, headers={"Range": rng, "User-Agent": USER_AGENT})
    resp = urllib.request.urlopen(req, timeout=120)
    if resp.status != 206:
        raise SystemExit(f"{URL} answered {resp.status} to a range request ({rng}); use MODE=zip")
    return resp


class RangeFile(io.RawIOBase):
    """A read-only, seekable view of the remote archive over HTTP range requests (for zipfile's central directory)."""

    def __init__(self, size: int, block: int = 1 << 22):
        self.size, self.pos, self.block = size, 0, block
        self._cache: tuple[int, bytes] = (-1, b"")

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        start, data = self._cache
        if not (start <= self.pos and self.pos + n <= start + len(data)):
            lo = self.pos
            hi = min(self.size, lo + max(n, self.block)) - 1
            for attempt in range(5):   # a short or failed read is retried (it happens on a busy server)
                try:
                    with _open(lo, hi) as resp:
                        data = resp.read()
                    if len(data) == hi - lo + 1:
                        break
                    log(f"short read of bytes {lo}-{hi} ({len(data)} B); retry {attempt + 1} of 5")
                except (OSError, http.client.HTTPException) as e:
                    log(f"range read of bytes {lo}-{hi} failed ({e!r}); retry {attempt + 1} of 5")
                time.sleep(10)
            else:
                raise SystemExit(f"could not read bytes {lo}-{hi} of {URL}")
            self._cache = start, data = lo, data
        out = data[self.pos - start:self.pos - start + n]
        self.pos += len(out)
        return out

    def readinto(self, b) -> int:
        out = self.read(len(b))
        b[:len(out)] = out
        return len(out)


def write_members(root: Path, names: list[str]) -> None:
    digest = hashlib.sha256("".join(f"{n}\n" for n in names).encode("utf-8")).hexdigest()
    if digest != MEMBERS_SHA256:
        raise SystemExit(f"the archive's member list has sha256 {digest}, expected {MEMBERS_SHA256} (v1.1.3, md5 {ZIP_MD5})")
    tmp = root / "VocalImitationSet.members.part"
    tmp.write_text("".join(f"{n}\n" for n in names), encoding="utf-8", newline="\n")
    os.replace(tmp, root / "VocalImitationSet.members")
    log(f"{len(names)} member names (sha256 {digest[:16]}…) -> {root / 'VocalImitationSet.members'}")


def write_file(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, dst)


def check_txt(root: Path) -> None:
    got = hashlib.sha256((root / "vocal_imitations.txt").read_bytes()).hexdigest()
    if got != TXT_SHA256:
        raise SystemExit(f"{root / 'vocal_imitations.txt'} has sha256 {got}, expected {TXT_SHA256}")
    log(f"{TXT}: sha256 ok")


def included(infos: list[zipfile.ZipInfo]) -> list[zipfile.ZipInfo]:
    inc = sorted((i for i in infos if i.filename.startswith(INCLUDED) and i.filename.endswith(".wav")),
                 key=lambda i: i.header_offset)
    if len(inc) != N_INCLUDED or len({staged_path(Path("."), i) for i in inc}) != N_INCLUDED:
        raise SystemExit(f"{len(inc)} wavs under {INCLUDED}, expected {N_INCLUDED}")
    return inc


def staged_path(root: Path, info: zipfile.ZipInfo) -> Path:
    """``<root>/included/<class id>-<imitation id>.wav`` (make_manifest.py's ``clip_id``) of an included member."""
    stem = Path(info.filename).stem
    cls, imitation = stem[:3], stem.rsplit("-", 1)[1]
    if not (cls.isdigit() and imitation.isdigit()):
        raise SystemExit(f"{info.filename}: not <3-digit class id>...-<imitation id>.wav")
    return root / "included" / f"{cls}-{imitation}.wav"


def present(root: Path, info: zipfile.ZipInfo) -> bool:
    p = staged_path(root, info)
    return p.is_file() and p.stat().st_size == info.file_size


def stage_range(root: Path) -> None:
    rf = RangeFile(ZIP_BYTES)
    with zipfile.ZipFile(rf) as z:   # reads the ZIP64 end records and the central directory by range
        infos = z.infolist()
        write_members(root, [i.filename for i in infos])
        txt = z.read(TXT)            # zipfile checks the CRC-32
    write_file(root / "vocal_imitations.txt", txt)
    check_txt(root)
    inc = included(infos)
    offsets = sorted(i.header_offset for i in infos)
    end_of = {o: nxt for o, nxt in zip(offsets, [*offsets[1:], ZIP_BYTES], strict=True)}   # each member's bytes end where the next begins
    attempts = 0
    while True:
        todo = [i for i in inc if not present(root, i)]
        log(f"{N_INCLUDED - len(todo)} of {N_INCLUDED} included wavs present, {len(todo)} to fetch")
        if not todo:
            return
        first, last = todo[0], inc[-1]
        span_lo, span_hi = first.header_offset, end_of[last.header_offset] - 1
        log(f"one ranged request for bytes {span_lo}-{span_hi} ({(span_hi - span_lo + 1) / 1e9:.2f} GB)")
        written = 0
        try:
            with _open(span_lo, span_hi) as resp:
                for info in [i for i in inc if i.header_offset >= span_lo]:
                    want = end_of[info.header_offset] - info.header_offset
                    raw = resp.read(want)
                    if len(raw) != want:
                        raise ConnectionError(f"short read at {info.filename}: {len(raw)} of {want} B")
                    if present(root, info):
                        continue
                    sig, *_, fn_len, extra_len = struct.unpack("<IHHHHHIIIHH", raw[:30])
                    if sig != 0x04034B50:
                        raise SystemExit(f"{info.filename}: no local header at offset {info.header_offset}")
                    body = raw[30 + fn_len + extra_len:30 + fn_len + extra_len + info.compress_size]
                    if info.compress_type == zipfile.ZIP_DEFLATED:
                        data = zlib.decompress(body, -15)
                    elif info.compress_type == zipfile.ZIP_STORED:
                        data = body
                    else:
                        raise SystemExit(f"{info.filename}: compression method {info.compress_type}")
                    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                        raise SystemExit(f"{info.filename}: size or CRC-32 differs from the central directory")
                    write_file(staged_path(root, info), data)
                    written += 1
                    if written % 500 == 0:
                        log(f"  {written} written")
        except (OSError, http.client.HTTPException) as e:   # resume from the first member still missing
            attempts += 1
            log(f"transfer interrupted after {written} wavs ({e!r}); retry {attempts} of 5")
            if attempts >= 5:
                raise
            time.sleep(30)


def stage_zip(root: Path) -> None:
    zpath = root / ZIP_NAME
    if not (zpath.is_file() and zpath.stat().st_size == ZIP_BYTES):
        log(f"downloading {URL} ({ZIP_BYTES} B)")
        part = zpath.with_name(zpath.name + ".part")
        req = urllib.request.Request(URL, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as resp, open(part, "wb") as out:
            shutil.copyfileobj(resp, out, 1 << 22)
        os.replace(part, zpath)
    if zpath.stat().st_size != ZIP_BYTES:
        raise SystemExit(f"{zpath} is {zpath.stat().st_size} B, expected {ZIP_BYTES}")
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(zpath, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            md5.update(chunk)
            sha.update(chunk)
    if (md5.hexdigest(), sha.hexdigest()) != (ZIP_MD5, ZIP_SHA256):
        raise SystemExit(f"{zpath} has md5 {md5.hexdigest()} / sha256 {sha.hexdigest()}, expected {ZIP_MD5} (HEAR's) / {ZIP_SHA256}")
    log(f"{zpath.name}: md5 {ZIP_MD5} (HEAR's), sha256 {ZIP_SHA256[:16]}…")
    with zipfile.ZipFile(zpath) as z:
        infos = z.infolist()
        write_members(root, [i.filename for i in infos])
        write_file(root / "vocal_imitations.txt", z.read(TXT))
        check_txt(root)
        written = 0
        for info in included(infos):
            if present(root, info):
                continue
            write_file(staged_path(root, info), z.read(info))   # zipfile checks the CRC-32
            written += 1
        log(f"extracted {written} wavs")
    if os.environ.get("KEEP_ZIP", "1") != "1":
        zpath.unlink()
        log(f"removed {zpath} (KEEP_ZIP=0)")


def main() -> int:
    root_env = os.environ.get("ROOT")
    if not root_env:
        import subprocess

        root_env = subprocess.run([sys.executable, "-m", "yavih", "config", "get", "vocal_imitations.media_root"],
                                  check=True, capture_output=True, text=True).stdout.strip()
    root = Path(root_env)
    root.mkdir(parents=True, exist_ok=True)
    mode = os.environ.get("MODE", "range")
    if mode not in ("range", "zip"):
        raise SystemExit(f"MODE={mode}: use range (default) or zip")
    log(f"root {root}, MODE={mode}")
    (stage_range if mode == "range" else stage_zip)(root)
    wavs = sorted((root / "included").glob("*.wav"))
    log(f"DONE: {len(wavs)} wavs under {root / 'included'} ({sum(p.stat().st_size for p in wavs) / 1e9:.2f} GB)")
    return 0 if len(wavs) == N_INCLUDED else 1


if __name__ == "__main__":
    sys.exit(main())
