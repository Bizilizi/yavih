"""Synthetic stand-in and test bridges of ``intphys2019`` for ``yavih bench trial --synthetic``.

Every synthetic quadruplet follows the object-permanence design of the real block O1 on 16-frame, 32 x 32 movies at
15 fps (lossless FFV1 in Matroska, as the real folder hands over): a white square on a gray background (a shade and a
position of its own). Movie ``A`` shows the square throughout and ``B`` never (both possible); ``C`` shows it until frame ``t0``
and then not, ``D`` not until ``t0`` and then yes (both impossible). ``A`` and ``C`` share their first ``t0`` frames, so
they are one pair, ``B`` and ``D`` the other. The movies of a quadruplet are stored in a seeded order (the real
archive is shuffled too), and the quadruplets cycle over the blocks O1, O2, O3 so every metric is computed.

The oracle bridge decodes each movie on its own and returns its surprise ``[2, 7]``: windows of 4 frames with stride
2, the number of times the square appears or vanishes inside the window plus a small term per context row and movie
(the brightness of its first and last frame), so a
possible movie is never surprising and an impossible one is around ``t0``. The random bridge returns noise seeded by
the movie's bytes. Module scope: stdlib, numpy, yaml, yavih core; writing and decoding media needs PyAV.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from yavih.bridge import Bridge
from yavih.freeze import csv_bytes
from yavih.hashing import rng_seed

__all__ = ["make_stand_in", "bridge_source", "OracleSurpriseBridge", "RandomSurpriseBridge"]

FPS, SIZE, N_FRAMES = 15, 32, 16
SQUARE = 8
GRAY, WHITE = 96, 255   # GRAY: the threshold's reference; backgrounds take 40 .. 159
WINDOW, STRIDE = 4, 2
CONTEXTS = 2
BLOCKS = ("O1", "O2", "O3")
#: movie kind -> (square shown before t0, square shown from t0 on, possible)
KINDS = {"A": (True, True, 1), "B": (False, False, 1), "C": (True, False, 0), "D": (False, True, 0)}
PAIRS = {"A": "a", "C": "a", "B": "b", "D": "b"}


def _frames(kind: str, t0: int, pos: tuple[int, int], gray: int) -> np.ndarray:
    before, after, _ = KINDS[kind]
    out = np.full((N_FRAMES, SIZE, SIZE, 3), gray, dtype=np.uint8)
    y, x = pos
    for t in range(N_FRAMES):
        if (before if t < t0 else after):
            out[t, y:y + SQUARE, x:x + SQUARE] = WHITE
    return out


def _write_video(path: Path, frames: np.ndarray) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w", format="matroska") as c:
        v = c.add_stream("ffv1", rate=FPS)
        v.width = v.height = SIZE
        v.pix_fmt = "bgr0"
        for f in frames:
            for p in v.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(p)
        for p in v.encode(None):
            c.mux(p)


def make_stand_in(work: str | Path, real: Any, *, n_eval: int, n_train: int = 0) -> Path:
    """Write ``<work>/<real.name>``: a stand-in of the real folder over at least ``n_eval`` synthetic movies (whole
    quadruplets, at least two per block; ``n_train`` is ignored: the scorer trains nothing). It keeps the real folder's
    name, scorer, header, metrics, protocol, manifest columns, fields and output contract, copies its ``eval.py`` and
    sibling modules, and replaces the data facts (no materialization: the movies are written as videos)."""
    real_dir = Path(real.folder)
    y_real = yaml.safe_load((real_dir / "benchmark.yaml").read_text(encoding="utf-8"))
    dst = Path(work) / str(y_real["name"])
    media = Path(work) / "media" / str(y_real["name"])
    per_block = max(2, -(-int(n_eval) // (4 * len(BLOCKS))))
    header = ["clip_id", "split", "block", "quadruplet", "movie", "possible", "pair", "breaking_point", "rel_frames", "rel_video"]
    rows = []
    for s in range(per_block):
        for bi, b in enumerate(BLOCKS):
            q = f"{b}_{s + 1:02d}"
            rng = np.random.default_rng(rng_seed(f"yavih-synth-intphys2019:{q}"))
            order = list(rng.permutation(list(KINDS)))
            t0 = int(rng.integers(4, N_FRAMES - 4))
            pos = (int(rng.integers(0, SIZE - SQUARE)), int(rng.integers(0, SIZE - SQUARE)))
            gray = 40 + (7 * (len(BLOCKS) * s + bi)) % 120  # a shade of its own per quadruplet (up to 120 of them)
            first = order[0]
            for m, kind in enumerate(order, 1):
                rel = f"video/{b}/{s + 1:02d}/{m}.mkv"
                if not (media / rel).is_file():
                    _write_video(media / rel, _frames(kind, t0, pos, gray))
                same = kind == first or PAIRS[kind] == PAIRS[first]
                bp = (N_FRAMES // 2 + 1) if kind == first else ((t0 // 2) if same else 0)
                rows.append([f"{q}_{m}", "dev", b, q, m, KINDS[kind][2], f"{q}_{PAIRS[kind]}", bp, f"dev/{b}/{s + 1:02d}/{m}/scene", rel])
    n = len(rows)
    data = csv_bytes(header, rows)
    sha = hashlib.sha256(data).hexdigest()
    metrics = dict(y_real["metrics"])
    metrics.pop("notes", None)
    info = ["duration_s", "fps", "n_frames", "width", "height", "container", "bytes"]
    y = {
        "schema_version": y_real["schema_version"], "name": y_real["name"], "aliases": [], "title": f"{y_real['title']} (synthetic stand-in)",
        "capability": list(y_real.get("capability") or []), "header": y_real.get("header"), "core": y_real.get("core"),
        "scorer": y_real["scorer"], "protocol_version": y_real["protocol_version"],
        "changelog": [{"version": y_real["protocol_version"], "date": "2026-12-17", "reason": "Synthetic stand-in (intphys_synth.py).", "invalidates": False}],
        "source": {"kind": "derived", "urls": [], "licence": "synthetic", "bytes": 0, "sha256": {}, "notes": "intphys_synth.py"},
        "budget": {"clips": {"dev": n}, "media_gb": 0.0, "extract_min_per_1k_clips_ref": 0.1, "probe_minutes_ref": dict(y_real["budget"]["probe_minutes_ref"])},
        "manifest": {"file": "manifest.csv.gz", "sha256": sha, "classes": None, "classes_sha256": None, "key": "clip_id",
                     "label": {"column": None, "kind": "none"}, "columns": y_real["manifest"]["columns"],
                     "upstream": {"source": "intphys_synth.py", "sha256": sha, "rows": n, "note": "all rows synthetic", "upstream_files": {},
                                  "curation": {"total_upstream": n, "per_split": {"dev": {"listed": n, "staged": n, "missing": 0}}, "excluded": {}}}},
        "splits": {"train": [], "eval": ["dev"], "floor": [], "folds": None, "unused": [], "min_eval_coverage": 0.95},
        "fields": y_real["fields"],
        "targets": None,
        "data": {"roots": {"media_root": {"default": str(media), "description": "synthetic quadruplets"}}, "tar_index": None, "derived": {}},
        "input_contract": {"handed_over": {"video": "the synthetic movie as stored (16 frames, 32 x 32, 15 fps, FFV1 in Matroska)"},
                           "info": {"video": info}, "facts": [], "materialize": None},
        "output_contract": y_real["output_contract"], "external": [], "protocol": dict(y_real["protocol"]), "metrics": metrics,
        "readout_params": dict(y_real.get("readout_params") or {}),
    }
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "manifest.csv.gz").write_bytes(gzip.compress(data, mtime=0))
    (dst / "benchmark.yaml").write_text(yaml.safe_dump(y, sort_keys=False, width=120, allow_unicode=True), encoding="utf-8")
    (dst / "README.md").write_text(f"# {y_real['name']} (synthetic stand-in)\n\nWritten by the folder's `testing.py` (`intphys_synth.py`).\n", encoding="utf-8")
    for f in real_dir.glob("*.py"):
        if f.name not in ("make_manifest.py", "bridge_template.py", "testing.py"):
            shutil.copy2(f, dst / f.name)
    return dst


# ----------------------------------------------------------------------------- stand-in bridges


def _decode(data: bytes) -> tuple[np.ndarray, list[float]]:
    """``(uint8 [n, H, W, 3], seconds)`` of every frame."""
    import av

    frames, times = [], []
    with av.open(io.BytesIO(data)) as c:
        s = c.streams.video[0]
        for f in c.decode(s):
            frames.append(f.to_ndarray(format="rgb24"))
            times.append(float(f.pts * s.time_base) if f.pts is not None else len(times) / FPS)
    return np.stack(frames), times


def _starts(n: int) -> list[int]:
    return list(range(0, n - WINDOW + 1, STRIDE))


class _SurpriseBase(Bridge):
    """Preprocessing source:
        none: a synthetic fixture; it runs no model, so there is no preprocessing to paste.
    """

    batch_size = 2
    outputs = ("surprise",)

    def describe(self) -> dict:
        return {"model": f"synth-{type(self).__name__.lower()}", "reading": "v", "weights_sha256": None, "weights_ref": "-", "batch_size": self.batch_size,
                "views": 1, "outputs": list(self.outputs),
                "input": {"video": {"norm": {"source": "none: pixel values"}, "decoder": {"lib": "pyav", "version": "stand-in"},
                                    "temporal": {"rule": "custom", "description": "every frame; windows of 4 frames, stride 2"},
                                    "spatial": {"rule": "custom", "description": "whether the frame holds a bright square"}}},
                "precision": {"autocast": None, "matmul_precision": "highest", "allow_tf32": False, "deterministic": True},
                "args": dict(self.args)}

    def encode(self, samples: list[Any]) -> dict[str, Any]:
        res: dict[str, list[Any]] = {"surprise": [], "used": []}
        for s in samples:
            out, times = self._one(s)
            res["surprise"].append(out)
            res["used"].append({"video": {"times": times}})
        return res

    def _one(self, s: Any) -> tuple[np.ndarray, list[float]]:  # pragma: no cover - abstract
        raise NotImplementedError


class OracleSurpriseBridge(_SurpriseBase):
    """Appearances and disappearances of the square per window: the possible movies are never surprising."""

    def _one(self, s: Any) -> tuple[np.ndarray, list[float]]:
        frames, times = _decode(s.streams["video"].bytes())
        shown = (frames.reshape(len(frames), -1).max(axis=1) > (GRAY + WHITE) / 2).astype(np.int64)
        flips = np.abs(np.diff(shown))
        rows = []
        for c in range(CONTEXTS):
            # a term of the movie's own (its first and last frame's brightness), so no two movies share a surprise
            base = 0.1 + 0.01 * c + (1e-3 * float(frames[0].mean()) + 3e-4 * float(frames[-1].mean())) / 255.0
            rows.append([base + float(flips[w:w + WINDOW - 1].sum()) for w in _starts(len(frames))])
        return np.asarray(rows, dtype=np.float32), times


class RandomSurpriseBridge(_SurpriseBase):
    """Noise seeded by the movie's bytes."""

    def _one(self, s: Any) -> tuple[np.ndarray, list[float]]:
        data = s.streams["video"].bytes()
        n = int(s.streams["video"].info.get("n_frames") or N_FRAMES)
        seed = int.from_bytes(hashlib.sha256(b"intphys2019-random" + data).digest()[:8], "big")
        out = np.random.default_rng(seed).uniform(0.0, 1.0, (CONTEXTS, max(len(_starts(n)), 1))).astype(np.float32)
        return out, [0.0]


_BRIDGE_FILE = '''"""Synthetic {kind} bridge of the intphys2019 stand-in (written by the folder's testing.py)."""

import importlib.util as _ilu

_spec = _ilu.spec_from_file_location("intphys_synth_{tag}", {synth!r})
_synth = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_synth)


class {cls}(_synth.{base}):
    """The {kind} test bridge.

    Preprocessing source:
        none: a synthetic fixture ({kind}); it runs no model, so there is no preprocessing to paste.
    """
'''


def bridge_source(path: str | Path, base: str, *, kind: str, synth: str | Path) -> Path:
    """Write a bridge file at ``path`` whose one class subclasses ``base`` (a bridge class of this module), loading
    this module from ``synth`` (the stand-in folder's copy)."""
    if base not in __all__ or not base.endswith("Bridge"):
        raise ValueError(f"bridge_source: {base!r} is not a bridge of intphys_synth")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha256(str(synth).encode()).hexdigest()[:12]
    path.write_text(_BRIDGE_FILE.format(kind=kind, cls=f"{kind.capitalize()}Bridge", base=base, synth=str(Path(synth).resolve()), tag=tag),
                    encoding="utf-8")
    return path
