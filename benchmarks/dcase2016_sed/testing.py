"""``dcase2016_sed``: the folder's own synthetic stand-in and test bridges for ``yavih bench trial --synthetic``.

The stand-in keeps this folder's name, scorer (``eval.py`` and its sibling modules), metrics, protocol and output
contract over generated mixtures: one 120 s mono WAV per row at 1 kHz (a per-clip tone; the protocol fixes 120 s
clips), split into ``train``, ``valid`` and ``test``. Every clip's events are drawn from its clip id
(:func:`clip_events`): ``N_EVENTS`` events of classes among the first ``K_CLASSES``, onsets and offsets on
a 0.5 s grid, 2 to 6 s long, never overlapping.

Both bridges emit one token every ``HOP_S`` (0.5 s) at ``t = k · HOP_S / duration_s``. The oracle bridge reads the
stand-in's events from the clip id it finds by the media path (a guardrail violation allowed only under
``YAVIH_TESTING=1``): token ``k`` is the sum of the codes of the classes active at its time (HEAR's frame-label
rule), plus a little noise. The random bridge emits noise seeded by the media bytes in the same layout. Module
scope: stdlib, numpy, yaml, yavih core.
"""

from __future__ import annotations

import gzip
import hashlib
import shutil
import wave
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from yavih.bridge import ArgSpec, Bridge
from yavih.hashing import rng_seed

__all__ = ["K_CLASSES", "clip_events", "make_stand_in", "write_bridge", "OracleSedBridge", "RandomSedBridge"]

SECONDS, RATE = 120.0, 1000
HOP_S = 0.5
N_TOKENS = int(SECONDS / HOP_S)
K_CLASSES = 4  # classes the synthetic events use (of the real 11)
N_EVENTS = 6
C = 11
LABELS = ("clearthroat", "cough", "doorslam", "drawer", "keyboard", "keys", "knock", "laughter", "pageturn", "phone", "speech")
_NOISE = 0.05
#: the stand-in's valid split size (the trial's n_train / n_eval size train / test)
N_VAL = 12


def clip_events(clip_id: str) -> list[tuple[float, float, int]]:
    """``[(onset_s, offset_s, class)]`` of a stand-in clip, drawn from its id: ``N_EVENTS`` events in distinct 15 s
    slots (never overlapping), onsets and offsets on a 0.5 s grid, each 2 to 6 s long, of classes among the first
    ``K_CLASSES``."""
    rng = np.random.default_rng(rng_seed(f"dcase2016_sed-synth-events:{clip_id}"))
    slots = np.sort(rng.choice(np.arange(0, 110, 15), size=N_EVENTS, replace=False), kind="stable")
    out = []
    for s in slots:
        on = float(s) + 0.5 * int(rng.integers(0, 10))
        off = on + 0.5 * int(rng.integers(4, 13))
        out.append((on, off, int(rng.integers(0, K_CLASSES))))
    return out


def _cell(events: list[tuple[float, float, int]]) -> str:
    return ";".join(f"{a:.2f}:{b:.2f}:{LABELS[c]}" for a, b, c in events)


def _write_clip(path: Path, index: int) -> None:
    """A 120 s mono 16-bit WAV at 1 kHz: a per-clip tone."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(SECONDS * RATE)) / RATE
    pcm = (0.3 * np.sin(2 * np.pi * (50 + 3 * index) * t) * 32767).astype("<i2")
    tmp = path.with_name(path.name + ".part")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    tmp.replace(path)


def make_stand_in(work: str | Path, real: Any, *, n_eval: int, n_train: int, media_root: str | Path | None = None) -> Path:
    """Write ``<work>/dcase2016_sed``: the stand-in over ``n_train`` train, ``N_VAL`` valid and ``n_eval`` test clips
    (the real folder's yaml with the manifest, budget, media root and input contract replaced), its ``eval.py`` and
    sibling modules copied."""
    real_dir = Path(real.folder)
    y_real = yaml.safe_load((real_dir / "benchmark.yaml").read_text(encoding="utf-8"))
    name = str(y_real["name"])
    dst = Path(work) / name
    media = Path(media_root) if media_root is not None else Path(work) / "media" / name
    classes_csv = (real_dir / "classes.csv").read_bytes()
    header = ["clip_id", "split", "labels", "rel_audio", "events"]
    rows, index = [], 0
    for split, n in (("train", int(n_train)), ("valid", N_VAL), ("test", int(n_eval))):
        for i in range(n):
            cid = f"{split}_{i:04d}"
            rel = f"sound/{cid}.wav"
            if not (media / rel).is_file():
                _write_clip(media / rel, index)
            index += 1
            ev = clip_events(cid)
            rows.append([cid, split, ";".join(LABELS[c] for c in sorted({c for _, _, c in ev})), rel, _cell(ev)])
    data = ("\n".join(",".join(r) for r in [header] + rows) + "\n").encode("utf-8")
    sha = hashlib.sha256(data).hexdigest()
    counts = {s: sum(1 for r in rows if r[1] == s) for s in ("train", "valid", "test")}
    y = dict(y_real)
    y.update({
        "title": f"{y_real['title']} (synthetic stand-in)", "aliases": [],
        "changelog": [{"version": y_real["protocol_version"], "date": "2026-12-17", "reason": "Synthetic stand-in (testing.py).", "invalidates": False}],
        "source": {"kind": "derived", "urls": [], "licence": "synthetic", "bytes": 0, "sha256": {}, "notes": "testing.py"},
        "budget": {"clips": counts, "media_gb": 0.0, "extract_min_per_1k_clips_ref": 0.1, "probe_minutes_ref": {name: 1}},
        "splits": {**y_real["splits"]},
        "data": {"roots": {"media_root": {"default": str(media), "description": "synthetic 120 s wavs"}}, "tar_index": None, "derived": {}},
        "input_contract": {"handed_over": {"audio": "the synthetic wav as stored (120 s, 1 kHz, mono, 16-bit PCM tone)"},
                           "info": {"audio": ["duration_s", "sample_rate", "n_samples", "channels", "container", "bytes"]},
                           "facts": list(y_real["input_contract"]["facts"]), "materialize": None},
    })
    y.pop("obtain", None)
    y["manifest"] = {**y_real["manifest"], "sha256": sha, "classes_sha256": hashlib.sha256(classes_csv).hexdigest(),
                     "columns": {"rel_audio": {"type": "str", "role": "media", "stream": "audio"}, "events": {"type": "str", "role": "label_aux"}},
                     "upstream": {"source": "testing.py", "sha256": sha, "rows": len(rows), "note": "all rows synthetic", "upstream_files": {},
                                  "curation": {"total_upstream": len(rows), "per_split": {s: {"listed": n, "staged": n, "missing": 0} for s, n in counts.items()},
                                               "excluded": {}}}}
    y["metrics"] = {**y_real["metrics"], "bootstrap": {"samples": 200, "seed": 0}}
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "manifest.csv.gz").write_bytes(gzip.compress(data, mtime=0))
    (dst / "classes.csv").write_bytes(classes_csv)
    (dst / "benchmark.yaml").write_text(yaml.safe_dump(y, sort_keys=False, width=120, allow_unicode=True), encoding="utf-8")
    (dst / "README.md").write_text(f"# {name} (synthetic stand-in)\n\nWritten by the folder's `testing.py`.\n", encoding="utf-8")
    for f in real_dir.glob("*.py"):
        if f.name not in ("make_manifest.py", "bridge_template.py", "testing.py"):
            shutil.copy2(f, dst / f.name)
    return dst


# ----------------------------------------------------------------------------- the test bridges


def _codebook(D: int) -> np.ndarray:  # noqa: N803
    rng = np.random.default_rng(rng_seed(f"dcase2016_sed-synth-codebook:{C}:{D}"))
    return rng.choice(np.array([-1.0, 1.0]), size=(C, D))


class _SedBridgeBase(Bridge):
    """One audio token every 0.5 s of the 120 s track, at ``t = k · 0.5 s / duration_s``.

    Preprocessing source:
        none: a synthetic fixture; it runs no model, so there is no preprocessing to paste.
    """

    batch_size = 4
    dtype = "float32"
    pos_mode = "per_sample"
    streams = ("audio",)
    D = 32
    model_name = "dcase2016-sed-synth"
    bench_folder: str | None = None
    ARGS = {"reading": ArgSpec(type=str, default="a", choices=("a",), help="the stand-in serves the a reading")}

    def _input(self) -> dict:
        from yavih.media.decode import decoder_info

        return {"audio": {"temporal": {"rule": "full", "max_s": SECONDS, "pad_to_s": SECONDS},
                          "front_end": {"sample_rate": RATE, "resample": "none", "features": "none (test bridge)", "channels": "mono", "hop_s": HOP_S},
                          "norm": {"source": "none: a synthetic test bridge"}, "decoder": decoder_info("audio")}}

    def describe(self) -> dict:
        return {"weights_sha256": hashlib.sha256(f"{self.model_name}:{self.D}".encode()).hexdigest(), "weights_ref": "dcase2016_sed testing.py",
                "dtype": self.dtype, "batch_size": self.batch_size, "streams": list(self.streams), "pos_mode": self.pos_mode,
                "model": self.model_name, "reading": "a", "layer": 0, "pooling": "none", "views": 1, "input": self._input(),
                "precision": {"autocast": None, "matmul_precision": "highest", "allow_tf32": False, "deterministic": True},
                "args": dict(self.args), "N": N_TOKENS, "D": self.D}

    def prepare(self, sample: Any) -> dict:
        from yavih.media import decode, rules

        a = sample.streams["audio"]
        ranges, (pl, pr) = rules.audio_ranges(self._input()["audio"]["temporal"], a.info)
        data, _ = decode.audio(a, ranges)
        return {"dur": float(a.info["duration_s"]), "used": {"samples": [[int(lo), int(hi)] for lo, hi in ranges], "pad": [int(pl), int(pr)]},
                "digest": hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()}

    def _pos(self, p: dict) -> np.ndarray:
        pos = np.full((N_TOKENS, 4), -1.0, dtype=np.float32)
        pos[:, 0] = 0
        pos[:, 1] = np.arange(N_TOKENS) * HOP_S / p["dur"]
        return pos

    def _feat(self, sample: Any, p: dict) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def encode(self, samples: list) -> tuple[Any, Any, list[dict]]:
        feats, pos, used = [], [], []
        for s in samples:
            p = s.prepared
            feats.append(self._feat(s, p))
            pos.append(self._pos(p))
            used.append({"audio": p["used"]})
        return np.stack(feats).astype(self.dtype), np.stack(pos), used


class OracleSedBridge(_SedBridgeBase):
    """Token ``k`` carries the codes of the classes active at ``k · 0.5 s`` (start <= t < end)."""

    model_name = "dcase2016-sed-oracle"

    def __init__(self, bench: Any, args: dict | None = None) -> None:
        super().__init__(bench, args)
        folder = Path(self.bench_folder) if self.bench_folder else Path(bench.folder)
        with gzip.open(folder / "manifest.csv.gz", "rt", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        head = lines[0].split(",")
        self._by_media = {}
        for line in lines[1:]:
            r = dict(zip(head, line.split(","), strict=True))
            self._by_media[r["rel_audio"]] = r["clip_id"]
        self.codebook = _codebook(self.D)

    def _clip_id(self, sample: Any) -> str:
        for st in sample.streams.values():
            path = getattr(st, "_real_path", None) or getattr(st, "path", None)
            if path:
                hit = self._by_media.get("/".join(Path(path).parts[-2:]))
                if hit is not None:
                    return hit
        raise KeyError("oracle: the clip's media is not in the stand-in manifest")

    def _feat(self, sample: Any, p: dict) -> np.ndarray:
        cid = self._clip_id(sample)
        out = np.zeros((N_TOKENS, self.D))
        t = np.arange(N_TOKENS) * HOP_S
        for a, b, c in clip_events(cid):
            out[(t >= a) & (t < b)] += self.codebook[c]
        noise = _NOISE * np.random.default_rng(rng_seed(f"dcase2016_sed-synth-noise:{cid}")).standard_normal(out.shape)
        return out + noise


class RandomSedBridge(_SedBridgeBase):
    """Noise seeded by the clip's samples, in the oracle's layout."""

    model_name = "dcase2016-sed-random"

    def _feat(self, sample: Any, p: dict) -> np.ndarray:
        return np.random.default_rng(rng_seed(f"dcase2016_sed-synth-random:{p['digest']}")).standard_normal((N_TOKENS, self.D))


_BRIDGE_FILE = '''"""Synthetic {kind} bridge of the dcase2016_sed stand-in (written by the folder's testing.py)."""

import importlib.util as _ilu

_spec = _ilu.spec_from_file_location("dcase2016_sed_testing_{tag}", {testing!r})
_t = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_t)


class {cls}(_t.{base}):
    """The {kind} test bridge.

    Preprocessing source:
        none: a synthetic fixture ({kind}); it runs no model, so there is no preprocessing to paste.
    """

    D = {D}
    bench_folder = {folder!r}
'''


def write_bridge(path: str | Path, kind: str, *, D: int, bench_folder: str | Path) -> Path:  # noqa: N803
    """The stand-in's ``oracle`` / ``random`` bridge file at ``path``."""
    bases = {"oracle": "OracleSedBridge", "random": "RandomSedBridge"}
    if kind not in bases:
        raise ValueError(f"write_bridge: kind must be one of {sorted(bases)}, got {kind!r}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    me = str(Path(__file__).resolve())
    path.write_text(_BRIDGE_FILE.format(kind=kind, cls=f"{kind.capitalize()}Bridge", base=bases[kind], testing=me,
                                        tag=hashlib.sha256(me.encode()).hexdigest()[:12], D=int(D), folder=str(Path(bench_folder).resolve())),
                    encoding="utf-8")
    return path
