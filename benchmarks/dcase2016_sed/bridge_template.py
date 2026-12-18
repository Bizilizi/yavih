"""Bridge skeleton for **dcase2016_sed** (read setup.md first). Copy, rename, fill the TODOs.

``yavih bridge check <file> --bench dcase2016_sed --synthetic`` is refused with E_SYNTHETIC: the core's
synthetic check covers the core scorers only, not this folder's own scorer (setup.md "Gotchas"). Check the
bridge on the staged data instead (0.45 GB, fetched unattended; setup.md "Prepare & verify"):
``yavih bridge check <file> --bench dcase2016_sed --out <profile.json>``. An unfilled copy fails bridge check:
E_TEMPLATE_UNFILLED / E_CONSTANT_FEATURES. A bridge file serves one benchmark; each matrix entry (file + args)
is one reading of one model.

The "Preprocessing source" slot below is REQUIRED: paste the model's own input pipeline into it, and make
``describe()["input"]`` match it line by line. ``bridge check`` warns W_NO_PREPROCESSING_SOURCE while every
line of the slot still says TODO.

Preprocessing source: TODO <repo>@<commit> <file>::<function>, e.g. the model's audio feature extractor
    TODO paste the source lines: resampler and target rate, the front end (fbank / mel: n_mels, window, hop),
    TODO the window length the encoder sees and the hop between windows, padding,
    TODO normalization constants (the pretraining recipe's; never dataset statistics computed here).

What dcase2016_sed hands ``prepare`` / ``encode`` (setup.md "Input contract"): per Sample, ONE RawStream,
``audio``: one DCASE 2016 task 2 mixture, the WAV file exactly as the organisers published it (120 s, 44.1 kHz,
mono, 16-bit PCM):

    s.streams["audio"].info: duration_s (120.0), sample_rate (44 100), n_samples (5 292 000), channels (1),
                             container ("wav"), bytes (10 584 044)
    s.meta["facts"]       == {}

Nothing is decoded, resampled, cut, windowed or padded for you. The folder's scorer is HEAR 2021's: a frame-wise
classifier reads ONE embedding per timestamp and its predictions are joined into events, scored by their onsets
within 200 ms. HEAR asks a model for timestamp embeddings at a hop of at most 50 ms over the whole file; this
template reads the whole file (``full`` rule) and emits one token per HOP_S (50 ms): N = 2 400 tokens.

    feats  [B, N, D]  the same N and D for every clip
    pos    [B, N, 4]  (stream, t, y, x): t = token centre seconds / info.duration_s; y = x = -1
    used   B dicts    {"audio": {"samples": [[0, n]], "pad": [0, 0]}} (what the full rule reads)

The scorer turns each audio token into a frame at ``t * duration_s`` (rounded to 0.01 ms) and averages the tokens
that share a time (a model with several tokens per time step, such as frequency patches, gets one frame per
step). Output contract: ``requires: {pos: [t], streams: [audio], t_bins: 120}``: each of the 120 seconds must hold
a timed token; a time-pooled bridge (N = 1, or every t = -1) is ineligible.

Gotchas (setup.md "Gotchas"):
    * The hop is the time resolution of every event onset: a frame every 50 ms is HEAR's ceiling; onsets are
      scored within 200 ms, and the decoder median-filters over 250 ms and drops events shorter than 125 ms.
    * Report ``t`` per token from the samples it covers (a window's centre), never from its index alone; a model
      with a context window (e.g. 1 s windows at a 50 ms hop) puts each token at its window's centre and pads the
      file's edges as its own recipe does (declare the padding).
    * A model trained at 16 kHz or 32 kHz resamples the 44.1 kHz file itself, with its own resampler (declare it).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from yavih.bridge import ArgSpec, Bridge

# ---- TODO: the model's choices (placeholders). Every value here is declared in describe()["input"].
HOP_S = 0.05  # one token per 50 ms of media (HEAR's largest allowed timestamp hop)
CLIP_S = 120.0  # every mixture is 120 s long
N_TOKENS = int(round(CLIP_S / HOP_S))
D_PLACEHOLDER = 4  # TODO: the model's width


class Dcase2016SedBridge(Bridge):
    name = "TODO-model-dcase2016_sed"  # optional label of this file, recorded only; the model's name is describe()["model"]
    batch_size = 4
    dtype = "float16"
    pos_mode = "per_sample"
    streams = ("audio",)
    ARGS = {"layer": ArgSpec(type=int, default=-1, help="transformer block to tap (-1 = last)")}

    def __init__(self, bench: Any, args: dict) -> None:
        super().__init__(bench, args)  # bench is a BenchmarkView: no manifest, labels or splits
        # TODO: build the model, load weights BEFORE the first sample (no network during encode), .eval():
        #   self.model = build_model(...).eval().to("cuda")
        #   self._weights_sha256 = yavih.bridge.fingerprint_state_dict(self.model)
        self.model = None
        self._weights_sha256 = None

    def _input(self) -> dict:
        return {
            "audio": {
                "temporal": {"rule": "full", "max_s": CLIP_S, "pad_to_s": CLIP_S},
                "front_end": {"sample_rate": 44100, "resample": "none (TODO: the model's resampler and rate)",
                              "features": f"TODO (placeholder: log mean power per {HOP_S} s hop)", "channels": "mono (the file is mono)",
                              "window_s": HOP_S, "hop_s": HOP_S},
                "norm": {"mean": None, "std": None, "source": "TODO: <repo>@<commit> <file> (pretraining recipe)"},
                "decoder": _decoder_info(),
            }
        }

    def describe(self) -> dict:
        return {
            "weights_sha256": self._weights_sha256,
            "weights_ref": "TODO: path or hub id (provenance only, not hashed)",
            "dtype": self.dtype,
            "batch_size": self.batch_size,
            "streams": list(self.streams),
            "pos_mode": self.pos_mode,
            "reading": "a",
            "model": "TODO-model",
            "layer": self.args["layer"],
            "pooling": "none",  # keep the time axis: a pooled set is ineligible
            "views": 1,
            "input": self._input(),
            "precision": {"autocast": None, "matmul_precision": "highest", "allow_tf32": False, "deterministic": True},
            "args": dict(self.args),
        }

    def prepare(self, sample: Any) -> dict:
        """Decode the whole WAV (120 s of mono 44.1 kHz: 21 MB as float32) and reduce it to per-hop model input."""
        from yavih.media import decode, rules

        a = sample.streams["audio"]
        ranges, (pad_l, pad_r) = rules.audio_ranges(self._input()["audio"]["temporal"], a.info)
        data, sr = decode.audio(a, ranges)  # float32 [L, channels] at the native rate; TODO: or the model's own loader
        wav = np.asarray(data, dtype=np.float32).mean(axis=1)  # mono already: one channel
        lo, hi = int(ranges[0][0]), int(ranges[0][1])
        hop = int(round(HOP_S * sr))
        return {"x": self._front_end(wav, hop), "sr": sr, "hop": hop, "lo": lo, "hi": hi,
                "used": {"samples": [[lo, hi]], "pad": [int(pad_l), int(pad_r)]}}

    def encode(self, samples: list) -> tuple[Any, Any, list[dict]]:
        feats, pos, used = [], [], []
        for s in samples:
            p = s.prepared
            tok = self._model(p["x"])  # [n_hops, D]
            n = min(len(tok), N_TOKENS)
            dur = float(s.streams["audio"].info["duration_s"])
            f = np.zeros((N_TOKENS, tok.shape[1]), np.float32)
            f[:n] = tok[:n]
            t = np.full(N_TOKENS, -1.0, np.float32)
            starts = p["lo"] + np.arange(n) * p["hop"]
            centres = (starts + np.minimum(starts + p["hop"], p["hi"])) / 2 / p["sr"]  # centre of the samples each token covers
            t[:n] = np.clip(centres / dur, 0.0, 1.0)
            ps = np.full((N_TOKENS, 4), -1.0, np.float32)
            ps[:, 0] = 0.0  # stream index of "audio"
            ps[:, 1] = t
            feats.append(f)
            pos.append(ps)
            used.append({"audio": p["used"]})
        return np.stack(feats).astype(self.dtype), np.stack(pos), used

    # ---- TODO: replace both with the model (frozen, under the inference_mode run_extract sets up).

    @staticmethod
    def _front_end(wav: np.ndarray, hop: int) -> np.ndarray:
        """Placeholder: log mean power per hop → ``[n_hops, 1]`` (the last partial hop included)."""
        n = int(math.ceil(len(wav) / hop))
        w = np.zeros(n * hop, np.float64)
        w[: len(wav)] = wav
        return np.log(np.mean(w.reshape(n, hop) ** 2, axis=1) + 1e-10).astype(np.float32)[:, None]

    def _model(self, x: np.ndarray) -> np.ndarray:
        """Placeholder: the front-end value and its first difference, zero-padded to ``D_PLACEHOLDER``."""
        d = np.diff(x[:, 0], prepend=x[0, 0])[:, None]
        return np.concatenate([x, d, np.zeros((len(x), D_PLACEHOLDER - 2), np.float32)], axis=1)

    def profile(self) -> dict | None:
        return None


def _decoder_info() -> dict:
    try:
        from yavih.media.decode import decoder_info

        return decoder_info("audio")
    except Exception:  # noqa: BLE001 — TODO: {"lib": ..., "version": ...} of the decoder you use
        return {"lib": "TODO", "version": "TODO"}
