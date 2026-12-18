"""Bridge skeleton for the ``minds14_intent`` benchmark (MInDS-14 spoken intent detection, MAEB's 12 languages).

Copy this file next to your model code, fill every ``TODO``, then run
``yavih bridge check <file> --bench minds14_intent --out minds14_intent.profile.json`` before any extraction
(``--synthetic`` instead of ``--out`` smoke-tests it before any data is staged). An unfilled copy fails
bridge check: E_TEMPLATE_UNFILLED / E_CONSTANT_FEATURES. A bridge file serves one benchmark; each matrix
entry (file + args) is one reading of one model. Read ``setup.md`` ("Input contract", "Output contract",
"Gotchas") first.

Preprocessing source of the model (paste the model's own audio front end VERBATIM here, with the
repository, commit and file:line it came from; ``describe()["input"]["audio"]`` must match it line by line):

    TODO (e.g. `Wav2Vec2FeatureExtractor(do_normalize=True)`: x = (x - mean(x)) / sqrt(var(x) + 1e-7) per clip,
    sampling_rate 16000; then how the model's frame sequence becomes the returned tokens)

What the reader hands you per sample (setup.md "Input contract"):

* ``sample.streams["audio"]`` — the ONLY stream, a ``RawStream`` over the stored MInDS-14 wav: ``path``,
  ``bytes()``, ``open()`` (seekable; soundfile reads it). It is 8 kHz speech stored as G.711 mu-law
  (soundfile decodes it to float). Nothing is decoded, resampled, trimmed or padded for you.
* ``stream.info`` (guaranteed keys): ``duration_s`` (1.37 to 67.9 s, median 8.3 s; it varies per clip),
  ``sample_rate`` 8000, ``n_samples``, ``channels`` 1, ``container`` "wav", ``bytes``. Use these facts, never a
  hard-coded constant.
* ``sample.meta == {"facts": {}}``: MInDS-14 has no label facts. Never let ``row``, ``clip_id`` or ``split``
  (the language and fold) change what you compute: ``bridge check`` scrambles them.
* Folds: the extractor runs this bridge once per split ``"cs_cz_f0"`` … ``"zh_cn_f4"`` (12 languages × 5 folds) and
  60 probes reuse the features; your features must not depend on the split or on the batch a clip lands in.

The defaults here follow MAEB (mteb @ 9ce1378a8cc2c92d68a8caf54f138f79de02cba7). The task sets no clip length:
each model's wrapper decides the length it encodes (``max_audio_length_seconds``: its wav2vec2 wrapper the whole
clip, its Whisper wrapper the first 30 s). The default here is the wav2vec2 wrapper's whole clip (no cut, no padding;
``TEMPORAL = {"rule": "full", "max_s": None, "pad_to_s": None}``), resampled to the model's rate per clip with
``torchaudio.transforms.Resample(orig_freq, new_freq)`` at its defaults (``mteb/models/modality_collators.py``
``AudioCollator.resample_audio``, which also truncates when a wrapper sets a cap), and MAEB's wrappers mean-pool
the last hidden state over the clip's frames (``mteb/models/model_implementations/wav2vec2_models.py``). Here the
frames of the whole clip are average-pooled into ``n_tokens`` equal time bins (``N = n_tokens``; ``n_tokens=1`` is MAEB's mean
pooling). These are model-side choices, not the protocol: change them (and declare them) when your model's own
recipe differs.

Everything model-side is YOUR decision and is declared in ``describe()["input"]`` (recorded with every
number, never part of what makes numbers comparable): which samples (temporal rule), resampling, padding,
front end, normalization constants, decoder.

Guardrails: instance-wise extraction (no batch or dataset statistics, no padding to the batch maximum,
normalization constants from the model's own pretraining recipe; per-clip statistics only when they ARE
the model's own recipe, then declared in ``norm`` with their ``source``); one deterministic view; no cross-sample state; frozen weights, ``.eval()``;
fixed ``N`` and ``D``; no network and no writes outside the run directory inside ``encode``.

Gotchas (setup.md "Gotchas") — each passes validation and silently changes the number:

* **8 kHz.** Most speech models are trained at 16 kHz: resample every clip (per clip, deterministic) and declare
  the resampler. Feeding 8 kHz samples to a 16 kHz model as they are doubles the pitch and the speed (the model
  hears the clip an octave up, in half the time); nothing fails.
* **Variable length, up to 68 s.** Run one clip per forward pass (or pad within a batch with an attention mask the
  model honours); never pad every clip to the batch maximum. Return the same ``N`` for every clip: pool the frames
  into ``n_tokens`` bins, never truncate to the shortest clip.
* Do not cut a fixed window (say the first 10 s) unless that IS your model's recipe: then declare a ``full`` rule
  with ``max_s`` or a ``span`` rule. About 5 % of the clips are longer than 30 s.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from yavih.bridge import ArgSpec, Bridge


class Minds14IntentBridge(Bridge):
    name = "TODO-model-minds14_intent"   # optional label of this file, recorded only
    batch_size = 8
    dtype = "float16"               # "float16" | "float32" — what encode() returns
    pos_mode = "none"               # clf needs no pos (output_contract.requires.pos == []); "per_sample" + _time_pos() is allowed
    streams = ("audio",)            # stream tags used in pos; the benchmark's only stream
    ARGS = {  # every --arg k=v; echoed in describe()["args"]
        "layer": ArgSpec(type=int, default=-1, help="the tap (-1 = last block)"),
        "n_tokens": ArgSpec(type=int, default=8, help="time bins the clip's frames are average-pooled into (1 = MAEB's mean pooling)"),
    }

    # audio temporal rule (closed vocabulary; validate re-evaluates it on every row's info):
    #   {"rule": "full", "max_s": None, "pad_to_s": None}   the whole stored clip, nothing added (MAEB's wav2vec2 wrapper; default here)
    #   {"rule": "full", "max_s": 30.0, "pad_to_s": None}   the first 30 s at most (a model with a length limit)
    #   {"rule": "span", "start_s": "centre", "length_s": 10.0, "pad": "zeros"}   a centred 10 s cut
    #   {"rule": "custom", "description": "..."}            anything else: a legitimate opt-out,
    #                                                       noted by validate (N_RULE_CUSTOM), never penalized
    TEMPORAL: dict = {"rule": "full", "max_s": None, "pad_to_s": None}   # TODO: the whole clip by default (MAEB's wav2vec2 wrapper)

    def __init__(self, bench: Any, args: dict | None = None) -> None:
        super().__init__(bench, args)
        self.layer = int(self.args["layer"])   # parsed + defaulted by Bridge.__init__ from ARGS
        self.n_tokens = int(self.args["n_tokens"])
        # TODO: load the model and its weights BEFORE the first sample; call .eval() YOURSELF (run_extract
        # refuses any torch.nn.Module left in training mode: E_TRAIN_MODE). Raise
        # yavih.NotApplicable("...") here if the model cannot take audio (a video-only model).
        self.model = None
        self.model_sr = 16000            # TODO: the model's sample rate (every clip is resampled 8000 -> model_sr in prepare)

    def describe(self) -> dict:
        return {
            "weights_sha256": None,  # TODO: yavih.bridge.fingerprint_state_dict(self.model); null is recorded as W_WEIGHTS_UNFINGERPRINTED
            "weights_ref": "TODO: hub id or path (provenance only)",
            "dtype": self.dtype,
            "batch_size": self.batch_size,
            "streams": list(self.streams),
            "pos_mode": self.pos_mode,
            "model": "TODO-model",  # the name all of this model's bridges use; results are filed under it ([A-Za-z0-9_.-]{1,64})
            "reading": "a",  # a | v | av: one vocabulary across benchmarks (run dir, results key and report row: model + reading)
            "layer": self.layer,
            "pooling": f"time-average into {self.n_tokens} bins",   # 1 bin = MAEB's mean pooling
            "views": 1,              # MUST be 1: one deterministic view per clip
            "input": {
                "audio": {
                    "temporal": dict(self.TEMPORAL),
                    "front_end": {   # TODO: match the pasted preprocessing source line by line
                        "sample_rate": self.model_sr,
                        "resample": "torchaudio.transforms.Resample(8000, model_sr) defaults (sinc_interp_hann, lowpass_filter_width 6), per clip (MAEB)",
                        "features": "TODO e.g. raw waveform",
                        "n_mels": None, "win_ms": None, "hop_ms": None, "dither": 0.0,
                        "channels": "mean",          # MInDS-14 is mono; say what you would do with more channels
                        "padding": "none (one clip per forward)",
                    },
                    "norm": {"mean": None, "std": None,   # TODO: the model's pretraining constants (per-clip stats only if that IS its recipe)
                             "source": "TODO repo@commit file:line"},
                    "decoder": self._decoder_info(),
                },
            },
            "precision": {"autocast": None, "matmul_precision": "highest", "allow_tf32": False, "deterministic": True},
            "args": {"layer": self.layer, "n_tokens": self.n_tokens},
        }

    @staticmethod
    def _decoder_info() -> dict:
        import soundfile as sf  # or yavih.media.decode.decoder_info() when you decode with yavih's helpers

        return {"lib": "soundfile", "version": sf.__version__, "libsndfile": sf.__libsndfile_version__}

    def _read(self, stream: Any) -> tuple[np.ndarray, int, dict]:
        """Decode exactly what TEMPORAL declares, at the native rate (8 kHz), and report it as ``used``."""
        import soundfile as sf

        # core (numpy only): the same evaluation of the declared rule that validate uses
        from yavih.media.rules import audio_ranges

        ranges, (pad_l, pad_r) = audio_ranges(self.TEMPORAL, stream.info)
        sr = int(stream.info["sample_rate"])
        parts = []
        with stream.open() as fh, sf.SoundFile(fh) as f:   # G.711 mu-law decoded to float32 by libsndfile
            assert f.samplerate == sr, (f.samplerate, sr)
            for lo, hi in ranges.tolist():
                f.seek(lo)
                parts.append(f.read(hi - lo, dtype="float32", always_2d=True))
        wav = np.concatenate(parts, axis=0).mean(axis=1)            # [L] mono
        wav = np.pad(wav, (int(pad_l), int(pad_r)))                  # zeros, as the rule declares (none by default)
        used = {"samples": [[int(lo), int(hi)] for lo, hi in ranges.tolist()], "pad": [int(pad_l), int(pad_r)]}
        return wav.astype(np.float32, copy=False), sr, used

    def _resample(self, wav: np.ndarray, sr: int) -> np.ndarray:
        """``sr`` -> ``self.model_sr``, per clip, as MAEB's AudioCollator does (torchaudio's Resample defaults)."""
        if sr == self.model_sr:
            return wav
        import torch
        import torchaudio

        out = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.model_sr)(torch.from_numpy(wav)[None])
        return out[0].numpy().astype(np.float32, copy=False)

    def prepare(self, sample: Any) -> dict:
        """One clip's CPU work, ahead of ``encode``: what this returns arrives as ``sample.prepared``."""
        # Runs in decode_workers threads ahead of encode(): per-sample decoding only, no model, no state across samples.
        wav, sr, u = self._read(sample.streams["audio"])
        wav = self._resample(wav, sr)   # the stored bytes are released after prepare(): encode() works from this dict only
        return {"wav": wav, "used": {"audio": u}}

    @staticmethod
    def _pool_bins(frames: np.ndarray, n: int) -> np.ndarray:
        """``[T, D]`` frames -> ``[n, D]``: the mean of the frames in each of ``n`` equal time bins (a bin of a clip
        shorter than ``n`` frames takes its nearest frame)."""
        t = frames.shape[0]
        edges = np.linspace(0, t, n + 1)
        out = []
        for i in range(n):
            lo, hi = int(np.floor(edges[i])), int(np.ceil(edges[i + 1]))
            hi = max(hi, lo + 1)
            out.append(frames[min(lo, t - 1):min(hi, t)].mean(axis=0))
        return np.stack(out)

    def encode(self, samples: list) -> tuple[Any, Any | None, list[dict]]:
        waves = [s.prepared["wav"] for s in samples]   # what prepare() returned, per sample
        used = [s.prepared["used"] for s in samples]
        # Clips differ in length: run the model ONE clip at a time (run_extract wraps encode in
        # torch.inference_mode()), take the tap `self.layer`, then pool the clip's frames into n_tokens bins.
        feats = []
        for wav in waves:
            _ = wav
            frames = np.zeros((1, 1), dtype=np.float32)  # TODO replace: the model's [T, D] frames of this clip
            feats.append(self._pool_bins(frames, self.n_tokens))
        return np.stack(feats), None, used

    def profile(self) -> dict | None:
        return None  # optional: {"peak_gpu_gb": float}
