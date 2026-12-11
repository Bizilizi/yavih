"""Bridge skeleton for the ``urbansound8k`` benchmark.

Copy this file next to your model code, fill every ``TODO``, then run
``yavih bridge check <file> --bench urbansound8k --out urbansound8k.profile.json`` before any extraction
(``--synthetic`` instead of ``--out`` smoke-tests it before any data is staged). An unfilled copy fails
bridge check: E_TEMPLATE_UNFILLED / E_CONSTANT_FEATURES. A bridge file serves one benchmark; each matrix
entry (file + args) is one reading of one model. Read ``setup.md`` ("Input contract", "Output contract",
"Gotchas") first.

Preprocessing source of the model (paste the model's own audio front end VERBATIM here, with the
repository, commit and file:line it came from; ``describe()["input"]["audio"]`` must match it line by line):

    TODO (e.g. `torchaudio.compliance.kaldi.fbank(wav16k, htk_compat=True, sample_frequency=16000,
    use_energy=False, window_type="hanning", num_mel_bins=128, dither=0.0, frame_shift=10)`, then the
    model's PRETRAINING-DATASET mean/std, then how the model's input length is reached: pad the clip to
    the 4 s maximum of the corpus, or to the model's own 10 s / 1024 frames ...)

What the reader hands you per sample (setup.md "Input contract"):

* ``sample.streams["audio"]`` — the ONLY stream, a ``RawStream`` over the stored wav: ``path``,
  ``bytes()``, ``open()`` (seekable; soundfile / torchaudio / PyAV accept it). Nothing is decoded,
  resampled, trimmed, padded or down-mixed for you.
* ``stream.info`` (guaranteed keys): ``duration_s``, ``sample_rate``, ``n_samples``, ``channels``,
  ``container`` "wav", ``bytes``. UrbanSound8K keeps the Freesound originals' format: the sample rate,
  the channel count, the sample format and the duration (many clips under 4 s, 8 up to 4.04 s) DIFFER from clip
  to clip. Read them from ``info`` on every clip, never from a constant.
* ``sample.meta == {"facts": {}}``: UrbanSound8K has no label facts. Never let ``row``, ``clip_id`` or
  ``split`` (the fold) change what you compute: ``bridge check`` scrambles them.
* Folds: the extractor runs this bridge once per fold split ``"1"…"10"`` and ten probes reuse the
  features; your features must not depend on the fold or on the batch a clip lands in.

Everything model-side is YOUR decision and is declared in ``describe()["input"]`` (recorded with every
number, never part of what makes numbers comparable): which samples (temporal rule), resampling,
down-mixing, padding, front end, normalization constants, decoder.

Guardrails: instance-wise extraction (no batch or dataset statistics, no padding to the batch maximum,
normalization constants from the model's own pretraining recipe; per-clip statistics only when they ARE
the model's own recipe, then declared in ``norm`` with their ``source``); one deterministic view; no cross-sample state; frozen weights, ``.eval()``;
fixed ``N`` and ``D``; no network and no writes outside the run directory inside ``encode``.

Gotchas (setup.md "Gotchas") — each passes validation and silently changes the number:

* **Variable length.** Clips last from a fraction of a second up to 4.04 s. A fixed ``N`` needs a fixed
  model input (pad every clip to one length, ``{"rule": "full", "max_s": 4.0, "pad_to_s": 4.0}`` is the
  default here and is checked) or pooling over a variable token count. Any other fill (repeat, loop) is a
  ``custom`` rule with a description. Never pad to the batch maximum.
* **Variable sample rate and channels.** Resample every clip from ITS ``info["sample_rate"]`` to the model
  rate and down-mix its channels yourself, per clip, and declare both; never assume 44.1 kHz or mono.
* Normalize as the model was pretrained: its own constants; per-clip statistics (even over the padded
  buffer) only when that IS its recipe, declared in ``norm``; never batch or dataset statistics.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from yavih.bridge import ArgSpec, Bridge


class Urbansound8kBridge(Bridge):
    name = "TODO-model-urbansound8k"   # optional label of this file, recorded only
    batch_size = 32
    dtype = "float16"               # "float16" | "float32" — what encode() returns
    pos_mode = "none"               # clf needs no pos (output_contract.requires.pos == []); durations vary, so "constant" pos is not legal here
    streams = ("audio",)            # stream tags used in pos; the benchmark's only stream
    ARGS = {"layer": ArgSpec(type=int, default=-1, help="the tap (-1 = last block)")}  # every --arg k=v; echoed in describe()["args"]

    # audio temporal rule (closed vocabulary; validate re-evaluates it on every row's info):
    #   {"rule": "full", "max_s": 4.0, "pad_to_s": 4.0}     the whole stored clip, right zero-padded to 4 s (default here); the 8 ADPCM clips that decode 8 to 37 ms over 4 s lose that tail
    #   {"rule": "full", "max_s": 10.0, "pad_to_s": 10.0}   whole clip, right zero-padded to 10 s (AST/BEATs style)
    #   {"rule": "full", "max_s": None, "pad_to_s": None}   the whole clip, nothing added (only with pooling over a
    #                                                       variable token count to a fixed N)
    #   {"rule": "custom", "description": "..."}            anything else (repeat padding): a legitimate opt-out,
    #                                                       noted by validate (N_RULE_CUSTOM), never penalized
    TEMPORAL: dict = {"rule": "full", "max_s": 4.0, "pad_to_s": 4.0}   # TODO

    def __init__(self, bench: Any, args: dict | None = None) -> None:
        super().__init__(bench, args)
        self.layer = int(self.args["layer"])   # parsed + defaulted by Bridge.__init__ from ARGS
        # TODO: load the model and its weights BEFORE the first sample; call .eval() YOURSELF (run_extract
        # refuses any torch.nn.Module left in training mode: E_TRAIN_MODE). Raise
        # yavih.NotApplicable("...") here if the model cannot take audio (a video-only model).
        self.model = None
        self.model_sr = 16000            # TODO: the model's sample rate (resample each clip's own rate -> model_sr)
        self.n_t, self.n_f = 1, 1        # TODO: the model's time × frequency token grid (n_t * n_f == N)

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
            "pooling": "none",       # "none" keeps [N, D] tokens for the attentive probe; "mean"/"cls" give N = 1
            "views": 1,              # MUST be 1: one deterministic view per clip
            "input": {
                "audio": {
                    "temporal": dict(self.TEMPORAL),
                    "front_end": {   # TODO: match the pasted preprocessing source line by line
                        "sample_rate": self.model_sr,
                        "resample": "TODO e.g. torchaudio.functional.resample(sinc_interp_hann, lowpass_filter_width 6), from each clip's own rate",
                        "features": "TODO e.g. kaldi_fbank",
                        "n_mels": None, "win_ms": None, "hop_ms": None, "dither": 0.0,
                        "channels": "mean",          # UrbanSound8K holds mono and stereo clips: the down-mix is yours
                    },
                    "norm": {"mean": None, "std": None,   # TODO: the model's pretraining constants (per-clip stats only if that IS its recipe)
                             "source": "TODO repo@commit file:line"},
                    "decoder": self._decoder_info(),
                },
            },
            "precision": {"autocast": None, "matmul_precision": "highest", "allow_tf32": False, "deterministic": True},
            "args": {"layer": self.layer},
        }

    @staticmethod
    def _decoder_info() -> dict:
        import soundfile as sf  # or yavih.media.decode.decoder_info() when you decode with yavih's helpers

        return {"lib": "soundfile", "version": sf.__version__, "libsndfile": sf.__libsndfile_version__}

    def _read(self, stream: Any) -> tuple[np.ndarray, int, dict]:
        """Decode exactly what TEMPORAL declares, at the clip's native rate, down-mixed to mono, and report it
        as ``used`` (native-rate samples)."""
        import soundfile as sf

        # core (numpy only): the same evaluation of the declared rule that validate uses
        from yavih.media.rules import audio_ranges

        ranges, (pad_l, pad_r) = audio_ranges(self.TEMPORAL, stream.info)
        sr = int(stream.info["sample_rate"])
        parts = []
        with stream.open() as fh, sf.SoundFile(fh) as f:
            assert f.samplerate == sr, (f.samplerate, sr)
            for lo, hi in ranges.tolist():
                f.seek(lo)
                parts.append(f.read(hi - lo, dtype="float32", always_2d=True))
        wav = np.concatenate(parts, axis=0).mean(axis=1)            # [L] mono (channel mean)
        wav = np.pad(wav, (int(pad_l), int(pad_r)))                  # zeros, as the rule declares
        used = {"samples": [[int(lo), int(hi)] for lo, hi in ranges.tolist()], "pad": [int(pad_l), int(pad_r)]}
        return wav.astype(np.float32, copy=False), sr, used

    def prepare(self, sample: Any) -> dict:
        """One clip's CPU work, ahead of ``encode``: what this returns arrives as ``sample.prepared``."""
        # Runs in decode_workers threads ahead of encode(): per-sample decoding only, no model, no state across samples.
        wav, sr, u = self._read(sample.streams["audio"])
        # TODO: resample sr (this clip's own rate: 8 to 192 kHz in UrbanSound8K) -> self.model_sr here, per clip and
        # deterministic, so that every clip reaches the model at one rate and one length; the stored bytes are
        # released after prepare(), so encode() works from this dict only.
        return {"wav": wav, "sr": sr, "used": {"audio": u}}

    def encode(self, samples: list) -> tuple[Any, Any | None, list[dict]]:
        waves = [s.prepared["wav"] for s in samples]   # what prepare() returned, per sample
        used = [s.prepared["used"] for s in samples]
        # Clips differ in length and rate as stored; after prepare() resamples them to model_sr under the
        # declared pad_to_s they share one length. Never pad to the batch maximum (instance-wise extraction).
        # TODO: front end, forward (run_extract wraps encode in torch.inference_mode()), take the tap
        # `self.layer`, return tokens [B, N, D] as np.ndarray or a torch tensor; N fixed for every clip.
        _ = waves
        feats = np.zeros((len(samples), self.n_t * self.n_f, 1), dtype=np.float32)  # TODO replace
        pos = None
        return feats, pos, used

    def profile(self) -> dict | None:
        return None  # optional: {"peak_gpu_gb": float}
