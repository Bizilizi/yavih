"""Bridge skeleton for the ``beijing_opera`` benchmark (Beijing Opera percussion strokes, HEAR 2021's five folds).

Copy this file next to your model code, fill every ``TODO``, then run
``yavih bridge check <file> --bench beijing_opera --out beijing_opera.profile.json`` before any extraction
(``--synthetic`` instead of ``--out`` smoke-tests it before any data is staged). An unfilled copy fails
bridge check: E_TEMPLATE_UNFILLED / E_CONSTANT_FEATURES. A bridge file serves one benchmark; each matrix
entry (file + args) is one reading of one model. Read ``setup.md`` ("Input contract", "Output contract",
"Gotchas") first.

Preprocessing source of the model (paste the model's own audio front end VERBATIM here, with the
repository, commit and file:line it came from; ``describe()["input"]["audio"]`` must match it line by line):

    TODO (e.g. `torchaudio.compliance.kaldi.fbank(wav16k, htk_compat=True, sample_frequency=16000,
    use_energy=False, window_type="hanning", num_mel_bins=128, dither=0.0, frame_shift=10)`, then the
    model's PRETRAINING-DATASET mean/std, then how the model's input length is reached)

What the reader hands you per sample (setup.md "Input contract"):

* ``sample.streams["audio"]`` — the ONLY stream, a ``RawStream`` over the stored wav of one stroke: ``path``,
  ``bytes()``, ``open()`` (seekable; soundfile / torchaudio / PyAV accept it). Nothing is decoded,
  resampled, trimmed or padded for you. The wavs are 32-bit float RIFF (``subtype`` FLOAT), 44.1 kHz, mono.
* ``stream.info`` (guaranteed keys): ``duration_s`` (0.07 to 8.94 s, it varies per clip), ``sample_rate`` 44100,
  ``n_samples``, ``channels`` 1, ``container`` "wav", ``bytes``. Use these facts, never a hard-coded constant.
* ``sample.meta == {"facts": {}}``: no label facts. Never let ``row``, ``clip_id`` (whose name IS the label) or
  ``split`` (the fold) change what you compute: ``bridge check`` scrambles them.
* Folds: the extractor runs this bridge once per fold split ``"fold00"`` … ``"fold04"`` and five probes reuse
  the features; your features must not depend on the fold or on the batch a clip lands in.

The default input length here is HEAR 2021's: hear-preprocess trims or zero-pads every clip of this task to exactly
4.77 s (``hearpreprocess/util/audio.py`` ``trim_pad_wav``: ffmpeg ``apad=whole_dur=4.77`` then ``atrim=end=4.77``;
https://github.com/hearbenchmark/hear-preprocess @ 610d864b2c0f7064eaeced98ee8992d3914d58f1, task ``beijing_opera``,
``sample_duration: 4.77``, the 95th percentile of the strokes' lengths) before any model sees it, and resamples with
SoX (ffmpeg ``aresample=resampler=soxr``) to the model's rate. ``TEMPORAL = {"rule": "full", "max_s": 4.77,
"pad_to_s": 4.77}`` declares that; HEAR's choice for every model, not the protocol: change it (and declare it) when
your model's own recipe differs.

Everything model-side is YOUR decision and is declared in ``describe()["input"]`` (recorded with every
number, never part of what makes numbers comparable): which samples (temporal rule), resampling, padding,
front end, normalization constants, decoder.

Guardrails: instance-wise extraction (no batch or dataset statistics, no padding to the batch maximum,
normalization constants from the model's own pretraining recipe; per-clip statistics only when they ARE
the model's own recipe, then declared in ``norm`` with their ``source``); one deterministic view; no cross-sample state; frozen weights, ``.eval()``;
fixed ``N`` and ``D``; no network and no writes outside the run directory inside ``encode``.

Gotchas (setup.md "Gotchas") — each passes validation and silently changes the number:

* **Very short strokes.** Clips run from 0.07 s (a single ``bangu`` clap: every bangu stroke is under 0.6 s) to
  8.94 s (a ringing ``daluo`` gong); half are under 1.2 s. Pad every clip to the SAME length (4.77 s by default,
  HEAR's) so ``N`` is fixed; never pad to the longest clip of the batch, and never loop or stretch a short stroke
  unless that IS the model's documented recipe (then declare a ``custom`` rule). A model whose window is longer than
  a stroke still gets the stroke followed by zeros.
* **Padding-only tokens.** A window longer than 4.77 s leaves token positions that are padding in every stroke
  (validate: ``E_DEAD_ROWS``); waive it in ``describe()["waive"]`` only when the dead positions are exactly the
  padded ones, any other dead position is a bridge bug.
* **Length is a cue.** How much of the padded input is silence says a lot about the class (a classifier on the
  stroke's duration alone reaches about 0.5). That is HEAR's protocol and it stays: never feed ``duration_s`` or the
  padding mask to the features yourself.
* **44.1 kHz float.** Resample per clip to the model's rate and declare the resampler; read the samples as float32
  (they lie in [-1, 1]; do not rescale them as if they were integers).
* **Level differs by instrument** (a ``daluo`` stroke peaks near 0.13 in the median, a ``bangu`` near 0.88). Never
  peak-, RMS- or loudness-normalize per clip unless that IS the model's documented recipe (then declare it in
  ``norm``).
* Do not read the clip's file name: it holds the answer.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from yavih.bridge import ArgSpec, Bridge


class BeijingOperaBridge(Bridge):
    name = "TODO-model-beijing_opera"    # optional label of this file, recorded only
    batch_size = 32
    dtype = "float16"               # "float16" | "float32" — what encode() returns
    pos_mode = "none"               # clf needs no pos (output_contract.requires.pos == []); "per_sample" + _time_pos() is allowed
    streams = ("audio",)            # stream tags used in pos; the benchmark's only stream
    ARGS = {"layer": ArgSpec(type=int, default=-1, help="the tap (-1 = last block)")}  # every --arg k=v; echoed in describe()["args"]

    # audio temporal rule (closed vocabulary; validate re-evaluates it on every row's info):
    #   {"rule": "full", "max_s": None, "pad_to_s": None}   the whole stored clip, nothing added
    #   {"rule": "full", "max_s": 4.77, "pad_to_s": 4.77}   first 4.77 s, right zero-padded to 4.77 s (HEAR; default here)
    #   {"rule": "span", "start_s": "centre", "length_s": 4.0, "pad": "none"}   a centred 4 s cut
    #   {"rule": "custom", "description": "..."}            anything else (repeat padding): a legitimate opt-out,
    #                                                       noted by validate (N_RULE_CUSTOM), never penalized
    TEMPORAL: dict = {"rule": "full", "max_s": 4.77, "pad_to_s": 4.77}   # TODO: HEAR's 4.77 s trim/pad by default

    def __init__(self, bench: Any, args: dict | None = None) -> None:
        super().__init__(bench, args)
        self.layer = int(self.args["layer"])   # parsed + defaulted by Bridge.__init__ from ARGS
        # TODO: load the model and its weights BEFORE the first sample; call .eval() YOURSELF (run_extract
        # refuses any torch.nn.Module left in training mode: E_TRAIN_MODE). Raise
        # yavih.NotApplicable("...") here if the model cannot take audio (a video-only model).
        self.model = None
        self.model_sr = 16000            # TODO: the model's sample rate (resample 44100 -> model_sr in prepare())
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
                        "resample": "TODO e.g. torchaudio.functional.resample(sinc_interp_hann, lowpass_filter_width 6)",
                        "features": "TODO e.g. kaldi_fbank",
                        "n_mels": None, "win_ms": None, "hop_ms": None, "dither": 0.0,
                        "channels": "mean",          # the strokes are mono; say what you would do with more channels
                    },
                    "norm": {"mean": None, "std": None,   # TODO: the model's pretraining constants (per-clip stats only if that IS its recipe)
                             "source": "TODO repo@commit file:line"},
                    "decoder": self._decoder_info(),
                },
            },
            "precision": {"autocast": None, "matmul_precision": "highest", "allow_tf32": False, "deterministic": True},
            "args": {"layer": self.layer},
            # The data, not the model: two daluo strokes of the archive decode to identical samples
            # (222217__ajaysm__daluo-30 and 222218__ajaysm__daluo-31, fold03 rows 28 and 29), so any deterministic
            # bridge writes identical features for them, 2 of fold03's 47 clips, above validate's 1 % (setup.md
            # "Gotchas"). Keep this waiver; a validate message naming any other row is a bug in your bridge.
            "waive": {"E_DUPLICATE_CLIPS": "the archive holds identical audio for 222217__ajaysm__daluo-30 and "
                                           "222218__ajaysm__daluo-31 (fold03 rows 28-29); upstream data, not the bridge"},
        }

    @staticmethod
    def _decoder_info() -> dict:
        import soundfile as sf  # or yavih.media.decode.decoder_info() when you decode with yavih's helpers

        return {"lib": "soundfile", "version": sf.__version__, "libsndfile": sf.__libsndfile_version__}

    def _read(self, stream: Any) -> tuple[np.ndarray, int, dict]:
        """Decode exactly what TEMPORAL declares, at the native rate, and report it as ``used``."""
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
        wav = np.concatenate(parts, axis=0).mean(axis=1)            # [L] mono
        wav = np.pad(wav, (int(pad_l), int(pad_r)))                  # zeros, as the rule declares
        used = {"samples": [[int(lo), int(hi)] for lo, hi in ranges.tolist()], "pad": [int(pad_l), int(pad_r)]}
        return wav.astype(np.float32, copy=False), sr, used

    def prepare(self, sample: Any) -> dict:
        """One clip's CPU work, ahead of ``encode``: what this returns arrives as ``sample.prepared``."""
        # Runs in decode_workers threads ahead of encode(): per-sample decoding only, no model, no state across samples.
        wav, sr, u = self._read(sample.streams["audio"])
        # TODO: resample sr (44100) -> self.model_sr here (per clip, deterministic, declared in front_end); the stored bytes are released
        # after prepare(), so encode() works from this dict only.
        return {"wav": wav, "sr": sr, "used": {"audio": u}}

    def encode(self, samples: list) -> tuple[Any, Any | None, list[dict]]:
        waves = [s.prepared["wav"] for s in samples]   # what prepare() returned, per sample
        used = [s.prepared["used"] for s in samples]
        # Every clip has the same length here because TEMPORAL trims and pads each one to 4.77 s; never pad
        # to the batch maximum (instance-wise extraction).
        # TODO: front end, forward (run_extract wraps encode in torch.inference_mode()), take the tap
        # `self.layer`, return tokens [B, N, D] as np.ndarray or a torch tensor; N fixed for every clip.
        _ = waves
        feats = np.zeros((len(samples), self.n_t * self.n_f, 1), dtype=np.float32)  # TODO replace
        pos = None
        if self.pos_mode == "per_sample":
            # pos is per clip: the stored durations differ (0.07 to 8.94 s); tokens in the added padding get t = -1
            pos = np.stack([self._time_pos(float(s.streams["audio"].info["duration_s"])) for s in samples])
        return feats, pos, used

    def _time_pos(self, duration_s: float) -> np.ndarray:
        """``(stream, t, y, x)`` for time-major tokens (all n_f frequency patches of step 0, then step 1, …)
        in media coordinates: t = token centre / duration_s of the stored clip, -1 for a token
        centred in padding you added; audio has no frame, so y = x = -1. Assumes the model input starts
        at sample 0 (rule ``full``); adapt the centres for a ``span`` rule."""
        model_seconds = float(self.TEMPORAL.get("pad_to_s") or duration_s)  # TODO: the seconds the model input covers
        centres = (np.arange(self.n_t) + 0.5) * model_seconds / self.n_t
        t = np.where(centres < duration_s, centres / duration_s, -1.0)
        pos = np.full((self.n_t * self.n_f, 4), -1.0, dtype=np.float32)
        pos[:, 0] = 0.0
        pos[:, 1] = np.repeat(t, self.n_f)
        return pos

    def profile(self) -> dict | None:
        return None  # optional: {"peak_gpu_gb": float}
