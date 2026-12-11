"""Bridge skeleton for the ``fma_small_genre`` benchmark.

Copy this file next to your model code, fill every ``TODO``, then run
``yavih bridge check <file> --bench fma_small_genre`` before any extraction (``--synthetic`` smoke-tests it
before any data is staged). An unfilled copy fails bridge check: E_TEMPLATE_UNFILLED /
E_CONSTANT_FEATURES. A bridge file serves one benchmark; each matrix entry (file + args) is one reading
of one model. Read ``setup.md`` ("Input contract", "Output contract", "Gotchas") first.

Preprocessing source of the model (paste the model's own audio front end VERBATIM here, with the
repository, commit and file:line it came from; ``describe()["input"]["audio"]`` must match it line by
line — ``bridge check`` warns ``W_NO_PREPROCESSING_SOURCE`` while this slot is empty):

    TODO (e.g. `torchaudio.compliance.kaldi.fbank(waveform16k, htk_compat=True, sample_frequency=16000,
    use_energy=False, window_type="hanning", num_mel_bins=128, dither=0.0, frame_shift=10)` then
    `(fbank - mean) / (2 * std)` with the model's own pretraining constants …)

What the reader hands you per sample (setup.md "Input contract"):

* ``sample.streams["audio"]`` — the ONLY stream, a ``RawStream``: ``open()`` / ``bytes()`` are the
  stored FMA mp3 byte for byte (MPEG Layer III). ``info`` holds the header facts ``duration_s``,
  ``sample_rate``, ``n_samples``, ``channels``, ``container`` ("mp3"), ``bytes``. The rates differ between
  tracks: 44 100 Hz (most), 48 000 Hz (411 of the 7 997 read tracks) and 22 050 Hz (14); 85 tracks are mono,
  the rest stereo. The excerpts are 29.96–30.00 s, except three training tracks of 0.5–1.6 s whose mp3
  stream is corrupt (setup.md "Gotchas").
* ``sample.meta == {"facts": {}}`` — FMA has no label facts for the bridge.
* Nothing is decoded, resampled, cut, downmixed or padded for you. Which samples you read, the downmix, the
  resampler, the padding of short clips, the front end and the normalization constants are YOUR decisions;
  declare every one of them in ``describe()["input"]["audio"]`` (recorded) and report what you actually read
  in ``used`` (validate re-evaluates the declared ``temporal`` rule on each row's facts: ``E_RULE_MISMATCH``
  when they differ by more than one sample).

The default temporal rule cuts the excerpt into the 10 s crops X-ARES feeds its encoders (``crop_length=10``,
xares 0.1.3 ``src/tasks/freemusicarchive_genre_task.py``; sequential crops from 0 s, ``crop_or_pad_audio`` in
``src/xares/audiowebdataset.py``), as ``segments`` of three 10 s windows over [0, 30 s): the tokens of the
three windows are concatenated into one ``[N, D]`` per track. X-ARES keeps only complete crops (two for the
58 % of excerpts that end a few milliseconds before 30 s) and scores each crop as its own sample; the third window here is the excerpt's last
9.96–10 s, zero-padded at the end. Change the rule to what your model was trained on.

Output (setup.md "Output contract"): ``feats [B, N, D]`` with ONE ``(N, D)`` for every row of both
splits; ``clf`` ignores ``pos``, so ``pos_mode = "none"`` is the default. If you emit time positions
(``pos_mode = "per_sample"``: durations differ, so ``constant`` is wrong), they are media coordinates:
``t = token centre in seconds / info["duration_s"]``, ``-1`` for a token centred in padding you added,
``y = x = -1`` (audio has no space).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from yavih.bridge import ArgSpec, Bridge

# The declared temporal rule (``segments``): N_SEGMENTS windows of SEGMENT_S seconds centred on the uniform
# times of SPAN_S, each cut to the stored file; what falls past the end is zero-padded. TODO: set it to what the
# model was pretrained on (AST / PaSST: 10 s windows). Alternatives: ``{"rule": "full", "max_s": …, "pad_to_s": …}``
# (the whole excerpt) or ``{"rule": "span", …}`` (one window) — whatever you pick, report the same in ``used``.
N_SEGMENTS = 3
SEGMENT_S = 10.0
SPAN_S = (0.0, 30.0)
TOKENS_PER_SEGMENT = 10  # TODO: the model's token count over one window (placeholder: one token per second)
TEMPORAL = {"rule": "segments", "n": N_SEGMENTS, "length_s": SEGMENT_S, "span": list(SPAN_S), "pad": "zeros"}


class FmaSmallGenreBridge(Bridge):
    name = "TODO-model-fma_small_genre"   # optional label of this file, recorded only
    batch_size = 16
    dtype = "float16"               # "float16" | "float32" — what encode() returns
    pos_mode = "none"               # clf needs no pos (output_contract.requires.pos == []); "per_sample" if you keep time tokens
    streams = ("audio",)            # stream tags used in pos; the benchmark's only stream
    ARGS = {"layer": ArgSpec(type=int, default=-1, help="the tap (-1 = last block)")}  # every --arg k=v; echoed in describe()["args"]

    def __init__(self, bench: Any, args: dict) -> None:
        # ``bench`` is a BenchmarkView: name, streams, contracts, facts — no manifest, labels or splits.
        super().__init__(bench, args)
        self.layer = int(self.args.get("layer", -1))
        # TODO: load the model and its weights HERE (no network, no writes outside the run dir during
        # encode); call .eval() YOURSELF (run_extract refuses a torch.nn.Module left in
        # training mode: E_TRAIN_MODE). A video-only model raises yavih.NotApplicable("...") here.
        self.model = None
        self.model_sr = 16000   # TODO: the model's sample rate (you resample 44.1 / 48 / 22.05 kHz -> model_sr in encode)

    # ------------------------------------------------------------------ declared configuration
    def describe(self) -> dict:
        # the decoder this template uses (PyAV); replace with your own stack if you prefer
        from yavih.media.decode import decoder_info

        return {
            "weights_sha256": None,  # TODO: yavih.bridge.fingerprint_state_dict(self.model); null is recorded as W_WEIGHTS_UNFINGERPRINTED
            "weights_ref": "TODO: hub id or path (provenance only)",
            "dtype": self.dtype,
            "batch_size": self.batch_size,
            "streams": list(self.streams),
            "pos_mode": self.pos_mode,
            "reading": "a",  # a | v | av: one vocabulary across benchmarks (run dir, results key and report row: model + reading)
            "model": "TODO-model",  # the name all of this model's bridges use; results are filed under it
            "layer": self.layer,
            "pooling": "none",       # "none" keeps [N, D] tokens for the attentive probe; "mean"/"cls" give N = 1
            "views": 1,              # MUST be 1: one deterministic view, no multi-crop / TTA averaging
            "input": {
                "audio": {
                    "temporal": dict(TEMPORAL),
                    "front_end": {
                        "sample_rate": self.model_sr,
                        "resample": "TODO e.g. torchaudio.functional.resample(sinc_interp_hann, lowpass_filter_width=6) from the stored rate",
                        "features": "TODO e.g. kaldi_fbank",
                        "n_mels": None,          # TODO
                        "win_ms": None,          # TODO
                        "hop_ms": None,          # TODO
                        "dither": 0.0,           # MUST be 0 (deterministic, rerun bit-identity)
                        "channels": "mean of the stored channels (X-ARES: audio.mean(0)); mono tracks as stored",
                        "value_range": "decoded float32 in [-1, 1]",
                    },
                    "norm": {
                        "mean": None,            # TODO the model's pretraining constants (per-clip stats only if that IS its recipe; never FMA statistics)
                        "std": None,
                        "source": "TODO repo@commit path:line of the model's recipe",
                    },
                    "decoder": {**decoder_info("audio_container"),
                                "on_error": "a packet the decoder rejects is skipped (as the ffmpeg CLI does); missing samples are zeros"},
                },
            },
            "precision": {"autocast": None, "matmul_precision": "highest", "allow_tf32": False, "deterministic": True},
            "args": {"layer": self.layer},
        }

    # ------------------------------------------------------------------ extraction
    def _read(self, sample: Any) -> tuple[np.ndarray, dict]:
        """Decode one stored mp3 and cut the declared windows: float32 ``[N_SEGMENTS, round(SEGMENT_S·sr)]`` mono
        at the NATIVE rate (zero where a window passes the end) and its ``used`` entry."""
        from yavih.media.rules import audio_ranges

        st = sample.streams["audio"]
        sr = int(st.info["sample_rate"])
        ranges, pad = audio_ranges(TEMPORAL, st.info)     # the declared rule on this row's facts: exactly what `used` reports
        try:
            wav = _decode_tolerant(st)                     # float32 [L, C] at sr
        except Exception as exc:  # unreadable media: a missing row, not a crashed shard
            from yavih import MediaUndecodable

            raise MediaUndecodable([sample.clip_id], f"pyav: {exc}") from exc
        mono = wav.mean(axis=1)                            # declared under front_end.channels
        out = np.zeros((N_SEGMENTS, int(round(SEGMENT_S * sr))), dtype=np.float32)
        for k, (lo, hi) in enumerate(ranges.tolist()):
            start = int(round((_window_centres()[k] - SEGMENT_S / 2.0) * sr))   # the window's first sample
            seg = mono[lo:hi]                               # shorter than hi - lo only where the decoder dropped a frame
            if len(seg):
                out[k, lo - start: lo - start + len(seg)] = seg
        used = {"audio": {"samples": [[int(lo), int(hi)] for lo, hi in ranges.tolist()], "pad": [int(pad[0]), int(pad[1])]}}
        return out, used

    def prepare(self, sample: Any) -> dict:
        """One clip's CPU work, ahead of ``encode``: what this returns arrives as ``sample.prepared``."""
        # Runs in decode_workers threads ahead of encode(): per-sample decoding only, no model, no state across
        # samples. The stored bytes are released after prepare(), so encode() works from this dict.
        wav, used = self._read(sample)
        return {"wav": wav, "used": used, "sr": int(sample.streams["audio"].info["sample_rate"])}

    def encode(self, samples: list) -> tuple[Any, Any | None, list[dict]]:
        used = [s.prepared["used"] for s in samples]
        # Gotchas (setup.md):
        #  - resample each track from ITS stored rate (44.1, 48 or 22.05 kHz) to self.model_sr with a proper filter;
        #    never assume 44.1 kHz and never decimate by slicing;
        #  - normalise as the model was pretrained: its own constants; per-clip statistics only when they ARE its
        #    recipe (declared in norm with their source); batch statistics fail bridge check (E_BATCH_INVARIANCE);
        #  - every op per clip: windows of different tracks have different lengths when their rates differ.
        feats = np.stack([self._forward(s.prepared["wav"], s.prepared["sr"]) for s in samples])  # [B, N_SEGMENTS * TOKENS_PER_SEGMENT, D]
        pos = None
        if self.pos_mode == "per_sample":
            pos = np.stack([_audio_pos(_token_centres(), float(s.streams["audio"].info["duration_s"])) for s in samples])
        return feats, pos, used

    def _forward(self, windows: np.ndarray, sr: int) -> np.ndarray:
        # TODO replace: resample `windows` [N_SEGMENTS, L] from `sr` to self.model_sr, front end, forward under
        # torch.inference_mode() (run_extract wraps encode in it), take the tap `self.layer`, return
        # [N_SEGMENTS * TOKENS_PER_SEGMENT, D] (the windows' tokens concatenated). The placeholder below (log-RMS
        # and peak of TOKENS_PER_SEGMENT equal chunks per window) only lets the template run end to end, so that
        # `bridge check` measures decode throughput before the model is wired in.
        n = windows.shape[1] // TOKENS_PER_SEGMENT * TOKENS_PER_SEGMENT
        chunks = windows[:, :n].reshape(N_SEGMENTS * TOKENS_PER_SEGMENT, -1).astype(np.float64)
        rms = np.sqrt(np.mean(chunks ** 2, axis=-1) + 1e-10)
        peak = np.abs(chunks).max(axis=-1)
        return np.stack([np.log(rms), peak], axis=-1).astype(np.float32)

    def profile(self) -> dict | None:
        return None  # optional: {"peak_gpu_gb": float}


def _decode_tolerant(stream: Any) -> np.ndarray:
    """float32 ``[L, C]``: every audio frame of the stored file at its native rate, decoded with PyAV. A packet the
    decoder rejects is skipped, as the ffmpeg CLI does (three FMA training mp3s are corrupt after their first
    0.5–1.6 s; setup.md "Gotchas"); every other read track decodes to exactly ``info["n_samples"]`` samples."""
    import av

    chunks = []
    with stream.open() as src, av.open(src, mode="r") as c:
        st = c.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout=st.codec_context.layout, rate=st.codec_context.sample_rate)
        for packet in c.demux(st):
            try:
                frames = packet.decode()
            except av.error.InvalidDataError:  # a corrupt MPEG frame: skip it
                continue
            for frame in frames:
                for rf in resampler.resample(frame):     # format conversion only (same layout and rate)
                    chunks.append(rf.to_ndarray().astype(np.float32, copy=False))
        for rf in resampler.resample(None):
            chunks.append(rf.to_ndarray().astype(np.float32, copy=False))
    if not chunks:
        raise ValueError("no decodable audio frame")
    return np.ascontiguousarray(np.concatenate(chunks, axis=1).T)   # [C, L] planar -> [L, C]


def _window_centres() -> np.ndarray:
    """Media seconds of the windows' centres (the ``segments`` rule's uniform times over SPAN_S)."""
    return SPAN_S[0] + (np.arange(N_SEGMENTS) + 0.5) * (SPAN_S[1] - SPAN_S[0]) / N_SEGMENTS


def _token_centres() -> np.ndarray:
    """Media seconds of the tokens' centres, window by window (TOKENS_PER_SEGMENT equal parts per window)."""
    within = (np.arange(TOKENS_PER_SEGMENT) + 0.5) * SEGMENT_S / TOKENS_PER_SEGMENT - SEGMENT_S / 2.0
    return (_window_centres()[:, None] + within[None, :]).reshape(-1)


def _audio_pos(centres_s: np.ndarray, duration_s: float, stream: int = 0) -> np.ndarray:
    """float32 ``[len(centres_s), 4]`` audio token positions in media coordinates:
    ``(stream, t = centre / duration_s, -1, -1)``; a token centred in added padding gets ``t = -1``."""
    t = np.where(centres_s < duration_s, centres_s / duration_s, -1.0)
    out = np.full((len(centres_s), 4), -1.0, dtype=np.float32)
    out[:, 0] = float(stream)
    out[:, 1] = t
    return out
