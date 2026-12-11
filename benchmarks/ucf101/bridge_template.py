"""Bridge template for ``ucf101`` — UCF101 action recognition (the authors' three train/test splits, 101 classes).

Read ``setup.md`` first (``yavih bench show ucf101 setup``). Copy this file next to your model code, paste the
model's own preprocessing source below, fill every ``TODO``, then run
``yavih bridge check my_ucf101_bridge.py --bench ucf101 --out ucf101.profile.json``; before any data is staged,
``yavih bridge check my_ucf101_bridge.py --bench ucf101 --synthetic`` smoke-tests it on tiny generated media. An
unfilled copy fails bridge check: E_TEMPLATE_UNFILLED / E_CONSTANT_FEATURES. A bridge file serves one benchmark;
each matrix entry (file + args) is one reading of one model.

INPUT CONTRACT (what ``prepare`` and ``encode`` receive; setup.md "Input contract"). One stream per row::

    st = sample.streams["video"]          # RawStream, kind "video": the stored UCF101 avi (Xvid MPEG-4 Part 2), byte for byte
    st.path / st.open() / st.bytes()      # the file; nothing decoded, cut, re-timed, resized or cropped
    st.info = {"duration_s": D,           # container duration, 1.07-71.04 s, median 6.48 s
               "fps": f,                  # avg_frame_rate of THIS clip: 25 (10 810), 29.97 (2 502), 29.92 (8)
               "n_frames": n,             # frames of the video track, 29-1 776
               "width": 320, "height": 240,   # 4 clips (PommelHorse g05) are 400 x 226
               "container": "avi", "bytes": ...}
    sample.meta == {"facts": {}}          # no label facts; labels, split and manifest never reach you

OUTPUT CONTRACT (setup.md "Output contract"). ``encode`` returns ``(feats, pos, used)``:
  feats  [B, N, D], one fixed (N, D) for every row of every block (clf: any N, pooled N = 1 is fine);
  pos    optional on ucf101 (``requires.pos: []``); when written, MEDIA coordinates: t = token time / D,
         (y, x) = fractions of the ORIGINAL frame inside the crop region (below);
  used   per clip ``{"video": {"times": [pts of the frames fed, in feed order]}}``; validate re-evaluates the
         declared temporal rule on ``st.info`` and compares (E_RULE_MISMATCH, E_TIMES_OUT_OF_MEDIA).

Everything model-side is YOUR declared decision, recorded in ``describe()["input"]``: frame count and times,
resize, crop, interpolation, normalisation constants with their source, decoder. Instance-wise only: no batch
statistics, no padding to the batch maximum, one deterministic view, no cache keyed on clip id (``bridge check``
hard-checks rerun, batch and order invariance). Every clip is extracted once; the probe is trained and scored three
times (the three official splits) on the same features.

DEFAULTS = the reference's (SEVERE, Thoker et al. ECCV 2022; fmthoker/SEVERE-BENCHMARK @
2f99365c446d2721261dc56d91c4fb469f042cbb, action_recognition/configs/benchmark/ucf/112x112x32-fold1-linear.yaml and
datasets/preprocessing.py, the evaluation transform of ``msc+color``): clips of ``clip_duration: 1.0`` s resampled
to ``video_fps: 16`` (16 frames at 16 Hz), short side resized to int(112 / 0.875) = 128, a 112 centre crop,
ImageNet mean/std. One clip centred in the video here (SEVERE scores 3 clips per video, 10 for its Video@1). These
are the reference's choices for ITS R(2+1)D-18 models, not protocol: replace them with your model's own recipe and
declare it.

Preprocessing source of the model (paste VERBATIM — the transform pipeline / processor config / video data
config the checkpoint was evaluated with, with repo and commit; ``describe()["input"]`` must match it line by
line):

    TODO

Gotchas (setup.md "Gotchas"), in the order they bite:
  1. Frame rates differ per clip (25, 29.97, 29.92 fps): a stride counted in frames covers a different span on each
     clip. Declare times in seconds (the ``fps`` rule below) or an index rule you mean; never assume 25 fps. Report
     the pts you actually fed.
  2. The files are AVI with Xvid video and, on about half the clips, an mp3 track. Decode the video stream only
     (PyAV, decord and torchvision.io read it); the template is the ``v`` reading and must not look at the audio.
  3. Clips run from 1.07 s to 71 s (median 6.5 s): a 1.0-s window sees a small part of a long clip. ``{"rule":
     "uniform", "n": 16, "span": "full"}`` covers the whole clip; choose what your model was evaluated with and
     declare it.
  4. Frames are 320 x 240 (4:3), upscaled by most models; 4 clips are 400 x 226. Resize by the short side as the
     rule says; never assume a fixed input size.
  5. Normalisation constants come from the model's own pretraining recipe; never batch or dataset statistics.
  6. 2 105 clips (ApplyEyeMakeup, TableTennisShot, BoxingSpeedBag, ...) are packed-bitstream Xvid with B-frames.
     The decoder hands their frames out in display order (as ffmpeg and ffprobe show them), but PyAV labels each
     frame with the pts of the packet it came from, so frame.pts runs 96, 98, 97, 100, 99, ... A pick by
     frame.pts (``yavih.media.decode.frames_at``) then takes the wrong frames and reports times up to two frames
     off the rule (E_RULE_MISMATCH). The template gives the k-th decoded frame the k-th smallest pts
     (``frames_in_display_order`` below); a decoder of your own must do the same or read pts as ffprobe does.
  7. 224 clips (29 classes) hold "not coded" frames: an AVI frame slot whose packet carries a few bytes and
     decodes to no picture, where a player keeps showing the previous one (v_GolfSwing_g22_c01: 303 slots, 248
     decoded frames). Picked among the decoded frames alone, the nearest frame can lie several slots away from the
     rule's time (E_RULE_MISMATCH). The template's pick runs over the stream's frame slots (its packet pts), feeds
     the picture each slot shows and reports the slot's pts.
  8. ``.eval()`` yourself; declare precision honestly (``run_extract`` enforces it); ``weights_sha256`` must be
     the real ``fingerprint_state_dict`` (a null one is recorded as W_WEIGHTS_UNFINGERPRINTED).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from yavih.bridge import ArgSpec, Bridge, grid_pos  # , fingerprint_state_dict
from yavih.media.rules import crop_region, rule_times, select_nearest

# TODO: the model's clip geometry (defaults: SEVERE's 112 x 112 x 16 evaluation clip, ViT-style patching).
N_FRAMES = 16  # frames per clip fed to the model
SAMPLE_HZ = 16.0  # frames per second of media: SEVERE's video_fps (a 1.0-s clip)
TUBELET = 2  # temporal patch size (1 for per-frame image encoders); token time bins = N_FRAMES // TUBELET
RESIZE = 128  # short side after resize (SEVERE: int(112 / 0.875))
CROP = 112  # centre crop side
PATCH = 16  # spatial patch size
GRID = CROP // PATCH  # token grid side (7)


def frames_in_display_order(stream: Any, times: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(uint8 [n, H, W, 3], pts float64 [n])``: for each requested time the nearest frame slot of the clip, ties
    to the earlier, with the picture shown in that slot.

    Two Xvid habits make PyAV's frame list differ from what a player shows (gotchas 6 and 7):

    * packed-bitstream clips: PyAV returns the frames in display order but labels them with their packets' pts,
      which are out of order, so the k-th decoded frame is shown at the k-th smallest pts (the pts are sorted);
    * not-coded frames: an AVI frame slot whose packet holds a "not coded" VOP (a few bytes) decodes to no frame,
      and a player keeps showing the previous picture. The slots are the stream's packet pts, and each slot shows
      the last decoded picture at or before it.

    The reported pts are those of the slots, the times at which the fed pictures are shown. On a clip with neither
    habit every slot holds its own decoded frame and nothing changes.
    """
    import av

    from yavih.media.decode import all_pts, stored_frames

    shown = np.sort(all_pts(stream), kind="stable")  # display times of the decoded pictures, in decode (= display) order
    src = stream.path if getattr(stream, "path", None) else stream.open()
    with av.open(src) as c:
        vs = c.streams.video[0]
        packets = [float(p.pts * vs.time_base) for p in c.demux(vs) if p.pts is not None]
    slots = np.union1d(np.asarray(packets, dtype=np.float64), shown)  # every frame slot of the stream, sorted
    held = np.clip(np.searchsorted(shown, slots + 1e-9, side="right") - 1, 0, len(shown) - 1)  # the picture of each slot
    k = select_nearest(slots, times)
    return stored_frames(stream, held[k]), slots[k]


class Ucf101Bridge(Bridge):
    name = "TODO-model-ucf101"  # optional label of this file, recorded only
    batch_size = 8  # TODO: what fits; describe()["batch_size"] must equal this
    dtype = "float16"  # switch to "float32" when bridge check warns about range
    pos_mode = "per_sample"  # (y, x) of the crop are the same for every clip, t depends on the clip; "none" for pooled features
    streams = ("video",)  # stream tags used in pos (tag index 0 = video)
    ARGS = {
        # every --arg k=v the bridge consumes, with its type and default; echoed in describe()["args"]
        "layer": ArgSpec(type=int, default=-1, help="transformer block to tap (-1 = last)"),  # TODO: or remove
    }

    # Declared rules. validate re-evaluates TEMPORAL on every row's info (E_RULE_MISMATCH) and checks
    # that every token centre lies inside crop_region(SPATIAL, width, height).
    # 16 frames at start + k / 16 s, k = 0..15, start = max(0, (duration_s - 1.0) / 2): one SEVERE clip, centred.
    TEMPORAL = {"rule": "fps", "fps": SAMPLE_HZ, "n": N_FRAMES, "start": "centre_clamped", "phase": 0, "edge": "clamp"}
    # the whole clip instead (gotcha 3): {"rule": "uniform", "n": N_FRAMES, "span": "full", "edge": "error"}
    SPATIAL = {"resize": {"short": RESIZE}, "crop": {"kind": "center", "size": [CROP, CROP]}, "interp": "bilinear", "antialias": True}
    NORM = {
        "scale": 1 / 255,
        "mean": [0.485, 0.456, 0.406],  # TODO: the model's own constants (these are SEVERE's, ImageNet)
        "std": [0.229, 0.224, 0.225],  # TODO
        "source": "TODO: <repo>@<commit> <file> (the model's pretraining recipe)",
    }

    def __init__(self, bench: Any, args: dict) -> None:
        super().__init__(bench, args)
        # Decoding with yavih's helpers ([media] extra, PyAV). Your model's own decoder (decord, torchvision.io,
        # PyAV directly through st.open()) is equally fine: then declare it in describe()["input"]["video"]["decoder"].
        from yavih.media.decode import decoder_info

        self._frames_at = frames_in_display_order  # not decode.frames_at: gotchas 6 and 7
        self._decoder = decoder_info()
        # TODO: build the model from pinned weights BEFORE the first sample; call .eval() YOURSELF (run_extract
        # refuses a module in training mode, E_TRAIN_MODE); move it to the device; no network during encode.
        # import torch
        # self.model = build_model(...).eval().to("cuda")
        # self._weights_sha256 = fingerprint_state_dict(self.model)
        self.model = None
        self._weights_sha256: str | None = None  # TODO: real fingerprint; None is recorded as W_WEIGHTS_UNFINGERPRINTED

    def describe(self) -> dict:
        # Every key below is REQUIRED; extra keys are allowed and recorded (never identity).
        return {
            "weights_sha256": self._weights_sha256,
            "weights_ref": "TODO: path or hub id (provenance only, not hashed)",
            "dtype": self.dtype,
            "batch_size": self.batch_size,
            "streams": list(self.streams),
            "pos_mode": self.pos_mode,
            "reading": "v",  # the video stream only; the mp3 track of half the clips is not read (a | v | av across benchmarks)
            "model": "TODO-model",  # the name all of this model's bridges use; results are filed under it
            "layer": self.args["layer"],
            "pooling": "none",  # "none" keeps tokens for the attentive probe; "mean"/"cls" collapse to N = 1
            "views": 1,  # MUST be 1: one deterministic view per clip
            "input": {
                "video": {
                    "temporal": dict(self.TEMPORAL),
                    "spatial": dict(self.SPATIAL),
                    "norm": dict(self.NORM),
                    "decoder": dict(self._decoder),
                },
            },
            "tubelet": TUBELET,  # further top-level keys are allowed and recorded (the input entries are closed)
            # DECLARE what you run with; run_extract enforces it (E_PRECISION_UNDECLARED on a null).
            "precision": {"autocast": None, "matmul_precision": "highest", "allow_tf32": False, "deterministic": True},
            "args": dict(self.args),  # echoes every consumed --arg with defaults filled
        }

    # ------------------------------------------------------------------ one clip, instance-wise

    def _clip(self, st: Any) -> tuple[np.ndarray, np.ndarray]:
        """The declared frames of one clip: uint8 [N_FRAMES, H, W, 3] RGB (240 x 320 on almost every clip) and their pts (media seconds)."""
        times = rule_times(self.TEMPORAL, st.info)  # start + k / 16 from this clip's facts (clamped to the clip)
        frames, pts = self._frames_at(st, times)  # nearest frame by display pts; pts are what you REPORT
        return frames, np.asarray(pts, dtype=np.float64)

    def _tokens(self, frames: np.ndarray, region: tuple[float, float, float, float]) -> np.ndarray:
        """One clip → float32 [N, D] with N = (N_FRAMES // TUBELET) * GRID * GRID in row-major (t, y, x)."""
        if self.model is not None:
            # TODO: the model's own transform, exactly as pasted above, then the forward pass, e.g.
            # import torch, torch.nn.functional as F
            # x = torch.from_numpy(frames).to("cuda").permute(0, 3, 1, 2).float()          # [T, 3, 240, 320]
            # h, w = x.shape[-2:]; s = RESIZE / min(h, w)
            # x = F.interpolate(x, size=(round(h * s), round(w * s)), mode="bilinear", antialias=True, align_corners=False)
            # top, left = (x.shape[-2] - CROP) // 2, (x.shape[-1] - CROP) // 2
            # x = x[..., top:top + CROP, left:left + CROP] * self.NORM["scale"]
            # x = (x - mean[:, None, None]) / std[:, None, None]                            # FIXED constants
            # tokens = self.model(x.permute(1, 0, 2, 3)[None], layer=self.args["layer"])   # [1, N, D]
            # return tokens[0].float().cpu().numpy()
            raise NotImplementedError("TODO: run the model")
        # Placeholder (no model): the mean RGB of each (tubelet, cell) of the crop region of the ORIGINAL frame.
        # A pure function of this clip's pixels, so it passes bridge check; it carries no model signal.
        h, w = frames.shape[1:3]
        y0, x0, y1, x1 = region
        ys = np.round(np.linspace(y0 * h, y1 * h, GRID + 1)).astype(int)
        xs = np.round(np.linspace(x0 * w, x1 * w, GRID + 1)).astype(int)
        f = frames.astype(np.float32).reshape(N_FRAMES // TUBELET, TUBELET, h, w, 3).mean(axis=1) / 255.0
        cells = [f[:, ys[i] : max(ys[i + 1], ys[i] + 1), xs[j] : max(xs[j + 1], xs[j] + 1)].mean(axis=(1, 2)) for i in range(GRID) for j in range(GRID)]
        return np.stack(cells, axis=1).reshape(-1, 3)  # [T' * GRID * GRID, 3], row-major (t, y, x)

    def prepare(self, sample: Any) -> dict:
        """One clip's CPU work, ahead of ``encode``: what this returns arrives as ``sample.prepared``."""
        # Runs in decode_workers threads ahead of encode(): per-sample decoding only, no model, no state across samples.
        # The stored bytes are released after prepare(), so encode() works from this dict only.
        frames, pts = self._clip(sample.streams["video"])
        return {"frames": frames, "pts": pts}

    def encode(self, samples: list) -> tuple[Any, Any | None, list[dict]]:
        feats, pos, used = [], [], []
        for s in samples:  # instance-wise: nothing crosses clip boundaries
            st = s.streams["video"]
            frames, pts = s.prepared["frames"], s.prepared["pts"]  # what prepare() returned for this sample
            region = crop_region(self.SPATIAL, st.info["width"], st.info["height"])  # the crop, in ORIGINAL-frame fractions
            feats.append(self._tokens(frames, region))
            # media coordinates: a tubelet's time = mean pts of its frames / D; (y, x) = cell centres inside region
            t_centres = np.clip(pts.reshape(-1, TUBELET).mean(axis=1) / st.info["duration_s"], 0.0, 1.0)
            pos.append(grid_pos(N_FRAMES // TUBELET, GRID, GRID, stream=0, t_centres=t_centres, region=region))
            used.append({"video": {"times": [float(t) for t in pts]}})
        out = np.stack(feats).astype(self.dtype)  # [B, N, D], the same N for every sample
        return out, (np.stack(pos) if self.pos_mode == "per_sample" else None), used

    def profile(self) -> dict | None:
        return None  # optional: {"peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30}
