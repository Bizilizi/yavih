"""Bridge skeleton for **intphys2019**. Copy, rename, fill the TODOs.

Read ``setup.md`` first (input and output contracts). Check the bridge on the staged data (``yavih bridge check <file>
--bench intphys2019 --out <profile>``, the line ``plan init`` prints); ``--synthetic`` does not cover this folder's own
scorer (setup.md "Gotchas"). An unfilled copy fails bridge check: E_TEMPLATE_UNFILLED / E_CONSTANT_FEATURES. A bridge
file serves one benchmark; each matrix entry (file + args) is one reading of one model.

``intphys2019`` is TRAINING-FREE and needs a model that PREDICTS: for every movie the bridge returns the model's own
SURPRISE, its error at predicting the movie, as ``surprise`` ``float [C, W]``: one row per context setting ``c``
(how much of a window the model sees before it predicts the rest) and one column per sliding window ``w`` in time
order. The folder's scorer (``surprise.py``) then compares the two matched movies of every pair (one possible, one
impossible) by the mean and the maximum of their surprise over the windows, row by row, and also over the per-window
minimum across the rows ("Filtered"). Higher surprise means "less plausible". A model that only encodes (no
predictor, no likelihood, no reconstruction error) has nothing to put here. The only reading is ``"v"``.

Every movie must yield the SAME shape ``[C, W]`` (all movies have 100 frames), the rows in the same order of context
settings for every movie, and finite values. ``C = 1`` is allowed (a model with one setting); the scorer adds its
"Filtered" row in any case.

PREPROCESSING SOURCE — paste the model's OWN evaluation preprocessing here, verbatim, with repo, file, function
and commit; ``describe()["input"]`` below must match it line by line (``bridge check`` warns
``W_NO_PREPROCESSING_SOURCE`` while this slot is empty):

    TODO

The defaults below are those of the reference implementation, V-JEPA's intuitive-physics evaluation
(``evaluation_code/evals/intuitive_physics/eval.py`` ``extract_losses`` and ``intphys_dataset.py``,
https://github.com/facebookresearch/jepa-intuitive-physics @ 302a2e8, config ``default_intphys.yaml``): frames
0, 2, .., 96 of the movie (``frame_step`` 2, ``99 // 2`` = 49 frames), each resized to 224 x 224 (bilinear, no
antialias, the whole 288 x 288 frame), ImageNet mean / std; sliding windows of 16 frames with stride 2 (17 windows);
for each context length 2, 4, 6, 8, 10 frames (``get_time_masks``: the first ``c`` frames' tokens are the context,
the rest are predicted), the surprise of a window is the L1 distance between the predictor's output and the
target encoder's layer-normed features of the masked future tokens, averaged over tokens and channels. So
``C = 5`` and ``W = 17``. The reference runs the three networks under ``torch.cuda.amp.autocast(dtype=torch.float16)``
(``use_bfloat16: true``); declare what you run with in ``describe()['precision']``. They are the reference's choices for V-JEPA, not protocol: replace them with your model's
own (another window, another stride, another number of context settings).

What ``prepare`` and ``encode`` receive per Sample (setup.md "Input contract"):
    s.streams["video"]: RawStream over the lossless FFV1 Matroska of one movie — ``open()`` / ``bytes()`` / ``path``;
        ``info`` = {duration_s, fps, n_frames, width, height, container, bytes}: 100 frames, 15 fps, 288 x 288.
    Nothing else (no block, no label, no pair, no row identity you may use: ``row``/``clip_id``/``split`` are
    scrambled by ``bridge check``). Each movie is scored on its own: never look at the other movies of its quadruplet.

What ``encode`` returns (``describe()["outputs"]``), per sample: ``surprise [C, W]`` (float32 or float16, finite);
``used[i]`` reports the frames fed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from yavih.bridge import Bridge

# TODO: the model's own clip sampling and input. Defaults: V-JEPA's intuitive-physics evaluation (docstring).
FRAME_STEP = 2                     # every second frame
FRAMES = tuple(range(0, 98, FRAME_STEP))   # frames 0, 2, .., 96 (99 // 2 = 49 frames, from frame 0)
WINDOW, STRIDE = 16, 2             # sliding windows over the sampled frames: 16 frames, stride 2 -> 17 windows
CONTEXTS = (2, 4, 6, 8, 10)        # context lengths in frames (the first c frames of a window are seen, the rest predicted)
SIZE = (224, 224)
MEAN, STD = None, None             # TODO: e.g. ImageNet's [0.485, 0.456, 0.406] / [0.229, 0.224, 0.225] (V-JEPA)


def window_starts(n_frames: int, window: int = WINDOW, stride: int = STRIDE) -> list[int]:
    """Start indices of the sliding windows over ``n_frames`` sampled frames (``tensor.unfold(2, window, stride)``)."""
    return list(range(0, n_frames - window + 1, stride))


class IntPhys2019Bridge(Bridge):
    name = "TODO-model-intphys2019-v"  # optional label of this file, recorded only; the model's name is describe()["model"]
    batch_size = 1
    dtype = "float32"  # "float16" | "float32"
    outputs = ("surprise",)
    ARGS: dict = {}

    def __init__(self, bench: Any, args: dict) -> None:
        super().__init__(bench, args)
        from yavih.media import (
            decode as ymd,  # [media] extra; or decode with the model's own stack and declare it
        )

        self._decode = ymd
        self._decoder = ymd.decoder_info("video")  # {lib, version, libav}
        # TODO: build the encoder, the target encoder and the predictor, load weights BEFORE the first sample (no network
        # during encode), call .eval():
        # import torch
        # from yavih.bridge import fingerprint_state_dict
        # self.model = build_model(...).eval().to("cuda")
        # self._weights_sha256 = fingerprint_state_dict(self.model)
        self.model = None
        self._weights_sha256 = None  # TODO: real fingerprint; None is recorded as W_WEIGHTS_UNFINGERPRINTED

    def describe(self) -> dict:
        # Every key below is REQUIRED; extra keys are allowed and recorded (never identity).
        return {
            "weights_sha256": self._weights_sha256,
            "weights_ref": "TODO: path or hub id (provenance only, not hashed)",
            "dtype": self.dtype,
            "batch_size": self.batch_size,
            "reading": "v",
            "model": "TODO-model",  # the name all of this model's bridges use; results are filed under it
            "views": 1,
            "outputs": list(self.outputs),
            "surprise": {"contexts": list(CONTEXTS), "window": WINDOW, "stride": STRIDE,
                         "measure": "TODO: e.g. L1 between predicted and layer-normed target features of the masked future tokens (V-JEPA)"},
            "input": {
                "video": {
                    "temporal": {"rule": "explicit", "times": [i / 15.0 for i in FRAMES]},  # the frames FRAMES at 15 fps
                    "spatial": {"resize": {"size": list(SIZE)}, "crop": None, "interp": "bilinear", "antialias": False},
                    "norm": {"scale": 1 / 255, "mean": MEAN, "std": STD,  # TODO
                             "source": "TODO: <repo>@<commit> <file> (the model's pretraining recipe)"},
                    "decoder": self._decoder,
                },
            },
            # DECLARE what you run with; run_extract enforces it (E_PRECISION_UNDECLARED on a null).
            "precision": {"autocast": None, "matmul_precision": "highest", "allow_tf32": False, "deterministic": True},
            "args": dict(self.args),  # echoes every consumed --arg with defaults filled
        }

    def prepare(self, sample: Any) -> dict:
        """One movie's CPU work, ahead of ``encode``: what this returns arrives as ``sample.prepared``."""
        v = sample.streams["video"]
        fps = float(v.info["fps"])
        frames, pts = self._decode.frames_at(v, [i / fps for i in FRAMES])  # uint8 [49, 288, 288, 3], the frames fed
        # TODO: /255, resize every frame to SIZE (torch.nn.functional.interpolate, bilinear, align_corners=False), the
        #       model's FIXED mean/std -> float32 [3, 49, 224, 224]; cut the windows (unfold(1, WINDOW, STRIDE)) -> [W, 3, 16, 224, 224].
        return {"frames": frames, "times": [float(t) for t in pts]}

    def encode(self, samples: list) -> dict[str, list[Any]]:
        out: dict[str, list[Any]] = {"surprise": [], "used": []}
        for s in samples:  # instance-wise: nothing below may depend on the other samples of the batch
            p = s.prepared
            n_windows = len(window_starts(len(p["frames"])))
            # TODO: for each context length c in CONTEXTS (one row each, in this order): the context mask (the tokens of
            #       the first c frames of every window) and the prediction mask (the rest); the target encoder's features
            #       of the full window, layer-normed; the context encoder on the context tokens; the predictor's output for
            #       the masked tokens; the surprise of each window = mean |prediction - target| over tokens and channels.
            #       -> float32 [len(CONTEXTS), n_windows]
            out["surprise"].append(np.zeros((len(CONTEXTS), max(n_windows, 1)), dtype=self.dtype))  # placeholder
            out["used"].append({"video": {"times": p["times"]}})
        return out

    def profile(self) -> dict | None:
        return None  # optional: {"peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30}
