"""V-JEPA's intuitive-physics evaluation of IntPhys 2019, the parts that are protocol: pairing and the pair metrics.

Provenance (grounding rung 3: the reference implementation of the surprise evaluation, copied):
    jepa-intuitive-physics (Meta FAIR; Garrido et al., "Intuitive physics understanding emerges from self-supervised
    pretraining on natural videos", arXiv 2502.11831), https://github.com/facebookresearch/jepa-intuitive-physics
    @ 302a2e821d908b4a8667e0c0e48fe733e43c9156. Licence: CC BY-NC 4.0 (the repository's LICENSE; "All of the code in
    the present repository is released under CC-BY-NC"); the upstream files carry the notice "Copyright (c) Meta
    Platforms, Inc. and affiliates. All rights reserved. This source code is licensed under the license found in the
    LICENSE file in the root directory of this source tree."
    - ``evaluation_code/evals/intuitive_physics/utils.py``: ``get_breaking_points`` and ``get_matches``, transcribed
      from torch to numpy for ``make_manifest.py`` (the pairs are frozen in the manifest, never recomputed at
      evaluation). Change: the frames enter as ``uint8 [4, T, H, W, 3]`` and a frame "differs" when any pixel differs
      (upstream: the signed sum of the normalized, resized difference is non-zero); on the dev release both give the
      same breaking points for all 90 quadruplets (checked with the upstream torch code when the manifest was frozen).
    - ``evaluation_code/evals/intuitive_physics/eval.py``: ``compute_metrics``, transcribed from torch to numpy as
      :func:`compute_metrics`: "Relative Accuracy (avg)", "Relative Accuracy (max)", "AUROC (avg)", "AUROC (max)",
      unchanged in definition (strict ``<``, so a tie is wrong; ``sklearn.metrics.roc_curve`` + ``auc`` replaced by
      ``yavih.metrics.classification.roc_auc``, which equals ``roc_auc_score`` exactly). Removed: the absolute
      accuracies and the AUPRCs, which yavih does not report. Values are fractions; upstream multiplies the relative
      accuracies by 100.
    - ``extract_losses`` / ``main`` of the same file: the "Filtered" row (``all_losses.min(1)[0]``, the per-window
      minimum over the context lengths) as :func:`filtered`.
    - ``figures.ipynb`` ``get_average_acc`` (the headline of the paper's IntPhys figures): per block, the maximum of a
      metric over the rows of that block's ``performance.csv`` (one per context length plus "Filtered"), then the
      mean over the blocks, as :func:`best_row` / :func:`block_mean`.
Module scope: stdlib, numpy, yavih core.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from yavih.metrics.classification import roc_auc

__all__ = ["get_breaking_points", "get_matches", "compute_metrics", "filtered", "best_row", "block_mean", "METRIC_KEYS"]

#: the ``compute_metrics`` keys yavih reports, upstream spelling
METRIC_KEYS: tuple[str, ...] = ("Relative Accuracy (avg)", "Relative Accuracy (max)", "AUROC (avg)", "AUROC (max)")


# ----------------------------------------------------------------------------- transcribed: utils.py @ 302a2e8
# jepa-intuitive-physics, evaluation_code/evals/intuitive_physics/utils.py at commit
# 302a2e821d908b4a8667e0c0e48fe733e43c9156 (CC BY-NC 4.0; Copyright (c) Meta Platforms, Inc. and affiliates).
# torch -> numpy; a frame differs when any of its pixels differs (see the module docstring).


def get_breaking_points(clip: np.ndarray) -> list[int]:
    """The first sampled frame where movie 1 differs from movies 2, 3 and 4 of a quadruplet (``clip`` is
    ``[4, T, H, W, C]``); ``T`` when a pair never differs."""
    bps = []
    for diff in [clip[0] != clip[1], clip[0] != clip[2], clip[0] != clip[3]]:
        idx = np.argwhere(diff.reshape(diff.shape[0], -1).any(axis=1))
        i = int(idx[0, 0]) if len(idx) else int(clip.shape[1])
        bps.append(i)
    return bps


def get_matches(bps: Sequence[int]) -> list[list[int]]:
    """The two matched pairs of a quadruplet (0-based movie indices): movie 1 and the movie that differs from it
    latest, then the other two (copied whole)."""
    if np.argmax(bps) == 0:
        return [[0, 1], [2, 3]]
    elif np.argmax(bps) == 1:
        return [[0, 2], [1, 3]]
    else:
        return [[0, 3], [1, 2]]


# ----------------------------------------------------------------------------- transcribed: eval.py compute_metrics @ 302a2e8
# jepa-intuitive-physics, evaluation_code/evals/intuitive_physics/eval.py (compute_metrics; the "Filtered" row of
# main) at commit 302a2e821d908b4a8667e0c0e48fe733e43c9156 (CC BY-NC 4.0; Copyright (c) Meta Platforms, Inc. and
# affiliates). torch -> numpy over per-video window statistics: ``loss.mean(1)`` and ``loss.max(1)[0]`` are computed
# by the caller (the scorer keeps both per video and context); fractions instead of percentages.


def compute_metrics(mean_real: np.ndarray, mean_fake: np.ndarray, max_real: np.ndarray, max_fake: np.ndarray) -> dict[str, float]:
    """The pair metrics of one block and one context row. Element ``i`` of the four arrays belongs to pair ``i``: the
    possible (``real``) and the impossible (``fake``) movie's surprise averaged (``mean``) or maximised (``max``)
    over the windows."""
    mean_real, mean_fake = np.asarray(mean_real, np.float64), np.asarray(mean_fake, np.float64)
    max_real, max_fake = np.asarray(max_real, np.float64), np.asarray(max_fake, np.float64)
    metrics = {}
    # Average loss metrics
    acc_pairwise_mean = (mean_real < mean_fake).sum() / mean_real.shape[0]
    acc_pairwise_max = (max_real < max_fake).sum() / max_real.shape[0]
    metrics["Relative Accuracy (avg)"] = float(acc_pairwise_mean)
    metrics["Relative Accuracy (max)"] = float(acc_pairwise_max)
    # AUROC: label 1 = possible (real), score = -loss
    labels = np.concatenate([np.ones(len(mean_real)), np.zeros(len(mean_fake))])
    metrics["AUROC (avg)"] = roc_auc(-np.concatenate([mean_real, mean_fake]), labels)
    metrics["AUROC (max)"] = roc_auc(-np.concatenate([max_real, max_fake]), labels)
    return metrics


def filtered(surprise: np.ndarray) -> np.ndarray:
    """``[W]``: the "Filtered" series of one video, the per-window minimum over the context lengths of ``[C, W]``."""
    return np.asarray(surprise, np.float64).min(axis=0)


# ----------------------------------------------------------------------------- transcribed: figures.ipynb get_average_acc


def best_row(per_row: Sequence[Mapping[str, float]], key: str) -> float:
    """``df[df["Block"] == prop][key_metric].max()``: the best value of ``key`` over a block's rows (the context
    lengths and "Filtered"), each metric maximised on its own."""
    return float(max(r[key] for r in per_row))


def block_mean(values: Sequence[float]) -> float:
    """``np.mean(perfs)``: the mean over the blocks."""
    return float(np.mean(values))
