"""``fsd18_kaggle`` folder metrics: the official DCASE 2018 Task 2 / Kaggle MAP@3, by the official baseline's code.

The folder's second metric is the core ``acc`` (exact-argmax accuracy), the metric X-ARES and the ICME 2025 challenge
score the task with (``xares`` ``tasks/fsdkaggle2018_task.py``: ``TaskConfig`` default ``metric="accuracy"``, ignite
``Accuracy``); the core computes it, so it is not redefined here. This file holds the headline, the metric the task
itself was ranked by: mean average precision at 3 (MAP@3) of DCASE 2018 Task 2, hosted on Kaggle as the "Freesound
General-Purpose Audio Tagging Challenge" (Fonseca et al., DCASE 2018 Workshop). Per clip, the three highest-scoring
classes are ranked and the clip scores ``1 / rank`` of its one true class among them (0 when it is not in the top
three); MAP@3 is the mean over the clips.

* ``map_at_3``: MAP@3 of the probe's eval outputs, computed by the copied functions of the official baseline (below);
  its per-clip values give the ``bootstrap_clip`` interval;
* ``map_at_3_floor``: the same on the clf readout's floor output (one-hot of the train-majority class);
  ``floor_of`` pairs it with ``map_at_3``.

The probe's raw head outputs (logits ``[n, 41]``) take the place of the baseline's softmax predictions: softmax is
monotone, so the ranking is the same. Targets arrive as class indices ``[n]`` in the order of ``classes.csv``, which
is the baseline's own class map (labels in ascending order of name, ``task2/make_class_map.py``). Module scope
imports the standard library, numpy and yavih core only.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from yavih.metrics._common import as_array
from yavih.metrics.classification import _single_targets
from yavih.metrics.registry import MetricSpec

__all__ = ["METRICS", "TOP_N", "avg_precision", "get_top_predicted_classes", "map_at_3", "map_at_3_floor",
           "overall_map", "per_clip_ap"]


# ----------------------------------------------------------------------------- copied from dcase2018_baseline
# Copied from the official DCASE 2018 Task 2 baseline (the code the FSDKaggle2018 README points to),
# https://github.com/DCASE-REPO/dcase2018_baseline at commit 5c5a0f6aff27280c0b86d73d90a84bacf51adb24,
# file task2/evaluation.py (MIT licence, the LICENSE file at the repository root; task2/evaluation.py itself
# carries no notice). Copied: TOP_N, get_top_predicted_classes, avg_precision and the overall-MAP arithmetic
# of print_maps. Changes:
# * get_top_predicted_classes: ``np.argsort(..., kind="stable")`` instead of the default sort, so that tied
#   scores are ordered the same on every CPU (numpy's default introsort may order ties differently); among
#   tied scores the class with the higher index then ranks first (the ascending order reversed). The function
#   still averages over its first axis: the baseline scores several 0.25 s windows of a clip, a frozen-feature
#   probe gives one score vector per clip, passed in here as a [1, C] array, whose average is itself;
# * print_maps -> overall_map: the same running per-class sums and counts and the same overall value
#   (sum of per-clip AP over all clips / number of clips), returned instead of printed (the per-class lines
#   are not printed);
# * the TensorFlow evaluation loop (evaluate) and the module imports of evaluation.py (tensorflow, inputs,
#   model, csv, os, random, sys) are not copied: the loop reads clips and a checkpoint, which yavih does.
# The two-space indentation of the upstream file is kept.
# ruff: noqa: E111, E114

# For Kaggle evaluation, we want MAP@3.
TOP_N = 3

def get_top_predicted_classes(predicted):
  """Computes the top N predicted classes given the prediction scores for all examples in a clip."""
  # For prediction, we average the prediction scores for each example in
  # the batch, and then take the indices of the top N by score.
  predicted = np.average(predicted, axis=0)
  predicted_classes = np.argsort(predicted, kind="stable")[::-1][:TOP_N]
  return predicted_classes

def avg_precision(actual=None, predicted=None):
  """Computes average label precision."""
  for (i, p) in enumerate(predicted):
    if actual == p:
      return 1.0 / (i + 1.0)
  return 0.0

def overall_map(ap_sums=None, ap_counts=None):
  """Overall MAP using running per-class sums/counts of AP (print_maps, returning the overall value)."""
  map_count = 0
  map_sum = 0.0
  for class_index in sorted(ap_counts.keys()):
    map_count += ap_counts[class_index]
    map_sum += ap_sums[class_index]
  m_ap = map_sum / map_count
  return m_ap

# ----------------------------------------------------------------------------- end of the copy


def _inputs(outputs: Any, targets: Any) -> tuple[np.ndarray, np.ndarray]:
    """(scores ``float64 [n, C]``, class indices ``int64 [n]``), checked."""
    scores = as_array(outputs, np.float64)
    if scores.ndim != 2:
        raise ValueError(f"map_at_3 needs raw scores [n, C], got shape {scores.shape}")
    t = _single_targets(targets)
    if t.shape[0] != scores.shape[0]:
        raise ValueError(f"outputs rows {scores.shape[0]} do not match targets {t.shape[0]}")
    if t.size == 0:
        raise ValueError("map_at_3: empty eval population")
    if np.any(t < 0) or np.any(t >= scores.shape[1]):
        raise ValueError(f"target class indices must lie in [0, {scores.shape[1]})")
    return scores, t


def per_clip_ap(outputs: Any, targets: Any) -> np.ndarray:
    """``float64 [n]``: each clip's AP@3 (1, 1/2, 1/3 or 0), as the baseline's evaluation loop computes it."""
    scores, t = _inputs(outputs, targets)
    return np.array([avg_precision(actual=int(a), predicted=get_top_predicted_classes(s[None, :]))
                     for s, a in zip(scores, t, strict=True)], dtype=np.float64)


def map_at_3(outputs, targets, protocol, split_meta) -> float:
    """DCASE 2018 Task 2 / Kaggle MAP@3 over the eval clips (the baseline's running per-class sums and counts)."""
    ap = per_clip_ap(outputs, targets)
    t = _single_targets(targets)
    ap_counts: dict[int, int] = defaultdict(int)
    ap_sums: dict[int, float] = defaultdict(float)
    for actual_class, value in zip(t.tolist(), ap.tolist(), strict=True):
        ap_counts[actual_class] += 1
        ap_sums[actual_class] += value
    return float(overall_map(ap_sums=ap_sums, ap_counts=ap_counts))


def map_at_3_floor(outputs, targets, protocol, split_meta) -> float:
    """``map_at_3`` of the readout's floor output (the train-majority class as the only non-zero score)."""
    return map_at_3(outputs, targets, protocol, split_meta)


def _pc_ap(outputs, targets, protocol, split_meta) -> np.ndarray:
    return per_clip_ap(outputs, targets)


_CLF = frozenset({"clf"})
_SOURCE = "DCASE-REPO/dcase2018_baseline @ 5c5a0f6 task2/evaluation.py (copied into eval.py)"

#: Overlays ``yavih.metrics.REGISTRY`` for this benchmark.
METRICS: dict[str, MetricSpec] = {
    "map_at_3": MetricSpec(
        name="map_at_3", fn=map_at_3, readouts=_CLF, per_clip=_pc_ap, ci=frozenset({"bootstrap_clip"}),
        description=f"DCASE 2018 Task 2 / Kaggle MAP@3: per clip 1/rank of the true class among the top 3 scores, else 0; mean over clips; {_SOURCE}",
    ),
    "map_at_3_floor": MetricSpec(
        name="map_at_3_floor", fn=map_at_3_floor, readouts=_CLF, kind="floor", floor_of=("map_at_3",),
        description=f"MAP@3 of the train-majority class scored alone (ties among the other classes: higher index first); {_SOURCE}",
    ),
}
