"""``libricount``: HEAR's score of the task on the core ``clf`` probe's five held-out folds, and CountNet's MAE.

The probe is the core ``clf`` readout under ``splits.folds`` (one probe per held-out fold, trained on the other
four). What turns its outputs into the numbers is copied code next to this file:

* HEAR 2021's own scorer (``hear_score.py``: hear-eval-kit ``Top1Accuracy`` and ``aggregate_test_results``):

  * ``top1_acc_mean`` (headline): HEAR's ``top1_acc`` of each held-out fold (argmax of the outputs against the
    one-hot target), then the mean over the five folds, as HEAR's ``aggregate_test_results`` reports it;
  * ``top1_acc_std``: the sample standard deviation (``ddof = 1``) of the five fold scores, HEAR's ``top1_acc_std``;
  * ``top1_acc_per_fold``: the five fold scores in ``splits.folds`` order;
  * ``top1_acc_floor``: the same score of the label-only floor (each fold's train-majority count), the floor of
    ``top1_acc_mean``;

* the LibriCount authors' evaluation (``countnet_mae.py``: CountNet ``eval.py`` ``mae`` and ``mae_by_count``), on
  the predicted count = the argmax class, as CountNet's classification models count:

  * ``count_mae``: the mean absolute error of the predicted count over all pooled held-out clips (CountNet's
    "Mean MAE"; the five folds are of equal size, so it is also the mean of the per-fold MAEs);
  * ``count_mae_per_count``: the same error per true count 0 … 10 (CountNet's "MAE per Count").

The class index is the count: ``classes.csv`` lists ``0`` … ``10`` at indices 0 … 10 (``make_manifest.py`` writes it
so and the folder test checks it), so the argmax index is the predicted number of speakers.

``top1_acc_mean`` takes the pooled Wilson interval over the 5 720 held-out rows (``metrics.ci: pooled_binomial``)
from its per-row quantity (argmax correct); ``count_mae`` a clip bootstrap of the absolute errors. The pooled
outputs reach a metric in fold order (the probe concatenates the folds in ``splits.folds`` order); the HEAR
functions slice them back with the fold sizes of ``split_meta``. Module scope: stdlib, numpy and yavih core.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np

from yavih.metrics import EmptyGroup
from yavih.metrics.registry import MetricSpec


def _sibling(name: str):
    """A file next to this one, imported by path (keyed on its content, like yavih loads eval.py)."""
    path = Path(__file__).resolve().with_name(name)
    data = path.read_bytes()
    mod_name = f"yavih_folder_{path.parent.name}_{path.stem}_{hashlib.sha256(data).hexdigest()[:12]}"
    if mod_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(mod_name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception:
            sys.modules.pop(mod_name, None)
            raise
    return sys.modules[mod_name]


hear_score = _sibling("hear_score.py")
countnet_mae = _sibling("countnet_mae.py")

__all__ = ["METRICS", "fold_scores", "top1_acc_mean", "top1_acc_std", "top1_acc_per_fold", "top1_acc_floor", "top1_correct",
           "predicted_counts", "count_mae", "count_mae_per_count", "count_abs_error"]


def _one_hot(outputs: Any, num_classes: int) -> np.ndarray:
    """Scores ``[n, C]`` pass through; a floor's constant class indices ``[n]`` become one-hot ``[n, C]``."""
    arr = np.asarray(outputs)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 1 and np.issubdtype(arr.dtype, np.integer):
        out = np.zeros((arr.shape[0], num_classes), dtype=np.float32)
        out[np.arange(arr.shape[0]), arr] = 1.0
        return out
    raise ValueError(f"outputs must be scores [n, C] or class indices [n], got shape {arr.shape} dtype {arr.dtype}")


def _num_classes(outputs: Any, split_meta: Any) -> int:
    n = split_meta.get("num_classes") if isinstance(split_meta, dict) else getattr(split_meta, "num_classes", None)
    if n:
        return int(n)
    arr = np.asarray(outputs)
    if arr.ndim == 2:
        return int(arr.shape[1])
    raise ValueError("split_meta['num_classes'] is needed to score class indices")


def _fold_sizes(split_meta: Any, n: int) -> list[tuple[str, int]]:
    folds = split_meta.get("folds") if isinstance(split_meta, dict) else getattr(split_meta, "folds", None)
    if not folds:
        raise ValueError("libricount scores folds: split_meta['folds'] = {fold: {outputs, targets}} is required")
    sizes = [(str(f), int(len(np.asarray(v["targets"])))) for f, v in folds.items()]
    if sum(s for _, s in sizes) != n:
        raise ValueError(f"the folds hold {sum(s for _, s in sizes)} rows, the pooled outputs {n}")
    return sizes


# --------------------------------------------------------------------------- HEAR: top1_acc per fold


def fold_scores(outputs, targets, protocol, split_meta) -> dict[str, dict[str, float]]:
    """``{fold: {"top1_acc": HEAR Top1Accuracy}}`` over the pooled rows sliced back into folds."""
    t = np.asarray(targets).astype(np.int64).ravel()
    c = _num_classes(outputs, split_meta)
    pred = _one_hot(outputs, c)
    if pred.shape[0] != t.shape[0]:
        raise ValueError(f"outputs rows {pred.shape[0]} != targets {t.shape[0]}")
    onehot = np.zeros((t.shape[0], c), dtype=np.float32)
    onehot[np.arange(t.shape[0]), t] = 1.0
    scorer = hear_score.Top1Accuracy(label_to_idx={})
    out: dict[str, dict[str, float]] = {}
    lo = 0
    for fold, size in _fold_sizes(split_meta, t.shape[0]):
        if size == 0:
            raise EmptyGroup(f"fold {fold} holds no scored row")
        out[fold] = {"top1_acc": float(scorer(pred[lo:lo + size], onehot[lo:lo + size]))}
        lo += size
    return out


def top1_acc_mean(outputs, targets, protocol, split_meta) -> float:
    return hear_score.aggregate_test_results(fold_scores(outputs, targets, protocol, split_meta))["top1_acc_mean"]


def top1_acc_std(outputs, targets, protocol, split_meta) -> float:
    return hear_score.aggregate_test_results(fold_scores(outputs, targets, protocol, split_meta))["top1_acc_std"]


def top1_acc_per_fold(outputs, targets, protocol, split_meta) -> list[float]:
    return [v["top1_acc"] for v in fold_scores(outputs, targets, protocol, split_meta).values()]


def top1_acc_floor(outputs, targets, protocol, split_meta) -> float:
    """``top1_acc_mean`` of the floor's constant outputs (each fold's train-majority count)."""
    return top1_acc_mean(outputs, targets, protocol, split_meta)


def top1_correct(outputs, targets, protocol, split_meta) -> np.ndarray:
    """Per row: 1.0 when HEAR's argmax hits the target (the pooled-binomial interval's quantity)."""
    t = np.asarray(targets).astype(np.int64).ravel()
    pred = _one_hot(outputs, _num_classes(outputs, split_meta))
    return (np.argmax(pred, axis=1) == t).astype(np.float64)


# --------------------------------------------------------------------------- CountNet: MAE of the count


def predicted_counts(outputs, targets, protocol, split_meta) -> tuple[np.ndarray, np.ndarray]:
    """``(true count, predicted count)`` per pooled row: the class index is the count; the prediction is the argmax
    class (``np.argmax`` takes the first of tied scores on every CPU), as CountNet's ``predict.count``."""
    t = np.asarray(targets).astype(np.int64).ravel()
    pred = _one_hot(outputs, _num_classes(outputs, split_meta))
    if pred.shape[0] != t.shape[0]:
        raise ValueError(f"outputs rows {pred.shape[0]} != targets {t.shape[0]}")
    if t.shape[0] == 0:
        raise EmptyGroup("no scored row")
    return t, np.argmax(pred, axis=1).astype(np.int64)


def count_mae(outputs, targets, protocol, split_meta) -> float:
    """CountNet ``mae``: mean |predicted - true| count over every pooled held-out clip."""
    t, p = predicted_counts(outputs, targets, protocol, split_meta)
    return float(countnet_mae.mae(t, p))


def count_mae_per_count(outputs, targets, protocol, split_meta) -> list[float]:
    """CountNet ``mae_by_count``: the MAE of the clips of each true count 0 … C-1 (C = the number of classes)."""
    t, p = predicted_counts(outputs, targets, protocol, split_meta)
    c = _num_classes(outputs, split_meta)
    absent = [k for k in range(c) if not np.any(t == k)]
    if absent:  # upstream would return NaN (an empty mean) or a shorter list
        raise EmptyGroup(f"no scored clip of count {absent}")
    return [float(v) for v in countnet_mae.mae_by_count(t, p)]


def count_abs_error(outputs, targets, protocol, split_meta) -> np.ndarray:
    """Per row: |predicted - true| count (``count_mae``'s per-clip quantity, for its bootstrap interval)."""
    t, p = predicted_counts(outputs, targets, protocol, split_meta)
    return np.abs(p - t).astype(np.float64)


_SRC = "hear-eval-kit heareval/score.py Top1Accuracy + predictions/task_predictions.py aggregate_test_results"
_CN = "CountNet eval.py"

METRICS: dict[str, MetricSpec] = {
    "top1_acc_mean": MetricSpec(
        name="top1_acc_mean", fn=top1_acc_mean, readouts=frozenset({"clf"}), per_clip=top1_correct,
        ci=frozenset({"pooled_binomial"}),
        description=f"HEAR top1_acc per held-out fold, mean over the folds ({_SRC})"),
    "top1_acc_std": MetricSpec(
        name="top1_acc_std", fn=top1_acc_std, readouts=frozenset({"clf"}), higher_is_better=False,
        description=f"HEAR top1_acc_std: sample std (ddof 1) of the fold scores ({_SRC})"),
    "top1_acc_per_fold": MetricSpec(
        name="top1_acc_per_fold", fn=top1_acc_per_fold, readouts=frozenset({"clf"}), shape="list",
        description=f"HEAR top1_acc of each held-out fold, splits.folds order ({_SRC})"),
    "top1_acc_floor": MetricSpec(
        name="top1_acc_floor", fn=top1_acc_floor, readouts=frozenset({"clf"}), kind="floor", higher_is_better=True,
        floor_of=("top1_acc_mean",),
        description="top1_acc_mean of each fold's train-majority count (label-only floor)"),
    "count_mae": MetricSpec(
        name="count_mae", fn=count_mae, readouts=frozenset({"clf"}), higher_is_better=False, per_clip=count_abs_error,
        ci=frozenset({"bootstrap_clip"}),
        description=f"mean absolute error of the argmax count over the pooled held-out clips ({_CN} mae, 'Mean MAE')"),
    "count_mae_per_count": MetricSpec(
        name="count_mae_per_count", fn=count_mae_per_count, readouts=frozenset({"clf"}), shape="list",
        higher_is_better=False,
        description=f"mean absolute error of the argmax count per true count 0..10 ({_CN} mae_by_count, 'MAE per Count')"),
}
