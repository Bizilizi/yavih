"""HEAR 2021's readout and decoding for event tasks: frame labels, the frame-wise MLP, its grid and the event decoder.

Source: hear-eval-kit (https://github.com/hearbenchmark/hear-eval-kit @ ``855964977238e89dfc76394aa11c37010edb6f20``,
tag v2021.1.3, Apache-2.0). Copied, each block marked below:

* ``heareval/embeddings/task_embeddings.py``: ``get_labels_for_timestamps`` (a frame at ``t`` ms carries every event
  with ``start <= t < end + 0.0001``, the ``intervaltree`` query ``tree[t]``) and the training-file order of
  ``task_embeddings`` / ``memmap_embeddings`` (``prng = random.Random(); prng.seed(0)``, the train split's files, in
  the order of its sorted ``train.json`` keys, shuffled by ``prng`` first, frames kept in time order). Changes: no
  ``intervaltree``; arrays in and out.
* ``heareval/predictions/task_predictions.py``: ``TASK_SPECIFIC_PARAM_GRID``, ``PARAM_GRID`` and
  ``EVENT_POSTPROCESSING_GRID`` (torch classes and functions named by strings, resolved in :func:`build_predictor`),
  ``FullyConnectedPrediction`` (:func:`build_predictor`), ``create_events_from_prediction`` and
  ``get_events_for_all_files``, and the grid order of ``task_predictions`` (``list(ParameterGrid(final_grid))``
  shuffled by ``random.shuffle`` right after ``seed_everything(42)``, the first ``grid_points`` = 8 kept; the
  runner's default). Changes: ``scipy.ndimage.median_filter`` transcribed in numpy (:func:`median_filter`, pinned to
  scipy by the folder test), ``more_itertools.consecutive_groups`` by a run scan, ``sklearn``'s ``ParameterGrid`` by
  :func:`parameter_grid` (the same order: keys sorted, the last key varying fastest), tensors by numpy arrays; torch
  is imported inside :func:`build_predictor` only.

The training loop itself (``EventPredictionModel`` under PyTorch Lightning's ``Trainer`` with ``ModelCheckpoint``
and ``EarlyStopping``) is re-expressed without Lightning in ``sed.py`` (``fit_grid_point``), which says what it keeps.
Module scope: standard library and numpy.
"""

from __future__ import annotations

import copy
import itertools
import random
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

__all__ = ["TASK_NAME", "TASK_SPECIFIC_PARAM_GRID", "PARAM_GRID", "EVENT_POSTPROCESSING_GRID", "GRID_POINTS", "GRID_SEED",
           "get_labels_for_timestamps", "train_file_order", "parameter_grid", "grid_confs", "build_predictor", "median_filter",
           "create_events_from_prediction", "get_events_for_all_files", "postprocessing_confs"]

TASK_NAME = "dcase2016_task2"

# --------------------------------------------------------------------------- heareval/predictions/task_predictions.py

TASK_SPECIFIC_PARAM_GRID = {
    "dcase2016_task2": {
        # sed_eval is very slow
        "check_val_every_n_epoch": [10],
    }
}

PARAM_GRID = {
    "hidden_layers": [1, 2],
    "hidden_dim": [1024],
    # Encourage 0.5
    "dropout": [0.1],
    "lr": [3.2e-3, 1e-3, 3.2e-4, 1e-4],
    "patience": [20],
    "max_epochs": [500],
    "check_val_every_n_epoch": [3],
    "batch_size": [1024],
    "hidden_norm": ["torch.nn.BatchNorm1d"],
    "norm_after_activation": [False],
    "embedding_norm": ["torch.nn.Identity"],
    "initialization": ["torch.nn.init.xavier_uniform_", "torch.nn.init.xavier_normal_"],
    "optim": ["torch.optim.Adam"],
}

# These are good for dcase, change for other event-based secret tasks
EVENT_POSTPROCESSING_GRID = {
    "median_filter_ms": [250],
    "min_duration": [125, 250],
}

#: heareval/predictions/runner.py: ``grid_points: int = 8`` (the randomized grid search's default size)
GRID_POINTS = 8
#: task_predictions: ``seed_everything(42, workers=False)`` precedes ``random.shuffle(confs)``
GRID_SEED = 42
#: create_events_from_prediction's default threshold (never part of a grid)
THRESHOLD = 0.5


def parameter_grid(grid: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """``list(sklearn.model_selection.ParameterGrid(grid))`` for one dict: keys sorted, ``itertools.product`` over
    their value lists (the last key varies fastest)."""
    items = sorted(grid.items())
    keys, values = zip(*items, strict=True)
    return [dict(zip(keys, v, strict=True)) for v in itertools.product(*values)]


def grid_confs(task_name: str = TASK_NAME, grid_points: int = GRID_POINTS, *, base: Mapping[str, Sequence[Any]] | None = None) -> list[dict[str, Any]]:
    """The grid points ``task_predictions`` trains, in its order: ``PARAM_GRID`` updated with the task's
    ``TASK_SPECIFIC_PARAM_GRID``, ``ParameterGrid``, shuffled by ``random`` seeded 42, the first ``grid_points``.
    ``base`` replaces ``PARAM_GRID`` (the folder's test-only fast configuration)."""
    final_grid = copy.copy(dict(base if base is not None else PARAM_GRID))
    if task_name in TASK_SPECIFIC_PARAM_GRID:
        final_grid.update(TASK_SPECIFIC_PARAM_GRID[task_name])
    confs = parameter_grid(final_grid)
    random.Random(GRID_SEED).shuffle(confs)
    return confs[:grid_points]


def postprocessing_confs(grid: Mapping[str, Sequence[Any]] = EVENT_POSTPROCESSING_GRID) -> list[tuple[tuple[str, Any], ...]]:
    """``[tuple(d.items()) for d in ParameterGrid(postprocessing_grid)]``: the keys of one postprocessing."""
    return [tuple(d.items()) for d in parameter_grid(grid)]


def build_predictor(nfeatures: int, nlabels: int, conf: Mapping[str, Any]) -> Any:
    """``FullyConnectedPrediction(nfeatures, nlabels, "multilabel", conf)``: ``hidden_layers`` x (Linear(curdim,
    hidden_dim), its weight initialised by ``conf["initialization"]`` with ``gain=calculate_gain(last_activation)``,
    BatchNorm1d, Dropout, ReLU), then the projection Linear(curdim, nlabels) initialised the same way; the logits are
    ``forward_logit``, the loss ``BCEWithLogitsLoss`` (mean), the prediction ``Sigmoid``. Biases keep torch's
    default initialisation, as upstream. Change: the module is built here (``torch`` imported on call); the
    ``initialization`` / ``hidden_norm`` names resolve to the torch objects ``PARAM_GRID`` holds upstream."""
    import torch

    def resolve(name: Any) -> Any:
        if not isinstance(name, str):
            return name
        obj: Any = torch
        for part in name.split(".")[1:]:
            obj = getattr(obj, part)
        return obj

    init = resolve(conf["initialization"])
    hidden_norm = resolve(conf["hidden_norm"])

    class FullyConnectedPrediction(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()

            hidden_modules: list[torch.nn.Module] = []
            curdim = nfeatures
            # Honestly, we don't really know what activation preceded
            # us for the final embedding.
            last_activation = "linear"
            if conf["hidden_layers"]:
                for _ in range(conf["hidden_layers"]):
                    linear = torch.nn.Linear(curdim, conf["hidden_dim"])
                    init(
                        linear.weight,
                        gain=torch.nn.init.calculate_gain(last_activation),
                    )
                    hidden_modules.append(linear)
                    if not conf["norm_after_activation"]:
                        hidden_modules.append(hidden_norm(conf["hidden_dim"]))
                    hidden_modules.append(torch.nn.Dropout(conf["dropout"]))
                    hidden_modules.append(torch.nn.ReLU())
                    if conf["norm_after_activation"]:
                        hidden_modules.append(hidden_norm(conf["hidden_dim"]))
                    curdim = conf["hidden_dim"]
                    last_activation = "relu"

                self.hidden = torch.nn.Sequential(*hidden_modules)
            else:
                self.hidden = torch.nn.Identity()  # type: ignore
            self.projection = torch.nn.Linear(curdim, nlabels)

            init(
                self.projection.weight, gain=torch.nn.init.calculate_gain(last_activation)
            )
            self.activation = torch.nn.Sigmoid()
            self.logit_loss = torch.nn.BCEWithLogitsLoss()

        def forward_logit(self, x: torch.Tensor) -> torch.Tensor:
            x = self.hidden(x)
            x = self.projection(x)
            return x

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.forward_logit(x)
            x = self.activation(x)
            return x

    return FullyConnectedPrediction()


def median_filter(x: np.ndarray, width: int) -> np.ndarray:
    """``scipy.ndimage.median_filter(x, size=(width, 1))`` with its defaults (``mode="reflect"``, ``origin=0``): along
    axis 0, output ``i`` is the element of rank ``width // 2`` (the upper median for an even width) of the inputs
    ``i - width // 2 … i - width // 2 + width - 1``, the edges extended by reflection about the edge (``d c b a | a b
    c d | d c b a``, numpy's ``symmetric``)."""
    x = np.asarray(x)
    if width <= 1:
        return x.copy()
    lo = width // 2
    padded = np.pad(x, ((lo, width - 1 - lo), (0, 0)), mode="symmetric")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width, axis=0)  # [T, C, width]
    return np.partition(windows, lo, axis=-1)[..., lo].astype(x.dtype, copy=False)


def create_events_from_prediction(
    timestamps: np.ndarray,
    predictions: np.ndarray,
    idx_to_label: Mapping[int, str],
    threshold: float = THRESHOLD,
    median_filter_ms: float = 150,
    min_duration: float = 60.0,
) -> list[dict[str, Any]]:
    """
    Takes a set of prediction tensors keyed on timestamps and generates events.
    (This is for one particular audio scene.)
    We convert the prediction tensor to a binary label based on the threshold value. Any
    events occurring at adjacent timestamps are considered to be part of the same event.
    This loops through and creates events for each label class.
    We optionally apply median filtering to predictions.
    We disregard events that are less than the min_duration milliseconds.

    Change: ``prediction_dict`` ({timestamp: probabilities}) is passed as ``timestamps [T]`` (ms) and
    ``predictions [T, C]``, one row per distinct timestamp (:func:`get_events_for_all_files` builds them).

    Returns:
        A list of dicts withs keys "label", "start", and "end"
    """
    # Make sure the timestamps are in the correct order
    order = np.argsort(timestamps, kind="stable")
    timestamps = np.asarray(timestamps, dtype=np.float64)[order]

    # Create a sorted numpy matrix of frame level predictions for this file. We convert
    # to a numpy array here before applying a median filter.
    predictions = np.asarray(predictions)[order]

    # Optionally apply a median filter here to smooth out events.
    # Change: a file with fewer than two frames has no hop (upstream: the mean of an empty diff) and is not filtered.
    ts_diff = np.mean(np.diff(timestamps)) if len(timestamps) > 1 else np.inf
    if median_filter_ms:
        filter_width = int(round(median_filter_ms / ts_diff))
        if filter_width:
            predictions = median_filter(predictions, filter_width)

    # Convert probabilities to binary vectors based on threshold
    predictions = (predictions > threshold).astype(np.int8)

    events = []
    for label in range(predictions.shape[1]):
        for startidx, endidx in _consecutive_groups(np.where(predictions[:, label])[0]):
            start = timestamps[startidx]
            end = timestamps[endidx]
            # Add event if greater than the minimum duration threshold
            if end - start >= min_duration:
                events.append(
                    {"label": idx_to_label[label], "start": float(start), "end": float(end)}
                )

    # This is just for pretty output, not really necessary
    events.sort(key=lambda k: k["start"])
    return events


def _consecutive_groups(idx: np.ndarray) -> list[tuple[int, int]]:
    """``more_itertools.consecutive_groups`` over sorted indices → ``(first, last)`` of every run."""
    if len(idx) == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) != 1)
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [len(idx) - 1]])
    return [(int(idx[s]), int(idx[e])) for s, e in zip(starts, ends, strict=True)]


def get_events_for_all_files(
    per_file: Mapping[str, tuple[np.ndarray, np.ndarray]],
    idx_to_label: Mapping[int, str],
    postprocessing_grid: Mapping[str, Sequence[Any]] = EVENT_POSTPROCESSING_GRID,
    postprocessing: tuple[tuple[str, Any], ...] | None = None,
) -> dict[tuple[tuple[str, Any], ...], dict[str, list[dict[str, Any]]]]:
    """
    Produces lists of events from a set of frame based label probabilities.

    If no postprocessing is specified (during training), we try a
    variety of ways of postprocessing the predictions into events,
    from the postprocessing_grid including median filtering and
    minimum event length.

    If postprocessing is specified (during test, chosen at the best
    validation epoch), we use this postprocessing.

    Change: the frames are passed per file, ``{file name: (timestamps [T] ms, predictions [T, C])}``, where upstream
    splits one concatenated tensor by file name into a ``{timestamp: prediction}`` dict per file (its keys are
    timestamp tensors, so no two frames merge). A HEAR model gives one embedding per timestamp; ``sed.py`` hands one
    frame per distinct timestamp in the same way.

    Returns:
        A dictionary from filtering params to the following values:
        A dictionary of lists of events keyed on the filename slug.
        The event list is of dicts of the following format:
            {"label": str, "start": float ms, "end": float ms}
    """
    event_dict: dict[tuple[tuple[str, Any], ...], dict[str, list[dict[str, Any]]]] = {}
    confs = [postprocessing] if postprocessing else postprocessing_confs(postprocessing_grid)
    for postprocess in confs:
        event_dict[postprocess] = {}
        for slug, (timestamps, predictions) in per_file.items():
            event_dict[postprocess][slug] = create_events_from_prediction(
                timestamps, predictions, idx_to_label, **dict(postprocess)
            )
    return event_dict


# --------------------------------------------------------------------------- heareval/embeddings/task_embeddings.py


def get_labels_for_timestamps(events: Sequence[tuple[float, float, int]], timestamps: np.ndarray, num_classes: int) -> np.ndarray:
    """``get_labels_for_timestamps`` for one file as a multi-hot matrix ``float32 [T, C]``: frame ``t`` (ms) carries
    class ``c`` when an event ``(start_ms, end_ms, c)`` has ``start <= t < end + 0.0001`` (``tree.addi(start, end +
    0.0001)``, ``tree[t]``; "We add 0.0001 so that the end also includes the event")."""
    t = np.asarray(timestamps, dtype=np.float64)
    y = np.zeros((len(t), int(num_classes)), dtype=np.float32)
    for start, end, c in events:
        y[(t >= start) & (t < end + 0.0001), int(c)] = 1.0
    return y


def train_file_order(train_files: Sequence[str]) -> list[str]:
    """The order of the train split's files in HEAR's memmap: ``random.Random()`` seeded 0, the split's files in the
    order of its ``train.json`` keys (sorted file names in HEAR's published task), shuffled first (train is the first
    of ``metadata["splits"]``). The training dataloader reads them in this order every epoch: ``shuffle`` is
    ``in_memory and split_name == "train"``, and ``split_name`` is the list ``["train"]``, so it stays False."""
    prng = random.Random()
    prng.seed(0)
    files = sorted(train_files)
    prng.shuffle(files)
    return files
