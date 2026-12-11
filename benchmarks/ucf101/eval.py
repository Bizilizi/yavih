"""``ucf101``: the authors' three train/test splits, each scored by the core ``clf`` probe; the headline is the
accuracy averaged over the three splits.

The official protocol (https://www.crcv.ucf.edu/data/UCF101.php, "please follow Three Train/Test Splits") trains
and tests three times. Split k tests the clips of groups 7k-6..7k and trains on the 18 other groups, so groups
22-25 are trained on in every split and tested in none. The core ``clf`` readout under ``splits.folds`` holds every
fold out once against all the others, which would also score groups 22-25 and train three folds where the authors
train four. This scorer is the core one with exactly that difference:

* the manifest's ``split`` is the group block (``g01_07``, ``g08_14``, ``g15_21``, ``g22_25``; ``splits.folds``);
* split k trains the core ``clf`` probe (``attentive_probe_v1``, the pinned ``clf`` schedule, ``ce``) on every block
  but ``HELD_OUT[k - 1]`` and scores that block; ``ALWAYS_TRAIN`` is never scored;
* the core metrics read the three splits as folds: ``acc_mean`` (headline, the mean of the three split accuracies,
  the authors' number), ``acc_per_fold`` (splits 1, 2, 3; split 1 alone is the number most frozen-feature papers
  quote), ``acc_pstd``, ``n_folds`` (3), the pooled Wilson interval (``ci: pooled_binomial``) and ``acc_floor`` (each
  split's train-majority class on its test clips, pooled).

Nothing else is the folder's: head, loss, schedule, targets, floors and metrics are the core's (``family="clf"``). The
driver :func:`run_ucf101` is ``yavih.readouts.clf._run_folds`` (yavih core) with the fold loop replaced by the three
official (train, test) pairs; the conformance population is the core ``clf`` folds population with the
``ALWAYS_TRAIN`` fold's scored rows removed. Module scope: stdlib, numpy and yavih core (torch is imported by the
core trainer when the driver runs).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from yavih.readouts import clf as _clf
from yavih.readouts.registry import Scorer

#: The official splits 1, 2, 3: the group block each one tests (it trains on every other block).
HELD_OUT: tuple[str, ...] = ("g01_07", "g08_14", "g15_21")
#: Groups 22-25: in the training set of every split, in no test set.
ALWAYS_TRAIN = "g22_25"
FOLDS: tuple[str, ...] = (*HELD_OUT, ALWAYS_TRAIN)

__all__ = ["ALWAYS_TRAIN", "FOLDS", "HELD_OUT", "SCORER", "official_pairs", "run_ucf101"]


def official_pairs(folds: list[str]) -> list[tuple[list[str], str]]:
    """``[(train blocks, test block)]`` of the three official splits, in split order, for the folds of a run."""
    if sorted(folds) != sorted(FOLDS):
        from yavih.readouts.base import ProbeRefused

        raise ProbeRefused("E_SCHEMA", f"ucf101 scores the folds {list(FOLDS)}, the benchmark declares {folds}")
    return [([g for g in folds if g != held], held) for held in HELD_OUT]


def run_ucf101(ctx: Any) -> dict:
    """Fit + score one seed over the three official splits; the result blocks of ``result.json``.

    A copy of ``yavih.readouts.clf._run_folds`` (yavih core, clf readout version 1); changed: the loop runs over
    :func:`official_pairs` (three fits, the train set of each holding ``ALWAYS_TRAIN``) instead of holding out every
    fold, and the fits are tagged ``split<k>``. Each fit's record carries the selection rows the folder declares
    (``protocol.holdout_groups``), as the core driver's does."""
    from yavih.readouts.base import evaluate_metrics

    fit = _clf._fit
    fit.prepare(ctx)
    num_classes = fit.num_classes(ctx)
    pairs = official_pairs(list(ctx.roles["folds"]))
    held = [f for _, f in pairs]
    per_fold: dict[str, dict[str, Any]] = {}
    outs, tgts, rows, fold_idx, floor_outs, fits, train_ts = [], [], [], [], [], [], []
    backend = None
    for k, (train_blocks, f) in enumerate(pairs):
        ctx.check_interrupt()
        arm = _clf._fit_and_score(ctx, train_blocks, [f], num_classes=num_classes, tag=f"split{k + 1}")
        per_fold[f] = {"outputs": arm["outputs"], "targets": arm["targets"], "rows": arm["rows"], "clip_ids": arm["clip_ids"], "n_train": int(arm["n_train"])}
        outs.append(arm["outputs"])
        tgts.append(arm["targets"])
        rows.append(arm["rows"])
        fold_idx.append(np.full(len(arm["rows"]), k, dtype=np.int64))
        floor_outs.append(np.asarray(arm["floor_outputs"]))
        fits.append({"fold": f, **fit.fit_record(arm["fit"]), **_clf._holdout_block(arm["holdout"])})
        train_ts.append(arm["train_targets"])
        backend = backend or arm["backend"]
    outputs = np.concatenate(outs, axis=0)
    targets = _clf._concat_targets(tgts)
    all_rows = np.concatenate(rows)
    floor_pooled = np.concatenate(floor_outs, axis=0)
    split_meta = _clf._base_meta(ctx, num_classes)
    split_meta.update(
        n_train=int(round(float(np.mean([p["n_train"] for p in per_fold.values()])))),
        n_eval=int(len(all_rows)), n_val=int(round(float(np.mean([f["n_val"] for f in fits])))),
        train_targets=np.concatenate(train_ts, axis=0),
        eval_rows=all_rows, eval_clip_ids=[c for p in per_fold.values() for c in p["clip_ids"]],
        folds=per_fold, n_folds=len(held),
    )
    blocks = evaluate_metrics(
        ctx.metric_specs, outputs=outputs, targets=targets, protocol=ctx.protocol,
        split_meta=split_meta, floor_outputs=floor_pooled, ci=ctx.ci,
        scorer=ctx.scorer(held, all_rows, targets),
    )
    # the probe block summarizes the splits: epochs/best_epoch are means, selected_lr from the first split
    rec = {
        "selected_lr": fits[0]["selected_lr"],
        "epochs_run": int(round(float(np.mean([f["epochs_run"] for f in fits])))),
        "best_epoch": int(round(float(np.mean([f["best_epoch"] for f in fits])))),
        "stop": ",".join(sorted({f["stop"] for f in fits})),
        "n_train": int(split_meta["n_train"]),
        "n_val": int(split_meta["n_val"]),
        "s_per_epoch": float(np.mean([f["s_per_epoch"] for f in fits])),
    }
    return {
        **blocks,
        "probe": rec,
        "fit": {**rec, "folds": fits, "lr_grid": list(ctx.cfg.lr_grid), "device": ctx.device},
        "eval_outputs": outputs,
        "eval_rows": all_rows,
        "extra_arrays": {"eval_fold_index": np.concatenate(fold_idx)},
        "backend": backend,
        "timing": _clf._timing_block(ctx, rec["s_per_epoch"]),
        "samples": ([{"role": "eval", "outputs": outputs, "targets": targets, "rows": all_rows,
                      "clip_ids": split_meta["eval_clip_ids"], "folds": [held[int(k)] for k in np.concatenate(fold_idx)]}]
                    if ctx.log_samples else None),
    }


def _population(ctx: Any, tag: str) -> dict[str, Any]:
    """The conformance population: the core ``clf`` folds population (each fold scored by a probe trained on all
    the others, which for the three held-out blocks are exactly the official training sets) without the
    ``ALWAYS_TRAIN`` fold's scored rows, which no official split tests."""
    from yavih.conformance import population_builder

    pop = population_builder(_clf.SCORER)(ctx, tag)
    meta = dict(pop["split_meta"])
    folds = list(meta["folds"])
    official_pairs(folds)  # the folds this scorer expects
    keep = [f for f in folds if f != ALWAYS_TRAIN]
    n_eval = [len(meta["folds"][f]["rows"]) for f in folds]
    n_train = [int(meta["folds"][f]["n_train"]) for f in folds]

    def pieces(arr: Any, sizes: list[int]) -> dict[str, Any]:
        edges = np.cumsum([0, *sizes])
        return {f: arr[edges[i]:edges[i + 1]] for i, f in enumerate(folds)}

    floors = pieces(np.asarray(pop["floor_outputs"]), n_eval)
    train_t = pieces(np.asarray(meta["train_targets"]), n_train)
    per_fold = {f: meta["folds"][f] for f in keep}
    all_rows = np.concatenate([per_fold[f]["rows"] for f in keep])
    targets = _clf._concat_targets([per_fold[f]["targets"] for f in keep])
    meta.update(folds=per_fold, n_folds=len(keep), n_eval=int(len(all_rows)), eval_rows=all_rows,
                n_train=int(round(float(np.mean([per_fold[f]["n_train"] for f in keep])))),
                train_targets=np.concatenate([train_t[f] for f in keep], axis=0),
                eval_clip_ids=[c for f in keep for c in per_fold[f]["clip_ids"]])
    if isinstance(targets, dict):
        meta["sets"] = targets
    return {"outputs": np.concatenate([per_fold[f]["outputs"] for f in keep], axis=0), "targets": targets, "split_meta": meta,
            "floor_outputs": np.concatenate([floors[f] for f in keep], axis=0), "eval_splits": keep, "eval_rows": all_rows}


#: The core ``clf`` scorer under this folder's name, with the three-split driver and its conformance population.
SCORER: Scorer = dataclasses.replace(
    _clf.SCORER, name="ucf101", version=1, module=__name__, family="clf", score=run_ucf101,
    conformance_population=_population,
)
