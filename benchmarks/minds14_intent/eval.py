"""``minds14_intent``: MAEB's ``MInDS14``, one core ``clf`` probe per (language, fold); the headline is MAEB's task
score, the accuracy averaged over the five folds of each language and then over the 12 languages.

MAEB (mteb @ ``9ce1378a8cc2c92d68a8caf54f138f79de02cba7``) evaluates each language subset on its own
(``mteb/abstasks/classification.py`` ``evaluate`` loops over ``hf_subsets``; ``_evaluate_subset_cross_validation``
splits the subset with ``KFold(5, shuffle=True, random_state=42)``, fits one classifier per fold on the other four
folds of that subset and scores the held-out fold; ``_calculate_avg_scores`` averages the fold scores). The task's
score is the mean of the 12 subsets' ``accuracy`` (its ``main_score``). A language's classifier never sees
another language. The core ``clf`` readout under ``splits.folds`` holds every fold out against all the others, which
here would train one pooled probe on 59 folds of 12 languages. This scorer is the core one with exactly that
difference:

* the manifest's ``split`` is ``<lang>_f<k>`` (the KFold test fold ``k`` of a row within its language; 60 values in
  ``splits.folds``, language by language);
* for each language and fold, the core ``clf`` probe (``attentive_probe_v1``, ``ce``, this folder's schedule
  :data:`TRAIN`, selection rows carved from its training rows) trains on the four other folds of that language and
  scores the held-out fold (:func:`language_pairs`): 60 fits;
* ``acc_lang_mean`` (headline): per language, the mean over its five folds of the fold accuracy (argmax against the
  label, scikit-learn's ``accuracy_score`` in MAEB), then the mean over the 12 languages (MAEB's ``_calculate_avg_scores``
  and the task's mean over subsets, transcribed); ``acc_per_language``: the 12 language scores, alphabetical order;
  ``acc_lang_mean_floor``: the same score of each fit's train-majority intent (the label-only floor);
  the pooled Wilson interval over the 6 951 held-out rows (``ci: pooled_binomial``, from :func:`correct`).

Head, loss, targets and floors are the core's (``family="clf"``); the schedule is this folder's (:data:`TRAIN`: a
fit has a few hundred rows, which the core ``clf`` schedule leaves untrained). The driver :func:`run_minds14` is
``yavih.readouts.clf._run_folds`` (yavih core) with the fold loop replaced by the 60 (language, fold) pairs; the
conformance population (:func:`_population`) is the core ``clf`` folds population with each fold's training rows
drawn from its own language only. Module scope: stdlib, numpy and yavih core (torch is imported by the core trainer
when the driver runs).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import numpy as np

from yavih.metrics.registry import MetricSpec
from yavih.readouts import clf as _clf
from yavih.readouts.registry import Scorer

#: MAEB's 12 evaluated subsets (m_in_ds14.py ``EVAL_LANGS_MAP``), alphabetical: the order of ``splits.folds``.
LANGUAGES: tuple[str, ...] = ("cs-CZ", "de-DE", "en-GB", "es-ES", "fr-FR", "it-IT", "ko-KR", "nl-NL", "pl-PL", "pt-PT",
                              "ru-RU", "zh-CN")
N_SPLITS = 5


def split_name(lang: str, k: int) -> str:
    """``cs-CZ``, fold 0 -> ``cs_cz_f0`` (make_manifest.py writes the same)."""
    return f"{lang.lower().replace('-', '_')}_f{k}"


FOLDS: tuple[str, ...] = tuple(split_name(lang, k) for lang in LANGUAGES for k in range(N_SPLITS))
_LANG_OF: dict[str, str] = {split_name(lang, k): lang for lang in LANGUAGES for k in range(N_SPLITS)}

__all__ = ["FOLDS", "LANGUAGES", "METRICS", "SCORER", "acc_lang_mean", "acc_per_language", "language_pairs",
           "language_scores", "run_minds14"]


def language_pairs(folds: list[str]) -> list[tuple[list[str], str]]:
    """``[(train folds, test fold)]``: every fold of :data:`FOLDS` held out once against the four other folds of its
    own language, in ``splits.folds`` order."""
    if list(folds) != list(FOLDS):
        from yavih.readouts.base import ProbeRefused

        raise ProbeRefused("E_SCHEMA", f"minds14_intent scores the folds {list(FOLDS)}, the benchmark declares {list(folds)}")
    return [([g for g in folds if _LANG_OF[g] == _LANG_OF[f] and g != f], f) for f in folds]


def run_minds14(ctx: Any) -> dict:
    """Fit + score one seed over the 60 (language, fold) pairs; the result blocks of ``result.json``.

    A copy of ``yavih.readouts.clf._run_folds`` (yavih core, clf readout version 1); changed: the loop runs over
    :func:`language_pairs` (each fit trains on the four other folds of the held-out fold's language) instead of
    holding every fold out against all the others. Each fit's record carries its selection rows, as the core
    driver's does."""
    from yavih.readouts.base import evaluate_metrics

    fit = _clf._fit
    fit.prepare(ctx)
    num_classes = fit.num_classes(ctx)
    pairs = language_pairs(list(ctx.roles["folds"]))
    held = [f for _, f in pairs]
    per_fold: dict[str, dict[str, Any]] = {}
    outs, tgts, rows, fold_idx, floor_outs, fits, train_ts = [], [], [], [], [], [], []
    backend = None
    for k, (train_folds, f) in enumerate(pairs):
        ctx.check_interrupt()
        arm = _clf._fit_and_score(ctx, train_folds, [f], num_classes=num_classes, tag=f"fold{k}")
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
    # the probe block summarizes the fits: epochs/best_epoch are means, selected_lr from the first fit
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


# ----------------------------------------------------------------------------- metrics


def _folds_meta(split_meta: Any) -> Mapping[str, Any]:
    folds = split_meta.get("folds") if isinstance(split_meta, Mapping) else getattr(split_meta, "folds", None)
    if not isinstance(folds, Mapping) or not folds:
        raise ValueError("minds14_intent scores folds: split_meta['folds'] = {fold: {outputs, targets}} is required")
    return folds


def correct(outputs: Any, targets: Any, protocol: Any = None, split_meta: Any = None) -> np.ndarray:
    """Per row: 1.0 when the argmax of the outputs (or a floor's class index) is the label, else 0.0."""
    t = np.asarray(targets).astype(np.int64).ravel()
    out = np.asarray(outputs)
    pred = np.argmax(out, axis=1) if out.ndim == 2 else out.astype(np.int64).ravel()
    if pred.shape != t.shape:
        raise ValueError(f"outputs rows {pred.shape} do not match targets {t.shape}")
    return (pred == t).astype(np.float64)


def language_scores(outputs, targets, protocol, split_meta) -> dict[str, float]:
    """``{language: mean over its folds of the fold accuracy}`` over the pooled rows, which arrive in
    ``split_meta['folds']`` order and are sliced back with the fold sizes (MAEB: ``accuracy_score`` per fold,
    ``_calculate_avg_scores`` per subset). A language with no scored fold is left out (a smoke run)."""
    c = correct(outputs, targets)
    sizes = [(str(fold), int(len(np.asarray(v["targets"])))) for fold, v in _folds_meta(split_meta).items()]
    if sum(n for _, n in sizes) != c.shape[0]:
        raise ValueError(f"the folds hold {sum(n for _, n in sizes)} rows, the pooled outputs {c.shape[0]}")
    per_lang: dict[str, list[float]] = {}
    lo = 0
    for fold, n in sizes:
        if n:
            per_lang.setdefault(_LANG_OF.get(fold, fold), []).append(float(c[lo:lo + n].mean()))
        lo += n
    return {lang: float(np.mean(per_lang[lang])) for lang in sorted(per_lang)}


def acc_lang_mean(outputs, targets, protocol, split_meta) -> float:
    """MAEB's MInDS14 score: the mean over the languages of their fold-averaged accuracy."""
    scores = language_scores(outputs, targets, protocol, split_meta)
    if not scores:
        from yavih.metrics import EmptyGroup

        raise EmptyGroup("acc_lang_mean: no scored row")
    return float(np.mean(list(scores.values())))


def acc_per_language(outputs, targets, protocol, split_meta) -> list[float]:
    """The 12 language scores in :data:`LANGUAGES` order; a language with no scored row raises ``EmptyGroup``."""
    scores = language_scores(outputs, targets, protocol, split_meta)
    missing = [lang for lang in LANGUAGES if lang not in scores]
    if missing:
        from yavih.metrics import EmptyGroup

        raise EmptyGroup(f"acc_per_language: no scored row of {missing}")
    return [scores[lang] for lang in LANGUAGES]


def acc_lang_mean_floor(outputs, targets, protocol, split_meta) -> float:
    """``acc_lang_mean`` of the floor's constant outputs (each fit's train-majority intent)."""
    return acc_lang_mean(outputs, targets, protocol, split_meta)


_SRC = ("mteb abstasks/classification.py: accuracy_score per fold, _calculate_avg_scores per language subset, "
        "the mean over MInDS14's 12 subsets")

METRICS: dict[str, MetricSpec] = {
    "acc_lang_mean": MetricSpec(
        name="acc_lang_mean", fn=acc_lang_mean, readouts=frozenset({"clf"}), per_clip=correct,
        ci=frozenset({"pooled_binomial"}),
        description=f"accuracy per held-out fold, mean over a language's 5 folds, mean over the 12 languages ({_SRC})"),
    "acc_per_language": MetricSpec(
        name="acc_per_language", fn=acc_per_language, readouts=frozenset({"clf"}), shape="list",
        description=f"the fold-averaged accuracy of each language, alphabetical order ({_SRC})"),
    "acc_lang_mean_floor": MetricSpec(
        name="acc_lang_mean_floor", fn=acc_lang_mean_floor, readouts=frozenset({"clf"}), kind="floor",
        higher_is_better=True, floor_of=("acc_lang_mean",),
        description="acc_lang_mean of each fit's train-majority intent (label-only floor)"),
}


# ----------------------------------------------------------------------------- conformance


def _population(ctx: Any, tag: str) -> dict[str, Any]:
    """The conformance population: the core ``clf`` folds population (``yavih.conformance``), with each fold's
    training rows (and so its floor) drawn from the four other folds of its own language."""
    from yavih import conformance as C

    pop = C.POPULATION["clf"]
    num_classes = ctx.bench.num_classes
    base = {"readout": "clf", "label_kind": ctx.label_kind, "num_classes": num_classes, "chance": dict(ctx.chance),
            "bootstrap": dict(ctx.bootstrap or {}), "seed": 0, "floor": None, "folds": None, "sets": None}
    pairs = language_pairs(list(ctx.roles["folds"]))
    per_fold: dict[str, dict[str, Any]] = {}
    outs, tgts, rows, floors_, train_ts, ids_all = [], [], [], [], [], []
    for k, (train_folds, f) in enumerate(pairs):
        train_t, _, _ = C._clf_role(ctx, train_folds, pop["fold"], num_classes=num_classes, role="train", tag=tag)
        eval_t, eval_rows, ids = C._clf_role(ctx, [f], pop["fold"], num_classes=num_classes, role="eval", tag=tag)
        out = C._logits(f"{tag}:fold{k}:outputs", (len(eval_rows), num_classes))
        per_fold[f] = {"outputs": out, "targets": eval_t, "rows": eval_rows, "clip_ids": ids, "n_train": int(len(train_t))}
        outs.append(out)
        tgts.append(eval_t)
        rows.append(eval_rows)
        floors_.append(np.asarray(C._floor(ctx, train_t, len(eval_rows), num_classes=num_classes)))
        train_ts.append(train_t)
        ids_all.extend(ids)
    all_rows = np.concatenate(rows)
    targets = C._concat(tgts)
    held = [f for _, f in pairs]
    meta = dict(base, n_train=int(round(float(np.mean([p["n_train"] for p in per_fold.values()])))), n_eval=int(len(all_rows)),
                n_val=0, train_targets=np.concatenate(train_ts, axis=0), eval_rows=all_rows, eval_clip_ids=ids_all,
                folds=per_fold, n_folds=len(held))
    return {"outputs": np.concatenate(outs, axis=0), "targets": targets, "split_meta": meta,
            "floor_outputs": np.concatenate(floors_, axis=0), "eval_splits": held, "eval_rows": all_rows}


#: The probe's schedule: the core ``clf`` one with a smaller batch, a longer run and an lr grid. A fit has a few
#: hundred rows (about 350 to 500 training rows plus the selection rows); at the core batch of 256 an epoch is two
#: optimizer steps and the probe stays at the uniform-guess loss. The lr that trains the probe depends on the model's
#: features, so the trainer fits one arm per lr of the grid and keeps the arm with the lowest loss on the selection
#: rows (carved from the training rows; never an eval row). Weight decay, warmup and ``lr`` stay the core's. MAEB
#: prescribes no schedule for a trained probe (its readout is a logistic regression): this is the folder's choice
#: (docs/contributing-a-benchmark.md "The benchmark defines the benchmark", rule 3).
TRAIN: dict[str, Any] = {**_clf.SCORER.train, "batch_size": 32, "max_epochs": 100, "patience": 10,
                         "lr_grid": (3e-5, 1e-4, 3e-4)}

#: The core ``clf`` scorer under this folder's name, with the per-language driver, its conformance population and
#: this folder's schedule.
SCORER: Scorer = dataclasses.replace(
    _clf.SCORER, name="minds14_intent", version=1, module=__name__, family="clf", score=run_minds14,
    conformance_population=_population, train=TRAIN,
)
