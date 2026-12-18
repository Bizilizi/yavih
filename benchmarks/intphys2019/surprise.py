"""``intphys2019``: the folder's own training-free violation-of-expectation scorer and its metrics.

Every manifest row is one movie of a quadruplet (two possible, two impossible movies of one scene, ``block`` O1, O2 or
O3). The bridge returns per movie ``surprise``, ``float [C, W]``: the model's own prediction error (its surprise) for
each of its ``C`` context settings (V-JEPA: the 2, 4, 6, 8 and 10 context frames of a 16-frame window) and each of
``W`` sliding windows in time order. Nothing is trained. Per movie and context row the scorer keeps the mean and the
maximum over the windows, adds V-JEPA's "Filtered" row (the per-window minimum over the contexts, then mean and
maximum), and scores:

- the V-JEPA pair metrics (``vjepa_metrics.py``): within each matched pair of a quadruplet (frozen in the manifest's
  ``pair`` column), is the possible movie less surprising than the impossible one (strict ``<``)? Per block and row,
  "Relative Accuracy (avg)" / "(max)" and "AUROC (avg)" / "(max)"; per block the best row (each context and
  "Filtered"), then the mean over the three blocks: ``rel_acc`` (headline), ``rel_acc_max``, ``auroc``,
  ``auroc_max``, and ``rel_acc_o1`` .. ``rel_acc_o3``. ``rel_acc_filtered`` is the "Filtered" row alone (no choice
  among the rows). Every per-row value is in the run's ``probe_fit.json`` (``per_row``), next to ``result.json``.
- the official error rates (``intphys_score.py``): per block over its complete quadruplets, with the plausibility
  ``P = -(mean over the windows of the "Filtered" surprise)``: ``lr_o1`` .. ``lr_o3`` (L_R) and ``la_o1`` ..
  ``la_o3`` (L_A, ``1 - AUC``), and their means over the blocks ``lr_mean`` / ``la_mean`` (yavih's aggregates).
  The copied L_R counts a quadruplet whose summed plausibilities tie as correct (``if pos < imp``), the opposite of
  the pair rule: ``tie_rate`` discloses the tied pairs, ``lr_tie_rate`` the tied quadruplets.

Output rows of the scorer (``eval_outputs``): ``float64 [n, 2 (C + 1)]`` per movie, the window means of the ``C``
context rows and of "Filtered", then the window maxima in the same order. A movie whose surprise is not finite is
invalid; its pair and quadruplet leave every metric (``invalid_rate``).
Module scope: stdlib, numpy, yavih core.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from yavih.metrics.intervals import EmptyGroup
from yavih.metrics.registry import MetricSpec
from yavih.readouts.base import ProbeRefused, evaluate_metrics
from yavih.readouts.registry import Scorer

__all__ = ["VERSION", "KEY", "BLOCKS", "window_stats", "pairs", "quadruplets", "block_rows", "run", "make_scorer", "make_metrics",
           "metric_names"]

#: The scorer version (enters ``protocol_hash``); a change of the reduction, the pairing or the aggregation bumps it.
VERSION: int = 1
KEY: str = "surprise"
BLOCKS: tuple[str, ...] = ("O1", "O2", "O3")
PROTOCOL_KEYS: frozenset[str] = frozenset()
META_KEYS: tuple[str, ...] = ("block", "quadruplet", "movie", "possible", "pair")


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


vjepa = _sibling("vjepa_metrics.py")
official = _sibling("intphys_score.py")


# ----------------------------------------------------------------------------- per-movie reduction


def _surprise(x: Any) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[None]
    if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError(f"surprise must be [C, W] with C, W >= 1, got {a.shape}")
    return a


def window_stats(surprise: Any) -> np.ndarray:
    """``float64 [2 (C + 1)]`` of one movie: the window means of its ``C`` context rows and of the "Filtered" row,
    then the window maxima in the same order (``NaN`` everywhere when a value is not finite)."""
    s = _surprise(surprise)
    if not np.isfinite(s).all():
        return np.full(2 * (s.shape[0] + 1), np.nan)
    rows = np.concatenate([s, vjepa.filtered(s)[None]], axis=0)
    return np.concatenate([rows.mean(axis=1), rows.max(axis=1)])


def _n_rows(outputs: np.ndarray) -> int:
    """``C + 1``: the context rows plus "Filtered"."""
    return int(outputs.shape[1] // 2)


# ----------------------------------------------------------------------------- the groups of the rows


def _arr(split_meta: Mapping[str, Any], key: str) -> np.ndarray:
    return np.asarray(split_meta[key], dtype=object)


def _valid(outputs: np.ndarray) -> np.ndarray:
    return np.isfinite(outputs).all(axis=1)


def pairs(outputs: Any, split_meta: Mapping[str, Any], block: str) -> tuple[np.ndarray, np.ndarray]:
    """``(i_possible, i_impossible)``: the row indices of the complete valid pairs of ``block``, in the order the pairs
    first appear. A pair is complete when both of its movies are present and valid."""
    o = np.asarray(outputs, np.float64)
    blk, pair, possible = _arr(split_meta, "block"), _arr(split_meta, "pair"), np.asarray(split_meta["possible"], dtype=np.int64)
    ok = _valid(o)
    real, fake = [], []
    for p in dict.fromkeys(pair[blk == block].tolist()):
        idx = np.flatnonzero((pair == p) & (blk == block))
        r, f = idx[possible[idx] == 1], idx[possible[idx] == 0]
        if len(r) == 1 and len(f) == 1 and ok[r[0]] and ok[f[0]]:
            real.append(int(r[0]))
            fake.append(int(f[0]))
    return np.asarray(real, dtype=np.int64), np.asarray(fake, dtype=np.int64)


def quadruplets(outputs: Any, split_meta: Mapping[str, Any], block: str) -> dict[str, dict[str, int]]:
    """``{quadruplet: {"1".."4": row}}`` of the complete valid quadruplets of ``block`` (all four movies present)."""
    o = np.asarray(outputs, np.float64)
    blk, quad, movie = _arr(split_meta, "block"), _arr(split_meta, "quadruplet"), np.asarray(split_meta["movie"], dtype=np.int64)
    ok = _valid(o)
    out: dict[str, dict[str, int]] = {}
    for q in dict.fromkeys(quad[blk == block].tolist()):
        idx = np.flatnonzero((quad == q) & (blk == block))
        m = {str(int(movie[i])): int(i) for i in idx if ok[i]}
        if sorted(m) == ["1", "2", "3", "4"]:
            out[str(q)] = m
    return out


def block_rows(outputs: Any, split_meta: Mapping[str, Any], block: str) -> list[dict[str, float]]:
    """``compute_metrics`` of every row of ``block`` (each context, then "Filtered"); ``EmptyGroup`` without a pair."""
    o = np.asarray(outputs, np.float64)
    real, fake = pairs(o, split_meta, block)
    if len(real) == 0:
        raise EmptyGroup(f"no complete pair of block {block}")
    k = _n_rows(o)
    return [vjepa.compute_metrics(o[real, r], o[fake, r], o[real, k + r], o[fake, k + r]) for r in range(k)]


def _best(outputs: Any, split_meta: Mapping[str, Any], block: str, key: str) -> float:
    return vjepa.best_row(block_rows(outputs, split_meta, block), key)


def _best_mean(outputs: Any, split_meta: Mapping[str, Any], key: str) -> float:
    return vjepa.block_mean([_best(outputs, split_meta, b, key) for b in BLOCKS])


def _filtered_mean(outputs: Any, split_meta: Mapping[str, Any]) -> float:
    return vjepa.block_mean([block_rows(outputs, split_meta, b)[-1]["Relative Accuracy (avg)"] for b in BLOCKS])


def _filtered_per_clip(outputs: Any, split_meta: Mapping[str, Any]) -> np.ndarray:
    """1 / 0 on the possible movie of every complete pair (its "Filtered" window mean below the impossible one's),
    ``NaN`` elsewhere: the pair decisions under ``rel_acc_filtered`` (equal to it when the blocks hold equal pairs)."""
    o = np.asarray(outputs, np.float64)
    out = np.full(len(o), np.nan)
    k = _n_rows(o)
    for b in BLOCKS:
        real, fake = pairs(o, split_meta, b)
        out[real] = (o[real, k - 1] < o[fake, k - 1]).astype(np.float64)
    return out


def _plausibility(outputs: np.ndarray, row: int) -> float:
    """The official plausibility of one movie: minus the window mean of its "Filtered" surprise."""
    return float(-outputs[row, _n_rows(outputs) - 1])


def _official(outputs: Any, split_meta: Mapping[str, Any], block: str, which: str) -> float:
    o = np.asarray(outputs, np.float64)
    quads = quadruplets(o, split_meta, block)
    if not quads:
        raise EmptyGroup(f"no complete quadruplet of block {block}")
    possible = np.asarray(split_meta["possible"], dtype=np.int64)
    submitted = {q: {m: _plausibility(o, i) for m, i in movies.items()} for q, movies in quads.items()}
    reference = {q: {m: int(possible[i]) for m, i in movies.items()} for q, movies in quads.items()}
    return official._score_relative(submitted, reference) if which == "lr" else official._score_absolute(submitted, reference)


def _official_mean(outputs: Any, split_meta: Mapping[str, Any], which: str) -> float:
    return float(np.mean([_official(outputs, split_meta, b, which) for b in BLOCKS]))


def _tie_rate(outputs: Any, split_meta: Mapping[str, Any]) -> float:
    o = np.asarray(outputs, np.float64)
    k = _n_rows(o)
    ties = n = 0
    for b in BLOCKS:
        real, fake = pairs(o, split_meta, b)
        ties += int((o[real, k - 1] == o[fake, k - 1]).sum())
        n += len(real)
    if n == 0:
        raise EmptyGroup("no complete pair")
    return ties / n


def _lr_tie_rate(outputs: Any, split_meta: Mapping[str, Any]) -> float:
    """The fraction of complete quadruplets whose summed plausibilities of the two possible and the two impossible
    movies are equal, summed as ``_score_relative`` sums them: L_R counts each of them as correct."""
    o = np.asarray(outputs, np.float64)
    possible = np.asarray(split_meta["possible"], dtype=np.int64)
    ties = n = 0
    for b in BLOCKS:
        for movies in quadruplets(o, split_meta, b).values():
            pos, imp = 0, 0
            for k in ("1", "2", "3", "4"):
                i = movies[k]
                if possible[i] == 1:
                    pos += _plausibility(o, i)
                else:
                    imp += _plausibility(o, i)
            ties += int(pos == imp)
            n += 1
    if n == 0:
        raise EmptyGroup("no complete quadruplet")
    return ties / n


def _invalid_rate(outputs: Any, split_meta: Mapping[str, Any]) -> float:
    o = np.asarray(outputs, np.float64)
    return float((~_valid(o)).mean()) if len(o) else float("nan")


# ----------------------------------------------------------------------------- the driver


def _row_meta(ctx: Any, split: str, rows: np.ndarray) -> dict[str, list[Any]]:
    from yavih.readouts.base import _manifest_index

    man = ctx.manifest(split)
    idx = _manifest_index(man, rows)
    out: dict[str, list[Any]] = {k: [] for k in META_KEYS}
    for i in idx:
        ex = man.extra[i]
        for k in META_KEYS:
            v = ex.get(k)
            out[k].append(int(v) if k in ("movie", "possible") else str(v or ""))
    return out


def _meta(rows: np.ndarray, ids: list[str], groups: Mapping[str, list[Any]], n_contexts: int, ctx: Any, seed: int) -> dict[str, Any]:
    return {"readout": ctx.spec.readout, "n_train": 0, "n_eval": int(len(rows)), "n_val": 0, "eval_rows": rows, "eval_clip_ids": ids,
            **{k: list(groups[k]) for k in META_KEYS}, "n_contexts": int(n_contexts), "chance": dict(ctx.chance),
            "bootstrap": dict(ctx.bootstrap or {}), "seed": seed}


def per_row_table(outputs: np.ndarray, split_meta: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """``{block: [{row, <compute_metrics keys>}, ...]}``: every context row and "Filtered" of every block that holds a
    complete pair (``per_row`` of the run's ``probe_fit.json``)."""
    out: dict[str, list[dict[str, Any]]] = {}
    k = _n_rows(outputs)
    for b in BLOCKS:
        try:
            rows = block_rows(outputs, split_meta, b)
        except EmptyGroup:
            continue
        out[b] = [{"row": ("filtered" if r == k - 1 else f"context_{r}"), **{m: rows[r][m] for m in vjepa.METRIC_KEYS}} for r in range(k)]
    return out


def run(ctx: Any) -> dict:
    """Score every present eval movie (the result does not depend on the seed); the ``result.json`` blocks."""
    if ctx.roles["folds"]:
        raise ProbeRefused("E_FOLDS", "the intphys2019 scorer scores one eval set; splits.folds is not supported")
    t0 = time.time()
    stats, all_rows, ids = [], [], []
    groups: dict[str, list[Any]] = {k: [] for k in META_KEYS}
    shape: tuple[int, int] | None = None
    for s in ctx.roles["eval"]:
        r = ctx.present_rows(s)
        if len(r) == 0:
            continue
        reader = ctx.reader(s)
        for v in reader.values(KEY, r, codecs=ctx.bench.codecs):
            try:
                a = _surprise(v)
            except ValueError as err:
                raise ProbeRefused("E_TARGETS", f"intphys2019: {err}") from err
            if shape is None:
                shape = a.shape
            elif a.shape != shape:
                raise ProbeRefused("E_TARGETS", f"intphys2019: every movie's surprise must have one shape [C, W]; got {shape} and {a.shape}")
            stats.append(window_stats(a))
        all_rows.append(r)
        ids.extend(ctx.clip_ids(s, r))
        for k, v in _row_meta(ctx, s, r).items():
            groups[k].extend(v)
    if not all_rows or shape is None:
        raise ProbeRefused("E_SPLIT_MISSING", f"no present eval rows in {ctx.roles['eval']}")
    rows = np.concatenate(all_rows)
    outputs = np.asarray(stats, dtype=np.float64).reshape(len(rows), -1)
    ctx.timing["score_s"] = ctx.timing.get("score_s", 0.0) + (time.time() - t0)
    targets = np.asarray(groups["possible"], dtype=np.int64)
    split_meta = _meta(rows, ids, groups, shape[0], ctx, ctx.seed)
    blocks = evaluate_metrics(ctx.metric_specs, outputs=outputs, targets=targets, protocol=ctx.protocol, split_meta=split_meta,
                              floor_outputs=None, ci=ctx.ci, scorer=ctx.scorer(ctx.roles["eval"], rows, targets))
    n_pairs = {b: int(len(pairs(outputs, split_meta, b)[0])) for b in BLOCKS}
    n_quads = {b: len(quadruplets(outputs, split_meta, b)) for b in BLOCKS}
    fit = {"surprise": "the bridge's [C, W] per movie: C context settings x W windows", "contexts": int(shape[0]), "windows": int(shape[1]),
           "reduction": "per row (each context, then Filtered = the per-window minimum over the contexts): mean and max over the windows",
           "decision": "possible < impossible, strict (a tie is wrong)", "plausibility": "-(window mean of the Filtered surprise), for L_R / L_A",
           "pairs": n_pairs, "quadruplets": n_quads, "invalid": int((~_valid(outputs)).sum()), "per_row": per_row_table(outputs, split_meta)}
    return {**blocks, "probe": {}, "fit": fit, "eval_outputs": outputs.astype(np.float32), "eval_rows": rows, "backend": "ram",
            "timing": {k: ctx.timing[k] for k in ("score_s",) if k in ctx.timing},
            "samples": ([{"role": "eval", "outputs": outputs, "targets": targets, "rows": rows, "clip_ids": ids}] if ctx.log_samples else None)}


def _validate_spec(readout_params: dict, requires: Any, protocol: dict) -> None:
    if readout_params:
        raise ValueError(f"intphys2019 takes no readout_params, got {sorted(readout_params)}")


def _population(ctx: Any, tag: str) -> dict[str, Any]:
    """The conformance population: every eval row of the real manifest with fabricated window statistics of five
    context rows (seeded uniform values; the impossible movies biased up by a per-block amount, every seventh pair
    tied on "Filtered", one movie invalid)."""
    from yavih.conformance import _values

    rows_all, ids, groups = [], [], {k: [] for k in META_KEYS}
    for s in ctx.roles["eval"]:
        r = np.arange(ctx.bench.n_rows(s), dtype=np.int64)
        rows_all.append(r)
        ids.extend(ctx.clip_ids(s, r))
        for k, v in _row_meta(ctx, s, r).items():
            groups[k].extend(v)
    rows = np.concatenate(rows_all)
    n, c = len(rows), 5
    u = _values(f"{tag}:intphys2019:surprise", (n, c, 6))
    bias = np.asarray([{"O1": 0.10, "O2": 0.05, "O3": 0.20}.get(b, 0.0) for b in groups["block"]])
    bias = bias * (1 - np.asarray(groups["possible"], dtype=np.float64))
    surprise = 0.5 + u + bias[:, None, None]
    outputs = np.stack([window_stats(x) for x in surprise])
    meta = _meta(rows, ids, groups, c, ctx, 0)
    pair = np.asarray(groups["pair"], dtype=object)
    for j, p in enumerate(dict.fromkeys(pair.tolist())):
        if j % 7 == 0:
            idx = np.flatnonzero(pair == p)
            outputs[idx[1:], :] = outputs[idx[0], :]  # a tie on every row: wrong by the strict rule
    outputs[n // 2] = np.nan  # one invalid movie: its pair and quadruplet leave every metric
    return {"outputs": outputs, "targets": np.asarray(groups["possible"], dtype=np.int64), "split_meta": meta, "floor_outputs": None,
            "eval_splits": list(ctx.roles["eval"]), "eval_rows": rows}


def make_scorer(name: str, *, module: str, version: int = VERSION) -> Scorer:
    """The folder's stateless surprise scorer, registered under the folder's ``name``."""
    return Scorer(
        name=name, version=version, module=module, kind="stateless", label_kinds=frozenset({"none"}), param_keys=frozenset(),
        protocol_keys=PROTOCOL_KEYS, requires_t_bins=False, requires_grid=False, dense=False, score=run, floor_outputs=None,
        needs_gpu=False, validate_spec=_validate_spec, output_keys=frozenset({KEY}), conformance_population=_population,
    )


# ----------------------------------------------------------------------------- metric specs


def metric_names() -> list[str]:
    """Every folder metric, in ``metrics.list`` order (``n_eval`` is the registry's)."""
    return (["rel_acc"] + [f"rel_acc_{b.lower()}" for b in BLOCKS] + ["rel_acc_filtered", "rel_acc_max", "auroc", "auroc_max"]
            + [f"lr_{b.lower()}" for b in BLOCKS] + [f"la_{b.lower()}" for b in BLOCKS] + ["lr_mean", "la_mean", "tie_rate", "lr_tie_rate", "invalid_rate"])


def make_metrics(name: str) -> dict[str, MetricSpec]:
    """The folder metrics (module docstring); fractions, chance 0.5 for every accuracy, AUROC and error rate."""
    ro = frozenset({name})
    out: dict[str, MetricSpec] = {}
    best = {"rel_acc": "Relative Accuracy (avg)", "rel_acc_max": "Relative Accuracy (max)", "auroc": "AUROC (avg)", "auroc_max": "AUROC (max)"}
    for metric, key in best.items():
        out[metric] = MetricSpec(metric, lambda o, t, p, m, key=key: _best_mean(o, m, key), ro,
                                 description=f"V-JEPA's {key!r}: per block the best of its rows (each context setting and Filtered), mean over O1-O3")
    for b in BLOCKS:
        out[f"rel_acc_{b.lower()}"] = MetricSpec(f"rel_acc_{b.lower()}", lambda o, t, p, m, b=b: _best(o, m, b, "Relative Accuracy (avg)"), ro,
                                                 description=f"V-JEPA's 'Relative Accuracy (avg)' of block {b}: the best of its rows")
    out["rel_acc_filtered"] = MetricSpec("rel_acc_filtered", lambda o, t, p, m: _filtered_mean(o, m), ro,
                                         per_clip=lambda o, t, p, m: _filtered_per_clip(o, m), ci=frozenset({"binomial"}),
                                         description="V-JEPA's 'Relative Accuracy (avg)' of the Filtered row alone (no choice among rows), mean over O1-O3")
    for which, label in (("lr", "relative error rate L_R"), ("la", "absolute error rate L_A = 1 - AUC")):
        for b in BLOCKS:
            out[f"{which}_{b.lower()}"] = MetricSpec(f"{which}_{b.lower()}", lambda o, t, p, m, b=b, which=which: _official(o, m, b, which), ro,
                                                     higher_is_better=False,
                                                     description=f"the official {label} of block {b} (starting kit score.py), P = -mean Filtered surprise")
        out[f"{which}_mean"] = MetricSpec(f"{which}_mean", lambda o, t, p, m, which=which: _official_mean(o, m, which), ro, higher_is_better=False,
                                          description=f"the mean over O1-O3 of the official {label} (yavih's aggregate)")
    out["tie_rate"] = MetricSpec("tie_rate", lambda o, t, p, m: _tie_rate(o, m), ro, kind="disclosure", higher_is_better=None,
                                 description="the fraction of complete pairs whose Filtered window means are equal (scored wrong)")
    out["lr_tie_rate"] = MetricSpec("lr_tie_rate", lambda o, t, p, m: _lr_tie_rate(o, m), ro, kind="disclosure", higher_is_better=None,
                                    description="the fraction of complete quadruplets whose summed plausibilities tie (L_R counts them correct)")
    out["invalid_rate"] = MetricSpec("invalid_rate", lambda o, t, p, m: _invalid_rate(o, m), ro, kind="disclosure", higher_is_better=None,
                                     description="the fraction of scored movies whose surprise is not finite")
    return out
