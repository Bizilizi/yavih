"""``dcase2016_sed``: sound event detection on the 72 DCASE 2016 task 2 office mixtures, HEAR 2021's protocol.

The protocol is HEAR 2021's ``dcase2016_task2`` task (Turian et al., PMLR 176, 2022), every part copied from HEAR's
code and credited in the file that holds it:

* **Split and labels** (``hear_split.py``, from hear-preprocess @ ``610d864``): the 72 mixtures re-partitioned by file
  into 44 ``train``, 14 ``valid``, 14 ``test``; the events of each file in milliseconds; 11 classes.
* **Scorer** (``hear_score.py`` and ``sed_eval_metrics.py``, from hear-eval-kit @ ``8559649`` and sed_eval @
  ``0cb1b6d``): ``event_onset_200ms_fms``, sed_eval's event-based F-measure on onsets only within 200 ms (micro over
  every event of the test files), with its precision and recall, and ``segment_1s_er``, the segment-based error rate
  on a 1 s grid.
* **Readout** (``hear_predictions.py``, from hear-eval-kit @ ``8559649``, and :func:`fit_grid_point` below): HEAR's
  frame-wise MLP over the frozen per-timestamp embeddings, trained with BCE on each frame's multi-hot label, 8 grid
  points of its hyper-parameter grid (hidden layers, initialisation, learning rate), validation every 10 epochs on
  the ``valid`` files with the event score of the better of two event postprocessings (250 ms median filter, events
  of at least 125 or 250 ms), early stopping after 20 validations without a strict gain, the best checkpoint of the
  best grid point scored on ``test`` with the postprocessing chosen at its epoch.

What yavih adds (the bridge, not the protocol, chooses the features): each audio token is one HEAR frame, its time
``t · duration_s`` of its stream in milliseconds (rounded to 0.01 ms: ``pos`` is float32), tokens sharing a time
averaged into one frame (a HEAR model returns one embedding per timestamp; HEAR asks for a hop of at most 50 ms).

Raw outputs ``float32 [n, F, 1 + C]``: per eval clip, ``F`` frames (padded with ``NaN`` timestamps), column 0 the
frame time in ms, columns 1..C the sigmoid probabilities in ``LABELS`` order. Targets ``float64 [n, E, 3]``: the
reference events ``(start_ms, end_ms, class index)``, padded with ``NaN`` rows. The event postprocessing the
selection chose travels in ``split_meta["postprocessing"]``.

Module scope: stdlib, numpy, yavih core; torch is imported in the head, the loss and the driver.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import re
import sys
import time
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["LABELS", "C", "CLIP_SECONDS", "HEAD_FAMILY", "LOSS", "FIT_SPLIT", "SELECTION_SPLIT", "TRAIN", "parse_events",
           "frames_of", "decode", "score_events", "floor_outputs", "make_scorer", "make_metrics"]

#: HEAR's labelvocabulary.csv (sorted labels; classes.csv holds the same list)
LABELS = ("clearthroat", "cough", "doorslam", "drawer", "keyboard", "keys", "knock", "laughter", "pageturn", "phone", "speech")
C = len(LABELS)
CLIP_SECONDS = 120.0  # hear-preprocess sample_duration
HEAD_FAMILY = "dcase2016_sed_hear_mlp_v1"
LOSS = "dcase2016_sed_frame_bce"
FIT_SPLIT = "train"
SELECTION_SPLIT = "valid"
#: PARAM_GRID's fixed values (batch 1024, 500 epochs, patience 20) and learning rates; ``lr`` is used only by
#: ``--readout-fast`` (``lr_grid`` empty: one grid point at that rate); Adam without weight decay, no schedule.
TRAIN: dict[str, Any] = dict(lr=1e-3, lr_grid=(3.2e-3, 1e-3, 3.2e-4, 1e-4), weight_decay=0.0, max_epochs=500, batch_size=1024, patience=20,
                             warmup_fraction=0.0)
SCORE_NAMES = ("event_onset_200ms_fms", "segment_1s_er")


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


def _hp():
    return _sibling("hear_predictions.py")


def recipe() -> dict[str, Any]:
    """What HEAR fixes beyond :data:`TRAIN` (hashed through the head descriptor)."""
    hp = _hp()
    fixed = {k: v[0] for k, v in hp.PARAM_GRID.items() if len(v) == 1 and k not in ("max_epochs", "batch_size", "patience", "check_val_every_n_epoch")}
    return {"fixed": fixed, "grid": {"hidden_layers": list(hp.PARAM_GRID["hidden_layers"]), "initialization": list(hp.PARAM_GRID["initialization"])},
            "grid_points": hp.GRID_POINTS, "grid_seed": hp.GRID_SEED, "check_val_every_n_epoch": hp.TASK_SPECIFIC_PARAM_GRID[hp.TASK_NAME]["check_val_every_n_epoch"][0],
            "postprocessing": {k: list(v) for k, v in hp.EVENT_POSTPROCESSING_GRID.items()}, "threshold": hp.THRESHOLD,
            "train_order": "files Random(0)-shuffled, frames in time order, no reshuffle", "selection": "valid:event_onset_200ms_fms:>, NaN=0",
            "frames": "audio tokens by t*duration_s ms (0.01), mean per timestamp"}


# ----------------------------------------------------------------------------- labels


def parse_events(cell: Any) -> list[tuple[float, float, int]]:
    """An ``events`` cell (``onset:offset:label`` tokens in seconds, ``;``-joined) → ``[(start_ms, end_ms, class)]``
    in cell order, the times converted as ``hear_split.read_annotation`` does (exact decimal milliseconds); events
    are trimmed at 120 s as HEAR does (a no-op on this data)."""
    s = "" if cell is None else str(cell).strip()
    out = []
    for tok in (s.split(";") if s else []):
        parts = tok.split(":")
        if len(parts) != 3 or parts[2] not in LABELS:
            raise ValueError(f"event token {tok!r} is not onset:offset:<one of the {C} labels>")
        on, off = float(Decimal(parts[0]) * 1000), float(Decimal(parts[1]) * 1000)
        if not (0 <= on <= off):
            raise ValueError(f"event token {tok!r} has a negative time or ends before it starts")
        out.append((on, off, LABELS.index(parts[2])))
    lim = CLIP_SECONDS * 1000.0
    return [(on, min(off, lim), c) for on, off, c in out if on < lim]


def scene_of(clip_id: Any) -> str:
    """The scene of a mixture: its clip id without the ``_ebr_<e>`` part (the three event levels of one scene)."""
    return re.sub(r"_ebr_-?\d+", "", str(clip_id))


def _rows_index(manifest: Any, rows: np.ndarray) -> np.ndarray:
    from yavih.readouts.base import _manifest_index

    return _manifest_index(manifest, np.asarray(rows, dtype=np.int64))


def row_events(bench: Any, split: str, rows: np.ndarray) -> list[list[tuple[float, float, int]]]:
    """The reference events of within-split ``rows`` (the ``events`` cells)."""
    from yavih.readouts.base import ProbeRefused

    m = bench.manifest(split)
    out = []
    for i in _rows_index(m, rows):
        try:
            out.append(parse_events((m.extra[i] or {}).get("events")))
        except ValueError as e:
            raise ProbeRefused("E_LABELS", f"row {m.clip_id[i]}: {e}") from e
    return out


def pack_targets(events: Sequence[Sequence[tuple[float, float, int]]]) -> np.ndarray:
    """``float64 [n, E, 3]`` (start_ms, end_ms, class), ``NaN``-padded to the longest list (``E >= 1``)."""
    e = max([len(x) for x in events] + [1])
    out = np.full((len(events), e, 3), np.nan, dtype=np.float64)
    for i, ev in enumerate(events):
        if ev:
            out[i, :len(ev)] = np.asarray(ev, dtype=np.float64)
    return out


def unpack_targets(targets: Any) -> list[list[tuple[float, float, int]]]:
    t = np.asarray(targets, dtype=np.float64)
    if t.ndim != 3 or t.shape[2] != 3:
        raise ValueError(f"dcase2016_sed: targets must be [n, E, 3] events, got {t.shape}")
    return [[(float(a), float(b), int(c)) for a, b, c in row if np.isfinite(a)] for row in t]


def activity(events: Sequence[Sequence[tuple[float, float, int]]]) -> np.ndarray:
    """``float64 [n, C]``: per clip, the fraction of the 120 s during which each class is annotated active (the union
    of its events): the label-only train statistic of the floor."""
    out = np.zeros((len(events), C), dtype=np.float64)
    lim = CLIP_SECONDS * 1000.0
    for i, ev in enumerate(events):
        for c in range(C):
            iv = sorted(((a, b) for a, b, k in ev if k == c))
            total, cur_a, cur_b = 0.0, None, None
            for a, b in iv:
                if cur_b is None or a > cur_b:
                    if cur_b is not None:
                        total += cur_b - cur_a
                    cur_a, cur_b = a, b
                else:
                    cur_b = max(cur_b, b)
            if cur_b is not None:
                total += cur_b - cur_a
            out[i, c] = total / lim
    return out


# ----------------------------------------------------------------------------- frames from the bridge's tokens


def audio_tags(names: Sequence[str], kinds: Mapping[str, str]) -> np.ndarray:
    """``int64``: the indices of ``describe()["streams"]`` whose stream is audio."""
    return np.asarray([i for i, n in enumerate(names) if str(kinds.get(n, "")) == "audio"], dtype=np.int64)


def frames_of(x: np.ndarray, pos: np.ndarray, durations: np.ndarray, tags: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One clip's tokens ``x [N, D]`` with ``pos [N, 4]`` and per-stream ``durations [S]`` → ``(timestamps [F] ms,
    frames [F, D] float32)``: the audio tokens with a time, at ``round(t · duration_s · 1000, 2)`` ms, those sharing a
    timestamp averaged, in time order."""
    from yavih.readouts.coords import media_missing

    p = np.asarray(pos, dtype=np.float64)
    tag = p[:, 0]
    ok = np.isin(tag, tags.astype(np.float64)) & ~media_missing(p[:, 1]) & (p[:, 1] >= 0)
    if not ok.any():
        return np.zeros(0, dtype=np.float64), np.zeros((0, x.shape[-1]), dtype=np.float32)
    dur = np.asarray(durations, dtype=np.float64)[tag[ok].astype(np.int64)]
    ms = np.round(p[ok, 1] * dur * 1000.0, 2)
    good = np.isfinite(ms)
    ms, xs = ms[good], np.asarray(x, dtype=np.float32)[ok][good]
    ts, inv = np.unique(ms, return_inverse=True)
    out = np.zeros((len(ts), xs.shape[-1]), dtype=np.float64)
    np.add.at(out, inv, xs.astype(np.float64))
    out /= np.bincount(inv, minlength=len(ts))[:, None]
    return ts, out.astype(np.float32)


def clip_frames(ctx: Any, split: str, rows: np.ndarray, *, chunk: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    """``[(timestamps [F] ms, frames [F, D])]`` of the present ``rows`` of ``split``, read in chunks."""
    from yavih.readouts._fit import FeatureRows
    from yavih.readouts.base import ProbeRefused

    feats = FeatureRows([(ctx.reader(split), rows)])
    base = feats.pos_gather()
    if base is None:
        raise ProbeRefused("E_POS_MISSING", "dcase2016_sed needs pos.t (validate should have recorded eligible: false)")
    names = ctx.stream_names()
    tags = audio_tags(names, {s: st.kind for s, st in ctx.bench.spec.streams.items()})
    if not len(tags):
        raise ProbeRefused("E_STREAM", f"dcase2016_sed: describe()['streams'] = {names} holds no audio stream")
    dur = ctx.durations(split, rows)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(0, len(rows), chunk):
        ctx.check_interrupt()
        ids = np.arange(i, min(len(rows), i + chunk))
        x = feats[ids]
        p = np.broadcast_to(base, (len(ids), *np.asarray(base).shape)) if isinstance(base, np.ndarray) and base.ndim == 2 else np.asarray(base[ids])
        for j, k in enumerate(ids):
            ts, fr = frames_of(x[j], p[j], dur[k], tags)
            if len(ts) < 2:
                raise ProbeRefused("E_DURATIONS", f"row {int(rows[k])} of {split!r}: {len(ts)} timed audio frame(s); dcase2016_sed decodes events from "
                                                  "a sequence of frames in time (pos.t, media.duration_s)")
            out.append((ts, fr))
    return out


# ----------------------------------------------------------------------------- decoding and HEAR's scores


def per_file(outputs: Any) -> list[tuple[np.ndarray, np.ndarray]]:
    """Raw outputs ``[n, F, 1 + C]`` → per clip ``(timestamps [F'] ms, probabilities [F', C])`` without the padding."""
    o = np.asarray(outputs)
    if o.ndim != 3 or o.shape[2] != 1 + C:
        raise ValueError(f"dcase2016_sed: outputs must be [n, F, {1 + C}] (timestamp ms, {C} probabilities), got {o.shape}")
    out = []
    for row in o:
        keep = np.isfinite(row[:, 0])
        out.append((row[keep, 0].astype(np.float64), row[keep, 1:]))
    return out


def pack_outputs(parts: Sequence[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """``[(timestamps [F_i], probabilities [F_i, C])]`` → ``float32 [n, max F_i, 1 + C]`` (``NaN``-padded)."""
    f = max([len(t) for t, _ in parts] + [1])
    out = np.full((len(parts), f, 1 + C), np.nan, dtype=np.float32)
    for i, (t, pr) in enumerate(parts):
        out[i, :len(t), 0] = t
        out[i, :len(t), 1:] = pr
    return out


def _names(n: int) -> list[str]:
    return [f"clip{i:05d}" for i in range(n)]


def decode(outputs: Any, postprocessing: Sequence[Sequence[Any]] | None) -> dict[tuple, dict[str, list[dict]]]:
    """HEAR's ``get_events_for_all_files`` on raw outputs: ``{postprocessing: {file: [{"label", "start", "end"}]}}``,
    every postprocessing of the grid when ``postprocessing`` is ``None``."""
    hp = _hp()
    pp = tuple((str(k), v) for k, v in postprocessing) if postprocessing else None
    parts = per_file(outputs)
    return hp.get_events_for_all_files(dict(zip(_names(len(parts)), parts, strict=True)), dict(enumerate(LABELS)), hp.EVENT_POSTPROCESSING_GRID, pp)


def target_events(targets: Any) -> dict[str, list[dict]]:
    ev = unpack_targets(targets)
    return {name: [{"label": LABELS[c], "start": a, "end": b} for a, b, c in e] for name, e in zip(_names(len(ev)), ev, strict=True)}


def _score_fn(name: str) -> Any:
    hs = _sibling("hear_score.py")
    return hs.available_scores[name](label_to_idx={lab: i for i, lab in enumerate(LABELS)})


def score_events(predicted: Mapping[str, list[dict]], targets: Mapping[str, list[dict]]) -> dict[str, float]:
    """HEAR's two scores on decoded events: ``event_onset_200ms_fms`` / ``_precision`` / ``_recall`` and
    ``segment_1s_er`` (sed_eval's values; an undefined precision or F, no event predicted, stays ``NaN`` here)."""
    out: dict[str, float] = {}
    for (k, v) in _score_fn("event_onset_200ms_fms")(predicted, targets):
        out["event_onset_200ms_fms" if k == "f_measure" else f"event_onset_200ms_{k}"] = float(v)
    out["segment_1s_er"] = float(_score_fn("segment_1s_er")(predicted, targets)[0][1])
    return out


def nan0(v: float) -> float:
    """``task_predictions``: ``if np.isnan(primary_score): primary_score = 0.0``."""
    return 0.0 if v is None or not np.isfinite(v) else float(v)


def select_postprocessing(outputs: Any, targets: Mapping[str, list[dict]]) -> tuple[float, tuple]:
    """``EventPredictionModel._score_epoch_end`` on ``val``: the primary score of each postprocessing (``NaN`` → 0),
    ``sort(reverse=True)`` over ``(score, postprocessing)``; returns the best ``(score, postprocessing)``."""
    by_pp = decode(outputs, None)
    fn = _score_fn("event_onset_200ms_fms")
    scored = [(nan0(fn(ev, targets)[0][1]), pp) for pp, ev in by_pp.items()]
    scored.sort(reverse=True)
    return scored[0]


# ----------------------------------------------------------------------------- floor


def floor_outputs(train_targets: Any, n_eval: int, *, protocol: Mapping[str, Any] | None = None, label_kind: str | None = None,
                  num_classes: int | None = None) -> np.ndarray:
    """The label-only constant output ``[n_eval, 2, 1 + C]``: two frames, at 0 and 120 000 ms, both carrying each
    class's train activity (:func:`activity` averaged over the train clips). No class is active half of the time
    (the largest, over the train clips, is about 4 %), so at HEAR's 0.5 threshold it predicts no event: ``event_onset_200ms_fms`` 0 and
    ``segment_1s_er`` 1 (every reference segment deleted)."""
    t = np.asarray(train_targets, dtype=np.float64)
    if t.ndim != 2 or t.shape[1] != C or t.shape[0] == 0:
        raise ValueError(f"dcase2016_sed floor: train targets must be [n > 0, {C}] activity fractions, got {t.shape}")
    out = np.zeros((int(n_eval), 2, 1 + C), dtype=np.float32)
    out[:, 1, 0] = CLIP_SECONDS * 1000.0
    out[:, :, 1:] = t.mean(axis=0).astype(np.float32)
    return out


# ----------------------------------------------------------------------------- loss and head (torch inside)


def frame_bce(pred: Any, target: Any) -> Any:
    """Per-frame loss ``[B]``: ``BCEWithLogitsLoss`` on the logits, mean over the classes (the batch mean is
    HEAR's ``logit_loss``)."""
    from torch.nn import functional as F

    return F.binary_cross_entropy_with_logits(pred, target.to(pred.dtype), reduction="none").mean(dim=1)


def _build_head(cfg: Any, *, visual_tag: int | None = None, conditioning_tag: int | None = None):
    hp = _hp()
    conf = {**{k: v[0] for k, v in hp.PARAM_GRID.items()}, "hidden_layers": int(cfg.head.get("hidden_layers", 1)),
            "initialization": str(cfg.head.get("initialization", hp.PARAM_GRID["initialization"][0]))}
    return lambda dim: hp.build_predictor(int(dim), C, conf)


# ----------------------------------------------------------------------------- the training loop


def grid(cfg: Any) -> list[dict[str, Any]]:
    """The grid points trained: HEAR's 8 (``grid_confs``, with the config's learning rates, epochs, patience and batch
    size, which the pinned config holds at HEAR's values), or, when ``lr_grid`` is empty (``--readout-fast``), the
    first of them at ``cfg.lr``."""
    hp = _hp()
    base = {**hp.PARAM_GRID, "max_epochs": [int(cfg.max_epochs)], "patience": [int(cfg.patience)], "batch_size": [int(cfg.batch_size)]}
    if tuple(cfg.lr_grid):
        return hp.grid_confs(base={**base, "lr": [float(x) for x in cfg.lr_grid]})
    return [{**hp.grid_confs(base=base)[0], "lr": float(cfg.lr)}]


def _predict(model: Any, X: Any, device: str, batch: int = 4096) -> np.ndarray:
    import torch

    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            outs.append(model(X[i:i + batch].to(device)).float().cpu().numpy())
    return np.concatenate(outs, axis=0) if outs else np.zeros((0, C), dtype=np.float32)


def _split_back(pred: np.ndarray, sizes: Sequence[int], stamps: Sequence[np.ndarray]) -> np.ndarray:
    parts, at = [], 0
    for n, ts in zip(sizes, stamps, strict=True):
        parts.append((ts, pred[at:at + n]))
        at += n
    return pack_outputs(parts)


def fit_grid_point(ctx: Any, conf: Mapping[str, Any], Xtr: Any, ytr: Any, Xva: Any, va_sizes: Sequence[int], va_stamps: Sequence[np.ndarray],
                   va_targets: Mapping[str, list[dict]], *, state: dict | None, save: Any) -> dict:
    """One ``task_predictions_train`` without Lightning: ``FullyConnectedPrediction``, Adam at ``conf["lr"]``, the
    train frames in HEAR's fixed order in batches of ``batch_size`` (the last one short), every epoch; after every
    ``check_val_every_n_epoch``-th epoch the valid frames are predicted, decoded under each postprocessing and scored
    (:func:`select_postprocessing`); the checkpoint (``ModelCheckpoint``, mode max) and the patience counter
    (``EarlyStopping``, ``min_delta`` 0, counted in validations) both need a strict gain; stop after ``patience``
    validations without one or at ``max_epochs``. ``state`` resumes a snapshot ``save`` wrote at a validation."""
    import torch

    from yavih.probes.ckpt import rng_state, set_rng_state

    device = ctx.device
    every = int(conf["check_val_every_n_epoch"])
    model = _hp().build_predictor(int(Xtr.shape[1]), C, conf).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(conf["lr"]))
    st: dict[str, Any] = {"epoch": 0, "best": -math.inf, "best_epoch": 0, "best_state": None, "best_pp": None, "wait": 0, "history": [],
                          "stop": "max_epochs", "s_total": 0.0}
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        set_rng_state(state["rng"])
        st = dict(state["st"])
    n, bs = int(len(Xtr)), int(conf["batch_size"])
    while st["epoch"] < int(conf["max_epochs"]) and st["stop"] == "max_epochs":
        t0 = time.monotonic()
        model.train()
        loss_sum = 0.0
        for i in range(0, n, bs):
            ctx.check_interrupt()
            x, y = Xtr[i:i + bs], ytr[i:i + bs]
            optimizer.zero_grad()
            loss = model.logit_loss(model.forward_logit(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * int(len(x))
        st["epoch"] += 1
        st["s_total"] += time.monotonic() - t0
        if st["epoch"] % every:
            continue
        out = _split_back(_predict(model, Xva, device), va_sizes, va_stamps)
        score, pp = select_postprocessing(out, va_targets)
        st["history"].append({"epoch": st["epoch"], "train_loss": loss_sum / max(1, n), "val_event_onset_200ms_fms": score,
                              "postprocessing": [list(kv) for kv in pp]})
        if score > st["best"]:
            st["best"], st["best_epoch"], st["best_pp"], st["wait"] = score, st["epoch"], pp, 0
            st["best_state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            st["wait"] += 1
            if st["wait"] >= int(conf["patience"]):
                st["stop"] = "early_stopping"
        save({"model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, "optimizer": optimizer.state_dict(),
              "rng": rng_state(), "st": {**st, "history": list(st["history"])}})
    if st["best_state"] is None:
        raise ValueError(f"dcase2016_sed: max_epochs {conf['max_epochs']} < check_val_every_n_epoch {every}: no validation, no checkpoint "
                         "(HEAR raises 'No score None for this model')")
    model.load_state_dict(st["best_state"])
    model.eval()
    return {"model": model, "st": st}


def _present(ctx: Any, split: str) -> np.ndarray:
    try:
        return ctx.present_rows(split)
    except Exception:  # noqa: BLE001 - a split without features
        return np.zeros(0, dtype=np.int64)


def _stack(parts: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, list[int], list[np.ndarray]]:
    return (np.concatenate([f for _, f in parts], axis=0), [len(t) for t, _ in parts], [t for t, _ in parts])


def fit_hear(ctx: Any, tr: list[tuple[str, np.ndarray, np.ndarray, list]], va: list[tuple[np.ndarray, np.ndarray]], va_events: list) -> tuple[Any, dict]:
    """``task_predictions``: every grid point of :func:`grid` trained in turn (seeded ``seed · 100 + i`` under the
    core's precision scope), the best validation score kept (``sort_grid_points``: the first of the best). ``tr``
    holds ``(clip_id, timestamps, frames, events)`` per train clip; the frames are stacked in HEAR's file order
    (``hear_predictions.train_file_order``). Interruptible: a snapshot is taken at every validation and written on the
    core's checkpoint cadence and on interrupt."""
    import torch

    from yavih.hashing import probe_hash
    from yavih.probes.ckpt import load_ckpt, save_ckpt
    from yavih.probes.trainer import ckpt_every_s, precision_scope
    from yavih.readouts._fit import ckpt_path_for
    from yavih.readouts.base import ProbeInterrupted

    hp = _hp()
    cfg, device, seed = ctx.cfg, ctx.device, int(ctx.seed)
    by_name = {f"{cid}.wav": (ts, fr, ev) for cid, ts, fr, ev in tr}
    order = hp.train_file_order(list(by_name))
    Xtr = np.concatenate([by_name[f][1] for f in order], axis=0)
    ytr = np.concatenate([hp.get_labels_for_timestamps(by_name[f][2], by_name[f][0], C) for f in order], axis=0)
    Xva, va_sizes, va_stamps = _stack(va)
    va_targets = target_events(pack_targets(va_events))
    confs = grid(cfg)
    ckpt = ckpt_path_for(ctx, "hear")
    hashes = {"fit": "hear", "probe_hash": probe_hash(cfg), "seed": seed, "features_fingerprint": ctx.features_fingerprint, "n_train": int(len(Xtr)),
              "n_val": int(len(Xva))}
    rng_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    every_s = ckpt_every_s()
    prog: dict[str, Any] = {"gi": 0, "done": [], "champion": None, "cur": None}
    resumed = load_ckpt(str(ckpt), hashes=hashes)
    if resumed is not None:
        prog = dict(resumed)
    pending: dict[str, Any] = {"written": time.monotonic()}

    def write(force: bool = False) -> None:
        if force or every_s <= 0 or time.monotonic() - pending["written"] >= every_s:
            save_ckpt(str(ckpt), prog, hashes=hashes)
            pending["written"] = time.monotonic()

    with torch.random.fork_rng(devices=rng_devices), precision_scope():
        Xt, yt, Xv = torch.from_numpy(Xtr).to(device), torch.from_numpy(ytr).to(device), torch.from_numpy(Xva).to(device)
        try:
            while prog["gi"] < len(confs):
                gi = int(prog["gi"])
                conf = confs[gi]
                if prog["cur"] is None:
                    torch.manual_seed(seed * 100 + gi)

                def save(snap: dict) -> None:
                    prog["cur"] = snap
                    write()

                res = fit_grid_point(ctx, conf, Xt, yt, Xv, va_sizes, va_stamps, va_targets, state=prog["cur"], save=save)
                st = res["st"]
                rec = {"grid_point": gi, "conf": {k: conf[k] for k in ("hidden_layers", "initialization", "lr")}, "validation_score": float(st["best"]),
                       "epoch": int(st["best_epoch"]), "epochs_run": int(st["epoch"]), "stop": st["stop"],
                       "postprocessing": [list(kv) for kv in st["best_pp"]], "history": st["history"], "s_per_epoch": st["s_total"] / max(1, st["epoch"])}
                prog["done"].append(rec)
                if prog["champion"] is None or rec["validation_score"] > prog["champion"]["validation_score"]:
                    prog["champion"] = {**{k: rec[k] for k in ("grid_point", "validation_score", "epoch", "postprocessing")}, "state": st["best_state"]}
                prog["gi"], prog["cur"] = gi + 1, None
                write()
        except ProbeInterrupted:
            write(force=True)
            raise
        champ = prog["champion"]
        conf = confs[int(champ["grid_point"])]
        model = hp.build_predictor(int(Xtr.shape[1]), C, conf).to(device)
        model.load_state_dict(champ["state"])
        model.eval()
    ckpt.unlink(missing_ok=True)
    done = prog["done"]
    rec = {"selected_lr": float(conf["lr"]), "selected": {k: conf[k] for k in ("hidden_layers", "initialization", "lr")},
           "grid_point": int(champ["grid_point"]), "best_epoch": int(champ["epoch"]), "epochs_run": int(sum(d["epochs_run"] for d in done)),
           "postprocessing": champ["postprocessing"], "best_val_event_onset_200ms_fms": float(champ["validation_score"]), "best_val": None,
           "n_train": int(len(Xtr)), "n_val": int(len(Xva)), "n_train_clips": len(tr), "n_val_clips": len(va), "stop": done[int(champ["grid_point"])]["stop"],
           "s_per_epoch": float(np.mean([d["s_per_epoch"] for d in done])), "arms": done, "history": done[int(champ["grid_point"])]["history"],
           "selection": f"{SELECTION_SPLIT}: event_onset_200ms_fms"}
    return model, rec


def run(ctx: Any) -> dict:
    """The scorer's driver: frames from the bridge's audio tokens, HEAR's grid fitted on ``train`` and selected on
    ``valid``, the eval role (``test``) predicted and scored."""
    import torch

    from yavih.readouts.base import ProbeRefused, evaluate_metrics, lazy_module

    _fit = lazy_module("yavih.readouts._fit")
    _fit.prepare(ctx)
    if FIT_SPLIT not in ctx.roles["train"] or SELECTION_SPLIT not in ctx.roles["train"]:
        raise ProbeRefused("E_SPLIT_MISSING", f"dcase2016_sed trains on split {FIT_SPLIT!r} and selects on {SELECTION_SPLIT!r}: both must be train-role splits")
    t0 = time.time()
    r_tr, r_va = _present(ctx, FIT_SPLIT), _present(ctx, SELECTION_SPLIT)
    if len(r_tr) == 0 or len(r_va) == 0:
        raise ProbeRefused("E_SPLIT_MISSING", f"dcase2016_sed needs present rows of {FIT_SPLIT!r} and {SELECTION_SPLIT!r}")
    ev_tr = row_events(ctx.bench, FIT_SPLIT, r_tr)
    fr_tr = clip_frames(ctx, FIT_SPLIT, r_tr)
    tr = [(cid, ts, fr, ev) for cid, (ts, fr), ev in zip(ctx.clip_ids(FIT_SPLIT, r_tr), fr_tr, ev_tr, strict=True)]
    va, ev_va = clip_frames(ctx, SELECTION_SPLIT, r_va), row_events(ctx.bench, SELECTION_SPLIT, r_va)
    ev_splits = list(ctx.roles["eval"])
    ev_rows = [(s, _present(ctx, s)) for s in ev_splits]
    if not sum(len(r) for _, r in ev_rows):
        raise ProbeRefused("E_SPLIT_MISSING", "dcase2016_sed needs present eval rows")
    te = [p for s, r in ev_rows for p in clip_frames(ctx, s, r)]
    targets = pack_targets([e for s, r in ev_rows for e in row_events(ctx.bench, s, r)])
    rows_ev = np.concatenate([r for _, r in ev_rows])
    ids_ev = [c for s, r in ev_rows for c in ctx.clip_ids(s, r)]
    seen = {scene_of(c) for c in ctx.clip_ids(FIT_SPLIT, r_tr)}
    ctx.timing["materialize_s"] = ctx.timing.get("materialize_s", 0.0) + (time.time() - t0)

    t1 = time.time()
    model, rec = fit_hear(ctx, tr, va, ev_va)
    ctx.timing["fit_s"] = ctx.timing.get("fit_s", 0.0) + (time.time() - t1)
    t2 = time.time()
    Xte, te_sizes, te_stamps = _stack(te)
    outputs = _split_back(_predict(model, torch.from_numpy(Xte), ctx.device), te_sizes, te_stamps)
    train_targets = activity(ev_tr)
    floor_out = floor_outputs(train_targets, len(outputs))
    split_meta = {"readout": ctx.readout, "label_kind": ctx.label_kind, "num_classes": C, "n_train": len(tr), "n_eval": int(len(outputs)), "n_val": len(va),
                  "train_targets": train_targets, "eval_rows": rows_ev, "eval_clip_ids": ids_ev, "chance": dict(ctx.chance),
                  "bootstrap": dict(ctx.bootstrap or {}), "seed": ctx.seed, "postprocessing": rec["postprocessing"],
                  "unseen_scene": [scene_of(c) not in seen for c in ids_ev]}
    blocks = evaluate_metrics(ctx.metric_specs, outputs=outputs, targets=targets, protocol=ctx.protocol, split_meta=split_meta,
                              floor_outputs=floor_out, ci=ctx.ci, scorer=ctx.scorer(ev_splits, rows_ev, targets))
    ctx.timing["score_s"] = ctx.timing.get("score_s", 0.0) + (time.time() - t2)
    return {**blocks, "probe": rec, "fit": {**rec, "device": ctx.device}, "eval_outputs": outputs, "eval_rows": rows_ev, "extra_arrays": {},
            "backend": None, "timing": {k: ctx.timing[k] for k in ("materialize_s", "fit_s", "score_s") if k in ctx.timing} | {"s_per_epoch": rec["s_per_epoch"]},
            "samples": ([{"role": "eval", "outputs": outputs, "targets": targets, "rows": rows_ev, "clip_ids": ids_ev,
                          "postprocessing": rec["postprocessing"]}] if ctx.log_samples else None)}


def sample_lines(part: Mapping[str, Any], *, seed: int, protocol: Mapping[str, Any]) -> list[dict]:
    """Samples-file lines: ``prediction`` the decoded events ``[label, start_s, end_s]`` (as scored), ``target`` the
    reference events."""
    outs, tg = part["outputs"], part["targets"]
    pp = part.get("postprocessing") or DEFAULT_POSTPROCESSING
    pred = decode(outs, pp)
    pred = next(iter(pred.values()))
    ref = target_events(tg)
    lines = []
    for name, row, cid in zip(_names(len(ref)), np.asarray(part["rows"]), part["clip_ids"], strict=True):
        lines.append({"clip_id": str(cid), "row": int(row), "seed": int(seed), "role": str(part.get("role", "eval")),
                      "prediction": [[e["label"], round(e["start"] / 1000, 3), round(e["end"] / 1000, 3)] for e in pred[name]],
                      "target": [[e["label"], round(e["start"] / 1000, 3), round(e["end"] / 1000, 3)] for e in ref[name]]})
    return lines


# ----------------------------------------------------------------------------- conformance population

#: Rows drawn per role for the conformance fixture (the eval role holds 14).
POPULATION: dict[str, int] = {"train": 64, "eval": 64}
#: the fixture's frame hop (HEAR's largest allowed timestamp hop) and postprocessing (the grid's first)
FIXTURE_HOP_MS = 50.0
DEFAULT_POSTPROCESSING = [["median_filter_ms", 250], ["min_duration", 125]]


def conformance_population(ctx: Any, tag: str) -> dict[str, Any]:
    """The fixture population: the activity of drawn ``train`` rows (the floor), the events of drawn eval rows, and
    raw outputs on a 50 ms frame grid over 120 s whose probabilities are uniform in ``[0, 1)`` from the stable
    stream, smoothed by a 9-frame moving average (so that events of several frames occur)."""
    from yavih.conformance import select_rows, stream

    bench = ctx.bench

    def draw(role: str, splits: Sequence[str]) -> list[tuple[str, np.ndarray]]:
        return [(s, select_rows(bench.manifest_hash, s, bench.n_rows(s), POPULATION[role], salt=role)) for s in splits]

    tr = draw("train", [FIT_SPLIT] if FIT_SPLIT in ctx.roles["train"] else list(ctx.roles["train"]))
    ev = draw("eval", list(ctx.roles["eval"]))
    ytr = activity([e for s, r in tr for e in row_events(bench, s, r)])
    targets = pack_targets([e for s, r in ev for e in row_events(bench, s, r)])
    rows = np.concatenate([r for _, r in ev])
    n = len(rows)
    f = int(round(CLIP_SECONDS * 1000.0 / FIXTURE_HOP_MS))
    u = stream(f"{tag}:outputs", n * f * C).reshape(n, f, C)
    k = 9
    pad = np.pad(u, ((0, 0), (k // 2, k // 2), (0, 0)), mode="edge")
    smooth = np.stack([pad[:, i:i + f] for i in range(k)], axis=0).mean(axis=0)
    outputs = np.zeros((n, f, 1 + C), dtype=np.float32)
    outputs[:, :, 0] = np.arange(f, dtype=np.float64) * FIXTURE_HOP_MS
    outputs[:, :, 1:] = np.clip((smooth - 0.5) * 3 + 0.5, 0.0, 1.0)
    ids_ev = [bench.manifest(s).clip_id[i] for s, r in ev for i in _rows_index(bench.manifest(s), r)]
    seen = {scene_of(bench.manifest(s).clip_id[i]) for s, r in tr for i in _rows_index(bench.manifest(s), r)}
    meta = {"readout": ctx.readout, "label_kind": ctx.label_kind, "num_classes": C, "n_train": int(len(ytr)), "n_eval": int(n), "n_val": 0,
            "train_targets": ytr, "eval_rows": rows, "eval_clip_ids": ids_ev,
            "chance": dict(ctx.chance), "bootstrap": dict(ctx.bootstrap or {}), "seed": 0, "postprocessing": DEFAULT_POSTPROCESSING,
            "unseen_scene": [scene_of(c) not in seen for c in ids_ev]}
    return {"outputs": outputs, "targets": targets, "split_meta": meta, "floor_outputs": floor_outputs(ytr, n), "eval_splits": list(ctx.roles["eval"]),
            "eval_rows": rows}


# ----------------------------------------------------------------------------- the descriptor and the metrics


def _head(*, num_classes: int | None, T: int | None = None, grid: Any = None, target_size: int | None = None) -> dict:  # noqa: N803
    return {"family": HEAD_FAMILY, "upstream": "hear-eval-kit@8559649:heareval/predictions/task_predictions.py:FullyConnectedPrediction",
            "input": "one frame per audio timestamp (tokens at a timestamp averaged)", "out": int(num_classes) if num_classes is not None else None,
            "recipe": recipe()}


def _geometry(cfg: Any) -> dict:
    out = cfg.head.get("out")
    return {"num_classes": int(out) if isinstance(out, int) else None}


#: the protocol keys the scorer reads (``clip_seconds``, a core key, is checked too): HEAR's fixed values
PROTOCOL = {"num_segments": 120, "segment_seconds": 1.0, "onset_collar_s": 0.2}


def _validate_spec(params: dict, requires: Any, protocol: Any) -> None:
    proto = dict(protocol or {})
    for k, v in {**PROTOCOL, "clip_seconds": CLIP_SECONDS}.items():
        if k in proto and proto.get(k) != v or k not in proto and k != "clip_seconds":
            raise ValueError(f"protocol.{k}: HEAR's dcase2016_task2 fixes it to {v!r}, got {proto.get(k)!r}")
    if "t" not in tuple(requires.pos or ()):
        raise ValueError(".requires.pos: dcase2016_sed places frames in time and needs [t]")


def make_scorer(name: str, *, module: str, version: int = 1) -> Any:
    """The folder's scorer: kind ``probe``, its own head (HEAR's MLP), loss (:func:`frame_bce`), driver (:func:`run`,
    HEAR's training loop and grid), floor, conformance population and samples lines."""
    from yavih.readouts.registry import Scorer

    return Scorer(
        name=name, version=int(version), module=module, kind="probe", label_kinds=frozenset({"multi"}),
        protocol_keys=frozenset(PROTOCOL), param_keys=frozenset(), requires_t_bins=True, requires_grid=False,
        validate_spec=_validate_spec, dense=True, train=TRAIN, head=_head, loss=lambda label_kind: LOSS, geometry=_geometry,
        head_families=frozenset({HEAD_FAMILY}), losses=frozenset({LOSS}), build_head=_build_head, loss_fn=lambda _name: frame_bce,
        floor_outputs=floor_outputs, score=run, conformance_population=conformance_population, sample_lines=sample_lines,
    )


def _evaluated(outputs: Any, targets: Any, split_meta: Mapping[str, Any]) -> dict[str, Any]:
    """Decode with ``split_meta["postprocessing"]`` and score once per ``(outputs, targets)`` pair (cached in
    ``split_meta``): the scores and sed_eval's per-file counts of both evaluations."""
    cache = split_meta.get("_sed_cache") if isinstance(split_meta, dict) else None
    if cache is None and isinstance(split_meta, dict):
        cache = split_meta["_sed_cache"] = {}
    key = (id(outputs), id(targets))
    if cache is not None and key in cache and cache[key][0] is outputs and cache[key][1] is targets:
        return cache[key][2]
    pp = split_meta.get("postprocessing") or DEFAULT_POSTPROCESSING
    pred = next(iter(decode(outputs, pp).values()))
    ref = target_events(targets)
    res = {"scores": score_events(pred, ref), "event_counts": _score_fn("event_onset_200ms_fms").counts(pred, ref),
           "segment_counts": _score_fn("segment_1s_er").counts(pred, ref)}
    if cache is not None:
        cache[key] = (outputs, targets, res)
    return res


def f_from_counts(ntp: np.ndarray, nsys: np.ndarray, nref: np.ndarray) -> np.ndarray:
    """sed_eval's overall F-measure from summed counts (vectorised), an undefined value (no event predicted) read as 0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(nsys > 0, ntp / np.where(nsys > 0, nsys, 1), np.nan)
        r = np.where(nref > 0, ntp / np.where(nref > 0, nref, 1), np.nan)
        f = np.where((p == 0) & (r == 0), 0.0, 2 * p * r / (p + r))
    return np.where(np.isfinite(f), f, 0.0)


def er_from_counts(s: np.ndarray, d: np.ndarray, i: np.ndarray, nref: np.ndarray) -> np.ndarray:
    """sed_eval's overall error rate from summed counts: ``S/(N+eps) + D/(N+eps) + I/(N+eps)``."""
    eps = np.spacing(1)
    return s / (nref + eps) + d / (nref + eps) + i / (nref + eps)


def make_metrics(name: str) -> dict[str, Any]:
    """HEAR's scores under their own names: ``event_onset_200ms_fms`` (headline; ``NaN`` read as 0) with its
    ``event_onset_200ms_precision`` and ``event_onset_200ms_recall``, ``segment_1s_er`` (lower is better), clip-bootstrap
    intervals for the two scores, ``event_onset_200ms_fms_unseen_scenes`` (the headline over the eval files whose scene
    is in no train row), the floor ``event_onset_200ms_fms_floor`` and the disclosure ``n_events``."""
    from yavih.metrics import EmptyGroup
    from yavih.metrics.intervals import bootstrap_draws
    from yavih.metrics.registry import MetricSpec

    ro = frozenset({name})
    keys = frozenset(PROTOCOL)

    def value(metric: str, zero_nan: bool = True):
        def fn(o, t, p, sm):
            v = _evaluated(o, t, sm)["scores"][metric]
            return nan0(v) if zero_nan else float(v)
        return fn

    def draws_of(sm: Mapping[str, Any], n: int) -> np.ndarray:
        cfg = {"samples": 2000, "seed": 0, **dict(sm.get("bootstrap") or {})}
        return bootstrap_draws(n, samples=int(cfg["samples"]), seed=int(cfg["seed"]))

    def f_interval(kind, o, t, p, sm) -> tuple[float, float]:
        cnt = _evaluated(o, t, sm)["event_counts"]
        a = {k: np.asarray([c[k] for c in cnt], dtype=np.float64) for k in ("Ntp", "Nsys", "Nref")}
        d = draws_of(sm, len(cnt))
        stats = f_from_counts(a["Ntp"][d].sum(axis=1), a["Nsys"][d].sum(axis=1), a["Nref"][d].sum(axis=1))
        lo, hi = np.percentile(stats, [2.5, 97.5])
        return float(lo), float(hi)

    def er_interval(kind, o, t, p, sm) -> tuple[float, float]:
        cnt = _evaluated(o, t, sm)["segment_counts"]
        a = {k: np.asarray([c[k] for c in cnt], dtype=np.float64) for k in ("S", "D", "I", "Nref")}
        d = draws_of(sm, len(cnt))
        stats = er_from_counts(*(a[k][d].sum(axis=1) for k in ("S", "D", "I", "Nref")))
        stats = stats[np.isfinite(stats)]
        lo, hi = np.percentile(stats, [2.5, 97.5])
        return float(lo), float(hi)

    def unseen_scenes(o, t, p, sm):
        cnt = _evaluated(o, t, sm)["event_counts"]
        mask = np.asarray(sm.get("unseen_scene") or [], dtype=bool)
        if len(mask) != len(cnt):
            raise ValueError(f"unseen_scene has {len(mask)} entries for {len(cnt)} eval files")
        if not mask.any():
            raise EmptyGroup("no eval file has a scene outside the train rows")
        a = {k: np.asarray([c[k] for c in cnt], dtype=np.float64)[mask].sum() for k in ("Ntp", "Nsys", "Nref")}
        return float(f_from_counts(a["Ntp"], a["Nsys"], a["Nref"]))

    def floor_value(o, t, p, sm):
        if o is None:
            o = floor_outputs(sm["train_targets"], len(t))
        return value("event_onset_200ms_fms")(o, t, p, {**sm, "_sed_cache": {}})

    src = "hear-eval-kit heareval/score.py on sed_eval"
    return {
        "event_onset_200ms_fms": MetricSpec(name="event_onset_200ms_fms", fn=value("event_onset_200ms_fms"), readouts=ro, protocol_keys=keys,
                                            ci=frozenset({"bootstrap_clip"}), interval=f_interval,
                                            description=f"{src}: EventBasedMetrics(evaluate_onset=True, evaluate_offset=False, t_collar=0.2) overall "
                                                        "F-measure (micro over the eval files); NaN (no event predicted) read as 0"),
        "event_onset_200ms_precision": MetricSpec(name="event_onset_200ms_precision", fn=value("event_onset_200ms_precision"), readouts=ro,
                                                  protocol_keys=keys, description=f"{src}: the same evaluation's overall precision; NaN read as 0"),
        "event_onset_200ms_recall": MetricSpec(name="event_onset_200ms_recall", fn=value("event_onset_200ms_recall"), readouts=ro, protocol_keys=keys,
                                               description=f"{src}: the same evaluation's overall recall"),
        "event_onset_200ms_fms_unseen_scenes": MetricSpec(name="event_onset_200ms_fms_unseen_scenes", fn=unseen_scenes, readouts=ro, protocol_keys=keys,
                                                          description="event_onset_200ms_fms over the eval files whose scene (the clip id without its "
                                                                      "_ebr_ part) is in no train row of the run"),
        "segment_1s_er": MetricSpec(name="segment_1s_er", fn=value("segment_1s_er", zero_nan=False), readouts=ro, protocol_keys=keys, higher_is_better=False,
                                    ci=frozenset({"bootstrap_clip"}), interval=er_interval,
                                    description=f"{src}: SegmentBasedMetrics(time_resolution=1.0) overall error rate (S + D + I) / N"),
        "event_onset_200ms_fms_floor": MetricSpec(name="event_onset_200ms_fms_floor", fn=floor_value, readouts=ro, protocol_keys=keys, kind="floor",
                                                  floor_of=("event_onset_200ms_fms",),
                                                  description="event_onset_200ms_fms of the label-only constant output (train class activity)"),
        "n_events": MetricSpec(name="n_events", fn=lambda o, t, p, sm: float(sum(len(e) for e in unpack_targets(t))), readouts=ro, kind="disclosure",
                               higher_is_better=None, description="reference events scored"),
    }
