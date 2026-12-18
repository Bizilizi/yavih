"""HEAR 2021's ``dcase2016_task2`` split and event metadata, re-derived from the public DCASE 2016 task 2 files.

HEAR 2021 (https://github.com/hearbenchmark/hear-preprocess @ ``610d864b2c0f7064eaeced98ee8992d3914d58f1``, v2021.1.1,
Apache-2.0) ignores the 220 isolated training samples of DCASE 2016 task 2, pools the 18 development and the 54
public-test mixtures, and re-partitions the 72 files 60/20/20 into ``train`` / ``valid`` / ``test`` by file
(``hearpreprocess/dcase2016_task2.py``: ``split_mode: trainvaltest``, ``split_percentage`` ``{valid: 20, test: 20,
train: 60}``, ``sample_duration: 120.0``). This module copies the steps that decide a file's split and its events,
pandas replaced by lists (same sort, same ``random.Random`` shuffle, same rounding). Module scope: standard library.

Copied, each block marked below with its source:

* ``hearpreprocess/dcase2016_task2.py``: ``generic_task_config`` (the keys that decide the split and the events) and
  the annotation reader of ``ExtractMetadata.get_requires_metadata`` (``pd.read_csv(sep="\\t", header=None,
  names=["start", "end", "label"])``, start and end times multiplied by 1000 into milliseconds, every file in split
  ``train``). Changes: one annotation file's text in, a list of ``(start_ms, end_ms, label)`` out; decimal
  arithmetic for the conversion to milliseconds (:func:`read_annotation`).
* ``hearpreprocess/pipeline.py``: ``ExtractMetadata.relpath_to_unique_filestem`` and ``get_split_key`` (the split key
  is the file stem), ``ExtractMetadata.split_train_test_val`` (the case where neither ``valid`` nor ``test`` is
  present), ``ExtractMetadata.trim_event_metadata`` (events starting at or after 120 s dropped, those ending after it
  trimmed to it) and the label vocabulary of ``MetadataVocabulary`` (``enumerate(sorted(labelset))``). Changes: a
  list of file stems in, ``{stem: split}`` out; the diagnostics logging removed.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path

__all__ = ["TASK_CONFIG", "read_annotation", "relpath_to_unique_filestem", "split_train_test_val", "trim_event_metadata",
           "label_vocabulary"]

# --------------------------------------------------------------------------- hearpreprocess/dcase2016_task2.py
# The keys of generic_task_config that decide the split and the events (the rest names URLs and modes).
TASK_CONFIG = {
    "task_name": "dcase2016_task2",
    "version": "hear2021",
    "embedding_type": "event",
    "prediction_type": "multilabel",
    "split_mode": "trainvaltest",
    "sample_duration": 120.0,
    "evaluation": ["event_onset_200ms_fms", "segment_1s_er"],
    "split_percentage": {"valid": 20, "test": 20, "train": 60},
}


def read_annotation(text: str) -> list[tuple[float, float, str]]:
    """``ExtractMetadata.get_requires_metadata`` for one ``annotation/*.txt``: ``(start_ms, end_ms, label)`` per row,
    in file order. ``pd.read_csv(sep="\\t", header=None, names=["start", "end", "label"])`` parses the two times and
    skips blank lines; ``metadata["start"] *= 1000`` and ``metadata["end"] *= 1000`` follow. Change: the times are
    converted with decimal arithmetic (``float(Decimal(s) * 1000)``, the exact decimal millisecond): pandas' C parser
    and ``float()`` round some strings differently in the last bit (HEAR's published task files hold
    ``32410.0`` where ``float("32.41") * 1000`` is ``32409.999999999996``, and ``8109.999999999999`` for ``8.11``),
    so neither reproduces HEAR's files bit for bit; ``make_manifest.py --hear-archive`` checks all 2 376 events
    against those files (equal within 1e-6 ms)."""
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        start, end, label = line.split("\t")
        out.append((float(Decimal(start) * 1000), float(Decimal(end) * 1000), label))
    return out


# --------------------------------------------------------------------------- hearpreprocess/pipeline.py


def relpath_to_unique_filestem(relpath: str) -> str:
    """Convert a relpath to a unique filestem. Default: The relpath's filestem."""
    return Path(relpath).stem


SPLITS = ["train", "valid", "test"]


def split_train_test_val(split_keys_train: Iterable[str], task_config: Mapping = TASK_CONFIG) -> dict[str, str]:
    """``split_train_test_val`` when only ``train`` is present (``splits_to_sample == {"valid", "test"}``): the sorted
    unique split keys shuffled with ``random.Random("split_train_test_val")``; the first ``round(n * valid%)`` are
    ``valid``, the next ``round(n * test%)`` ``test``, the rest stay ``train``."""
    train_percentage = task_config["split_percentage"]["train"]
    valid_percentage = task_config["split_percentage"]["valid"]
    test_percentage = task_config["split_percentage"]["test"]
    assert (
        train_percentage + valid_percentage + test_percentage == 100
    ), f"{train_percentage + valid_percentage + test_percentage} != 100"

    # Deterministically sort all unique split_keys.
    split_keys = sorted(set(split_keys_train))
    # Deterministically shuffle all unique split_keys.
    rng = random.Random("split_train_test_val")
    rng.shuffle(split_keys)
    n = len(split_keys)

    n_valid = int(round(n * valid_percentage / 100))
    n_test = int(round(n * test_percentage / 100))
    assert n_valid > 0 or valid_percentage == 0
    assert n_test > 0 or test_percentage == 0
    valid_split_keys = set(split_keys[:n_valid])
    test_split_keys = set(split_keys[n_valid : n_valid + n_test])
    return {k: ("valid" if k in valid_split_keys else "test" if k in test_split_keys else "train") for k in split_keys}


def trim_event_metadata(events: Sequence[tuple[float, float, str]], duration: float) -> list[tuple[float, float, str]]:
    """Retain only events which start before the sample duration and trim them if they extend beyond it (times in
    milliseconds, ``duration`` in seconds)."""
    # Since the duration in the task config is in seconds convert to milliseconds
    duration_ms = duration * 1000.0
    # Drop the events starting at or after the sample duration
    trimmed = [e for e in events if e[0] < duration_ms]
    # Trim the events starting before but extending beyond the sample duration
    trimmed = [(s, duration_ms if e > duration_ms else e, lab) for s, e, lab in trimmed]
    assert all(s < duration_ms for s, _, _ in trimmed)
    assert all(e <= duration_ms for _, e, _ in trimmed)
    return trimmed


def label_vocabulary(labels: Iterable[str]) -> list[str]:
    """``MetadataVocabulary``: ``labelvocabulary.csv`` is ``enumerate(sorted(list(labelset)))``."""
    return sorted(set(labels))
