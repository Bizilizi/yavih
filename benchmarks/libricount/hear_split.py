# ruff: noqa: B007  -- the copied upstream loop keeps its own style
"""HEAR's five LibriCount folds, re-derived from the file names of the LibriCount10 0dB archive, without pandas.

HEAR 2021 (https://github.com/hearbenchmark/hear-preprocess, secret task ``libricount``, version
``v1.0.0-hear2021``, ``split_mode: new_split_kfold``, ``nfolds: 5``) reads every ``test/*.wav`` of the Zenodo
archive ``LibriCount10-0dB.zip``, labels it with the speaker count in front of the first ``_`` of its file name,
keys it by its file stem and splits the sorted stems into five folds with a seeded shuffle. There is no TensorFlow
Datasets layer (unlike HEAR's ``tfds_crema_d``): a clip's fold depends on the set of stems alone. Module scope
imports the standard library and numpy only.

Copied code, every block marked below with its source; hear-preprocess
(https://github.com/hearbenchmark/hear-preprocess @ ``610d864b2c0f7064eaeced98ee8992d3914d58f1``, v2021.1.1,
Apache-2.0):

* ``hearpreprocess/secrettasks/hearsecrettasks/libricount.py``: ``generic_task_config`` (the values that decide
  the rows, the labels and the folds) and ``ExtractMetadata.get_requires_metadata`` (the label of a wav). Change:
  a function over one file name instead of a pandas ``apply`` over ``rglob("*.wav")`` of the extracted ``test/``
  directory;
* ``hearpreprocess/pipeline.py``: ``ExtractMetadata.relpath_to_unique_filestem`` and ``get_split_key`` (the split
  key of a scene task is its unique file stem, the default neither LibriCount nor its base class overrides) and
  ``ExtractMetadata.split_k_folds``. Changes: pandas replaced by lists and dicts (the same ``sorted`` of the unique
  split keys, the same ``random.Random(seed)`` shuffle, the same ``np.array_split``, the same check that every fold
  holds every label, the same seed retries); the ``small`` mode and the event/multilabel branch removed (LibriCount
  is a ``full``, scene, multiclass task).
"""

from __future__ import annotations

import collections
import copy
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- hearsecrettasks/libricount.py
# generic_task_config, the keys that decide rows, labels and folds (download_urls kept for its md5; the "small"
# mode, HEAR's own 2 s debugging subset from a personal GitHub repository, is not part of the task).
generic_task_config = {
    "task_name": "libricount",
    "version": "v1.0.0-hear2021",
    "embedding_type": "scene",
    "prediction_type": "multiclass",
    "split_mode": "new_split_kfold",
    # This is standard in literature
    "nfolds": 5,
    # All sound are 5 seconds
    "sample_duration": 5.0,
    "evaluation": ["top1_acc", "mAP", "d_prime", "aucroc"],
    "download_urls": [
        {
            "split": "train",
            "url": "https://zenodo.org/record/1216072/files/LibriCount10-0dB.zip?download=1",  # noqa: E501
            "md5": "30c8f844dc59fa65d216d53db9dc37e2",
        }
    ],
    "default_mode": "full",
}


def label_of(relpath: str) -> str:
    """ExtractMetadata.get_requires_metadata: ``label = relpath.name.split("_")[0]`` (the count, as a string)."""
    return Path(relpath).name.split("_")[0]


# --------------------------------------------------------------------------- hearpreprocess/pipeline.py


def relpath_to_unique_filestem(relpath: str) -> str:
    """
    Convert a relpath to a unique filestem.
    Default: The relpath's filestem.
    Override: e.g. for speech commands, we include the command
    (parent directory) name so as not to clobber filestems.
    """
    return Path(relpath).stem


def split_k_folds(split_key_label: Sequence[tuple[str, str]], k_folds: int = 5) -> dict[str, str]:
    """ExtractMetadata.split_k_folds: ``{split_key: "fold%02d"}`` (change: (split_key, label) pairs instead of the
    metadata frame; the split key is the unique file stem, ``get_split_key``'s default, one row per file)."""
    SEED_RETRIES = 1000
    # Deterministically sort all unique split_keys.
    split_keys = sorted({k for k, _ in split_key_label})
    labels = {lab for _, lab in split_key_label}

    # A set of seeds will be tried to ensure each fold has at least
    # one example for each label
    # Since seeds are tried sequentially, this is still deterministic
    # The first seed remains "split_k_folds" to maintain consistency with
    # previous versions
    seeds = ["split_k_folds"] + [
        f"split_k_folds_retry_{i}" for i in range(SEED_RETRIES - 1)
    ]

    fold_of: dict[str, str] = {}
    for i, seed in enumerate(seeds):
        # Deterministically shuffle all unique split_keys.
        rng = random.Random(seed)
        shuffled_split_keys = copy.deepcopy(split_keys)
        rng.shuffle(shuffled_split_keys)

        # Equally split the split_keys into k folds and label accordingly
        folds_keys = np.array_split(shuffled_split_keys, k_folds)
        fold_of = {}
        for j, fold in enumerate(folds_keys):
            for key in fold.tolist():
                fold_of[key] = f"fold{j:02d}"

        per_fold: dict[str, set] = collections.defaultdict(set)
        for key, lab in split_key_label:
            per_fold[fold_of[key]].add(lab)
        if all(per_fold[f"fold{j:02d}"] == labels for j in range(k_folds)):
            break

    if i == len(seeds) - 1:
        raise AssertionError(
            "All the seeds were tried, but the data couldnot be split into "
            "folds with at least one example for each label"
        )
    return fold_of


# --------------------------------------------------------------------------- the whole derivation


def derive(wav_relpaths: Sequence[str]) -> list[dict[str, str]]:
    """Every wav in the given order: ``{relpath, stem, label, fold}`` (HEAR's stem, label and fold)."""
    stems = [relpath_to_unique_filestem(p) for p in wav_relpaths]
    # pipeline.ExtractMetadata.postprocess_all_metadata: one unique_filestem per relpath
    if len(set(stems)) != len(stems):
        raise AssertionError("HEAR file stems are not unique")
    pairs = [(s, label_of(p)) for s, p in zip(stems, wav_relpaths, strict=True)]
    folds = split_k_folds(pairs, generic_task_config["nfolds"])
    return [{"relpath": p, "stem": s, "label": lab, "fold": folds[s]}
            for p, (s, lab) in zip(wav_relpaths, pairs, strict=True)]
