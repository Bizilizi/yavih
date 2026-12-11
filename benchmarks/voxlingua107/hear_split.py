# ruff: noqa: B007  -- the copied upstream code keeps its own style (the loop variable of the seed loop)
"""HEAR 2021's ``vox_lingua_top10`` task, re-derived from the file names of VoxLingua107's ``dev.zip`` without
luigi, pandas or TensorFlow.

hear-preprocess (https://github.com/hearbenchmark/hear-preprocess @ ``610d864b2c0f7064eaeced98ee8992d3914d58f1``,
v2021.1.1, Apache-2.0) builds the task from VoxLingua107's development set alone (``dev.zip``, md5
``07fbd4732c97f28c10ec8dcfed4f600e``): every wav of the archive is a row, its label is its parent folder (the
language code), the ten most frequent labels are kept, and the kept rows are cut into five folds by a seeded
shuffle of their sorted file stems. A clip's fold therefore depends on the set of kept file names only. Module
scope imports the standard library and numpy only.

Copied code, every block marked below with its source:

* ``hearpreprocess/secrettasks/hearsecrettasks/vox_lingua_top10.py`` (added in hear-preprocess ``497c4f2``):
  ``NUMBER_OF_LANGUAGES``, the keys of ``generic_task_config`` that move a number, the label of
  ``ExtractMetadata.get_requires_metadata`` (``relpath.parent.name``) and ``ExtractMetadata.select_top_k_categories``
  (``metadata["label"].value_counts()[:k]``). Changes: a list of relative paths instead of the extracted directory
  and its ``rglob("*.wav")``; ``value_counts`` replaced by a count sorted by decreasing frequency, and the cut
  refused when the k-th and the (k+1)-th label tie (pandas does not define their order; VoxLingua107's dev set has
  no tie there: 85 clips for the 10th language, 82 for the 11th).
* ``hearpreprocess/pipeline.py``: ``ExtractMetadata.relpath_to_unique_filestem`` and ``get_split_key`` (the
  default: the split key is the file stem), the uniqueness checks of ``postprocess_all_metadata`` and
  ``split_k_folds``. Changes: pandas replaced by lists and dicts (same sort, same ``random.Random`` shuffle, same
  ``np.array_split``, same check that every fold holds every label); the ``small`` mode branch removed.

Written here: :func:`derive`, which chains the steps in hear-preprocess's order.
"""

from __future__ import annotations

import collections
import copy
import random
from collections.abc import Sequence
from pathlib import PurePosixPath

import numpy as np

# --------------------------------------------------------------------------- hear-preprocess vox_lingua_top10.py

# Select the number of languages to include in the dataset.
# A lot of languages have too few labels
NUMBER_OF_LANGUAGES: int = 10

TASK_CONFIG = {  # the keys of generic_task_config that move a number (copied, unchanged)
    "task_name": "vox_lingua_top10",
    "version": "hear2021",
    "embedding_type": "scene",
    "prediction_type": "multiclass",
    "split_mode": "new_split_kfold",
    "nfolds": 5,
    # "min": 1.75, "max": 19.98, "10th": 4.31, "25th": 6.19, "50th": 9.18,
    # "75th": 14.07, "90th": 17.06, "95th": 18.64
    "sample_duration": 18.64,
    "evaluation": ["top1_acc", "mAP", "d_prime", "aucroc"],
}


def label_of(relpath: str) -> str:
    """ExtractMetadata.get_requires_metadata: ``label = relpath.parent.name`` (change: one relative path)."""
    return PurePosixPath(relpath).parent.name


def select_top_k_categories(relpaths: Sequence[str], k: int = NUMBER_OF_LANGUAGES) -> list[str]:
    """ExtractMetadata.select_top_k_categories: the ``k`` most frequent labels (change: the list of the labels kept,
    most frequent first; a tie across the cut is refused instead of left to pandas)."""
    counts = collections.Counter(label_of(p) for p in relpaths)
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    if len(ranked) > k and ranked[k - 1][1] == ranked[k][1]:
        raise AssertionError(f"labels {ranked[k - 1][0]} and {ranked[k][0]} tie at the top-{k} cut ({ranked[k][1]} clips)")
    return [lab for lab, _ in ranked[:k]]


# --------------------------------------------------------------------------- hear-preprocess pipeline.py


def relpath_to_unique_filestem(relpath: str) -> str:
    """
    Convert a relpath to a unique filestem.
    Default: The relpath's filestem.
    """
    return PurePosixPath(relpath).stem


def check_unique_filestems(relpaths: Sequence[str]) -> None:
    """postprocess_all_metadata: no slash in a stem, one stem per relpath and one relpath per stem."""
    stems = [relpath_to_unique_filestem(p) for p in relpaths]
    assert not any("/" in s for s in stems)
    assert len(set(relpaths)) == len(set(stems)), f"{len(set(relpaths))} != {len(set(stems))}"


def split_k_folds(split_key_label: Sequence[tuple[str, str]], k_folds: int = 5) -> dict[str, str]:
    """ExtractMetadata.split_k_folds: ``{split_key: "fold%02d"}`` (change: (split_key, label) pairs instead of the
    metadata frame; the split key of this task is the unique file stem, one row per file)."""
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


# --------------------------------------------------------------------------- the whole derivation (written here)


def derive(relpaths: Sequence[str]) -> list[dict[str, str]]:
    """The rows of HEAR's task, in the order of ``relpaths`` (the archive's): ``{relpath, stem, label, fold}`` of
    every wav whose language is among the ten most frequent."""
    wavs = [p for p in relpaths if p.endswith(".wav")]
    top = set(select_top_k_categories(wavs, NUMBER_OF_LANGUAGES))
    kept = [p for p in wavs if label_of(p) in top]
    check_unique_filestems(kept)
    folds = split_k_folds([(relpath_to_unique_filestem(p), label_of(p)) for p in kept], int(TASK_CONFIG["nfolds"]))
    return [{"relpath": p, "stem": relpath_to_unique_filestem(p), "label": label_of(p),
             "fold": folds[relpath_to_unique_filestem(p)]} for p in kept]
