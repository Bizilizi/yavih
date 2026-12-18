# ruff: noqa: B007  -- the copied upstream code keeps its own style (the loop variable of the seed loop)
"""HEAR 2021's ``vocal_imitation`` task, re-derived from the member list of the Vocal Imitation Set v1.1.3 archive
and its ``vocal_imitations.txt`` without luigi, pandas or TensorFlow.

hear-preprocess (https://github.com/hearbenchmark/hear-preprocess @ ``610d864b2c0f7064eaeced98ee8992d3914d58f1``,
v2021.1.1, Apache-2.0) builds the task from one file, ``VocalImitationSet_v1.1.3.zip`` (Zenodo record 1340763, md5
``386e7b1487fe0800ade4916c344086bc``): every wav under ``VocalImitationSet/vocal_imitations/included/`` is a row,
joined one to one with the row of ``vocal_imitations.txt`` whose ``imitation_filename`` is its file name among the
rows marked ``included``; its label is that row's ``reference_filename`` (the Freesound recording that was
imitated, one per sound class: 302 labels); the rows are cut into three folds by a seeded shuffle of their sorted
file stems, retried with the next seed until every fold holds every label. A clip's fold therefore depends on the
set of included file names and their labels only. Module scope imports the standard library and numpy only.

Copied code, every block marked below with its source:

* ``hearpreprocess/secrettasks/hearsecrettasks/vocal_imitation.py``: the keys of ``generic_task_config`` that move a
  number, and ``ExtractMetadata.get_requires_metadata`` (the ``included`` filter, the inner join on the file name
  with ``validate="1:1"``, ``label = reference_filename``, the check that every wav has its metadata row). Changes:
  a list of relative paths and the parsed rows of ``vocal_imitations.txt`` instead of the extracted directory, its
  ``rglob("*.wav")`` and ``pd.read_csv(sep="\\t")``; pandas' ``astype(bool)`` of the ``included`` column is the
  comparison with the text ``True`` (every value of the column is ``True`` or ``False``; another is refused).
* ``hearpreprocess/pipeline.py``: ``ExtractMetadata.relpath_to_unique_filestem`` and ``get_split_key`` (the
  default: the split key is the file stem; the task comments that the participant is deliberately not used), the
  uniqueness checks of ``postprocess_all_metadata`` and ``split_k_folds``. Changes: pandas replaced by lists and
  dicts (same sort, same ``random.Random`` shuffle, same ``np.array_split``, same check that every fold holds every
  label, ``metadata.groupby("split")["label"].nunique() == metadata["label"].nunique()``); the ``small`` mode branch
  removed; the seed that succeeded is returned with the folds.

Written here: :func:`derive`, which chains the steps in hear-preprocess's order.
"""

from __future__ import annotations

import collections
import copy
import random
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath

import numpy as np

# --------------------------------------------------------------------------- hear-preprocess vocal_imitation.py

TASK_CONFIG = {  # the keys of generic_task_config that move a number (copied, unchanged)
    "task_name": "vocal_imitation",
    # Zenodo URL identifies this as 1.1.3 twice (in the title and
    # filename) and as 2.0 once (in the sidebar)
    "version": "v1.1.3",
    "embedding_type": "scene",
    "prediction_type": "multiclass",
    "split_mode": "new_split_kfold",
    "nfolds": 3,
    # "mean": 6.01, "var": 13.31, "min": 0.09, "max": 21.74, "10th": 1.62,
    # "25th": 2.93, "50th": 5.46, "75th": 8.96, "90th": 10.4, "95th": 11.26
    "sample_duration": 11.26,
    "evaluation": ["mAP", "d_prime", "aucroc", "top1_acc"],
}

INCLUDED_DIR = "VocalImitationSet/vocal_imitations/included"   # split_path below, relative to the extracted archive


def get_requires_metadata(relpaths: Sequence[str], source_metadata: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """ExtractMetadata.get_requires_metadata: ``[{relpath, label}]`` in the order of ``relpaths`` (change: the wavs
    under ``included/`` as relative paths, the rows of ``vocal_imitations.txt`` as dicts)."""
    # Select audio which are in the included set
    bad = sorted({r["included"] for r in source_metadata} - {"True", "False"})
    if bad:
        raise AssertionError(f"vocal_imitations.txt: 'included' values {bad} (expected True / False)")
    source_metadata = [r for r in source_metadata if r["included"] == "True"]

    audio_files = [p for p in relpaths if p.startswith(INCLUDED_DIR + "/") and p.endswith(".wav")]   # split_path.rglob("*.wav")
    # Participant ID is not used as a split key, as it makes the folds unstable
    # due to its inconsistent distribution across the dataset
    by_name: dict[str, list[Mapping[str, str]]] = collections.defaultdict(list)
    for r in source_metadata:
        by_name[r["imitation_filename"]].append(r)
    names = [PurePosixPath(p).name for p in audio_files]
    # merge(..., how="inner", validate="1:1"): a key repeated on either side is refused
    dup_left = sorted(n for n, c in collections.Counter(names).items() if c > 1)
    dup_right = sorted(n for n, rs in by_name.items() if len(rs) > 1)
    if dup_left or dup_right:
        raise AssertionError(f"merge keys are not unique (validate='1:1'): {(dup_left + dup_right)[:3]}")
    metadata = [
        # The reference filename is used as the label
        # Given the imitation, the reference file will be predicted
        {"relpath": p, "label": by_name[n][0]["reference_filename"]}
        for p, n in zip(audio_files, names, strict=True) if n in by_name
    ]

    assert len(audio_files) == len(
        metadata
    ), "Some audio files donot have the corresponding metadata"

    return metadata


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


def split_k_folds(split_key_label: Sequence[tuple[str, str]], k_folds: int = 3) -> tuple[dict[str, str], str]:
    """ExtractMetadata.split_k_folds: ``({split_key: "fold%02d"}, the seed that succeeded)`` (change: (split_key,
    label) pairs instead of the metadata frame; the split key of this task is the unique file stem, one row per
    file)."""
    SEED_RETRIES = 1000
    # Deterministically sort all unique split_keys.
    split_keys = sorted({k for k, _ in split_key_label})
    n_labels = len({lab for _, lab in split_key_label})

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

        # metadata.groupby("split")["label"].nunique() == metadata["label"].nunique()
        per_fold: dict[str, set] = collections.defaultdict(set)
        for key, lab in split_key_label:
            per_fold[fold_of[key]].add(lab)
        if all(len(per_fold[f"fold{j:02d}"]) == n_labels for j in range(k_folds)):
            break

    if i == len(seeds) - 1:
        raise AssertionError(
            "All the seeds were tried, but the data couldnot be split into "
            "folds with at least one example for each label"
        )
    return fold_of, seed


# --------------------------------------------------------------------------- the whole derivation (written here)


def derive(relpaths: Sequence[str], source_metadata: Sequence[Mapping[str, str]]) -> tuple[list[dict[str, str]], str]:
    """The rows of HEAR's task, in the order of ``relpaths`` (the archive's), and the seed of the folds:
    ``{relpath, stem, label, fold}`` of every included imitation."""
    metadata = get_requires_metadata(relpaths, source_metadata)
    check_unique_filestems([m["relpath"] for m in metadata])
    folds, seed = split_k_folds([(relpath_to_unique_filestem(m["relpath"]), m["label"]) for m in metadata],
                                int(TASK_CONFIG["nfolds"]))
    return [{"relpath": m["relpath"], "stem": relpath_to_unique_filestem(m["relpath"]), "label": m["label"],
             "fold": folds[relpath_to_unique_filestem(m["relpath"])]} for m in metadata], seed
