# ruff: noqa: B007  -- the copied upstream loops keep their own style
"""HEAR's Gunshot Triangulation task, re-built from the four raw recordings without luigi, librosa, numba or pandas.

HEAR 2021 (https://github.com/hearbenchmark/hear-preprocess, secret task ``gunshot_triangulation``, version
``v1.0``, ``split_mode: new_split_kfold``, ``nfolds: 7``) downloads the four raw recordings of Zenodo record
3997406 (one long 48 kHz recording per iPod Touch), aligns them with fixed per-microphone offsets, finds the 22
shot onsets on microphone 1, and cuts a 1.5 s clip from 1/8 s before each onset out of all four recordings:
``mic<m>_shot<s>_fid<f>.wav``, 88 clips. The label is the microphone, the split key the firearm, and the seven
firearms are dealt into seven folds with a seeded shuffle. Module scope imports the standard library and numpy only.

Copied code, every block marked below with its source; hear-preprocess
(https://github.com/hearbenchmark/hear-preprocess @ ``610d864b2c0f7064eaeced98ee8992d3914d58f1``, v2021.1.1,
Apache-2.0):

* ``hearpreprocess/secrettasks/hearsecrettasks/gunshot_triangulation.py``:

  * ``generic_task_config`` (the values that decide the rows, the labels and the folds; the ``small`` mode, HEAR's
    own debugging subset from a personal GitHub repository, is not part of the task);
  * ``GenerateTrainDataset.find_shots`` (unchanged but for the ``@staticmethod @jit`` decorators: numba is not
    needed) and ``GenerateTrainDataset.run`` as :func:`cut_clips` (``micoffsets``, ``shot_firearm_ids``, the
    alignment, the onset search on microphone 1 and the 1.5 s cut). Changes: the recordings are passed in as
    arrays instead of being read with ``librosa.load(recording, sr=48000)`` (the four wavs are 48 kHz mono PCM_16,
    so librosa resamples nothing: it returns the samples divided by 32 768 as float32, which
    :func:`as_librosa_float` reproduces for the onset search); the clips are returned instead of written with
    ``sf.write``, and they are cut from the 16-bit samples themselves (see "Changes from HEAR" below);
  * ``ExtractMetadata.get_requires_metadata`` (the label and the firearm id of a clip, from its file name) and
    ``ExtractMetadata.get_split_key`` (the firearm id). Change: functions over one file stem instead of pandas
    ``apply`` over ``rglob("*.wav")``;

* ``hearpreprocess/pipeline.py``: ``ExtractMetadata.relpath_to_unique_filestem`` and ``ExtractMetadata.split_k_folds``.
  Changes: pandas replaced by lists and dicts (the same ``sorted`` of the unique split keys, the same
  ``random.Random(seed)`` shuffle, the same ``np.array_split``, the same check that every fold holds every label,
  the same seed retries); the ``small`` mode and the event/multilabel branch removed (a ``full``, scene,
  multiclass task).

Changes from HEAR (and why): HEAR writes each cut, a float32 array, with ``sf.write`` (16-bit PCM by default), so
libsndfile scales the floats back to integers by a rule of its own release. :func:`cut_clips` cuts the stored 16-bit
samples instead, so a clip is a lossless span of the dataset's own recording whatever the libsndfile. The result is
the same: all 88 clips equal HEAR's published clips (Zenodo 6332517) sample for sample, which
``prepare/02_segment.py`` checks whenever HEAR's archive is staged.

Written here (no implementation to copy): :data:`SHOT_ONSETS`, the onsets ``find_shots`` finds on the published
``mic1raw.wav`` (without numba the search walks the 85 million aligned samples in about ten seconds), and the
helpers below it (the 88 stems in order, a clip's first sample in its recording, the rows with their folds).
"""

from __future__ import annotations

import collections
import copy
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- hearsecrettasks/gunshot_triangulation.py
# generic_task_config, the keys that decide rows, labels and folds (download_urls kept for their md5s).
generic_task_config = {
    "task_name": "gunshot_triangulation",
    # Zenodo has no version?
    "version": "v1.0",
    "embedding_type": "scene",
    "prediction_type": "multiclass",
    "split_mode": "new_split_kfold",
    # 7 folds, one corresponding to each firearmID, there are total 7 firearms
    "nfolds": 7,
    # 22 shots, each of 1.5 seconds is partitioned out from each audio
    "sample_duration": 1.5,
    "evaluation": ["top1_acc", "mAP", "d_prime", "aucroc"],
    "download_urls": [
        {
            "split": "train",
            "url": "https://zenodo.org/record/3997406/files/mic1raw.wav?download=1",  # noqa: E501
            "md5": "e2f4acad742278c973e9c190fee03b5f",
        },
        {
            "split": "train",
            "url": "https://zenodo.org/record/3997406/files/mic2raw16b.wav?download=1",  # noqa: E501
            "md5": "184d888f457f331f592eeb4ee5fa12e2",
        },
        {
            "split": "train",
            "url": "https://zenodo.org/record/3997406/files/mic3raw.wav?download=1",  # noqa: E501
            "md5": "db2ffa4fdf8b42b98c208670f4578b4b",
        },
        {
            "split": "train",
            "url": "https://zenodo.org/record/3997406/files/mic4raw.wav?download=1",  # noqa: E501
            "md5": "571da84eecf397bf0356a24400769ced",
        },
    ],
    "default_mode": "full",
    "max_task_duration_by_fold": None,
}

# GenerateTrainDataset.run: the constants.
micoffsets: list[int] = [15764451, 13764742, 9334032, 6794611]
recordings_names: list[str] = ["mic1raw", "mic2raw16b", "mic3raw", "mic4raw"]
# For each mic, the first 4 identified shots corresponds to Firearm ID of 1,
# followed by 3 shots for each consecutive id - 2, 3, 4, 5, 6, 7
# https://zenodo.org/record/3997406#.YaIaoPFBzt0
shot_firearm_ids: list[int] = [1] + [(shot) // 3 + 1 for shot in range(21)]
sr = 48000


def find_shots(audio, min_samples_between_shots, num_shots):
    """
    Returns a list of shot start times (sample indices) from an audio buffer.
    Identifies a shot onset as corresponding to a sample with
        - an abs value greater than 0.8 and
        - at least min_sample_between_shots in distance from the previous onset.
    This is the same method used in matlab file provided in the original dataset
    """
    in_shot = False
    shot_starts = []
    for i, sample in enumerate(audio):
        if not in_shot and np.abs(sample) >= 0.8 and len(shot_starts) < num_shots:
            shot_starts.append(i)
            in_shot = True

        if in_shot and i - shot_starts[-1] > min_samples_between_shots:
            in_shot = False

    return shot_starts


def as_librosa_float(samples: np.ndarray) -> np.ndarray:
    """What ``librosa.load(path, sr=48000)`` returns for a 48 kHz PCM_16 wav: the samples / 32 768 as float32
    (soundfile's float read, no resampling). Change: a function over the decoded 16-bit samples."""
    return np.asarray(samples, dtype=np.int16).astype(np.float32) / np.float32(32768.0)


def cut_clips(recordings: Sequence[np.ndarray]) -> tuple[list[int], dict[str, np.ndarray]]:
    """GenerateTrainDataset.run without the file I/O: ``recordings`` are the four recordings' whole 16-bit sample
    arrays, in ``recordings_names`` order. Returns the 22 onsets (indices into microphone 1's aligned array) and
    ``{"mic<m>_shot<s>_fid<f>": int16 samples}`` in HEAR's writing order (shot by shot, microphones 1 to 4)."""
    audio = []
    for i, samples in enumerate(recordings):
        # Clip beginning and align audio from each mic
        samples = samples[micoffsets[i] - sr :]
        audio.append(samples)

    # Find the shot start frames for the first audio
    shot_starts = find_shots(as_librosa_float(audio[0]), 25000, 22)

    # Trim all audio clips based on the shot start frames from the first mic
    # since audio from each mic is already aligned
    clips: dict[str, np.ndarray] = {}
    for j, starts in enumerate(shot_starts):
        for i in range(len(audio)):
            # Start the clip for the shot before 1/8 seconds of the
            # identified start time for the shot
            start_time = int(starts - sr / 8)
            # Each shot duration should be 1.5 secs
            shot = audio[i][start_time : start_time + sr + int(sr / 2)]
            mic_id: int = i + 1  # Mics are 1, 2, 3, 4
            shot_id: int = j
            firearm_id: int = shot_firearm_ids[shot_id]

            clips[f"mic{mic_id}_shot{shot_id}_fid{firearm_id}"] = np.asarray(shot, dtype=np.int16)
    return [int(s) for s in shot_starts], clips


def label_of(stem: str) -> str:
    """ExtractMetadata.get_requires_metadata: ``label = name.split(".")[0].split("_")[-3]`` (the microphone)."""
    return stem.split(".")[0].split("_")[-3]


def firearm_of(stem: str) -> str:
    """ExtractMetadata.get_requires_metadata: ``firearm_id = name.split(".")[0].split("_")[-1]`` (the split key,
    ``get_split_key``)."""
    return stem.split(".")[0].split("_")[-1]


# --------------------------------------------------------------------------- hearpreprocess/pipeline.py


def relpath_to_unique_filestem(relpath: str) -> str:
    """
    Convert a relpath to a unique filestem.
    Default: The relpath's filestem.
    Override: e.g. for speech commands, we include the command
    (parent directory) name so as not to clobber filestems.
    """
    return Path(relpath).stem


def split_k_folds(split_key_label: Sequence[tuple[str, str]], k_folds: int = 7) -> dict[str, str]:
    """ExtractMetadata.split_k_folds: ``{split_key: "fold%02d"}`` (change: (split_key, label) pairs instead of the
    metadata frame; the split key is the firearm id, ``get_split_key`` of the task)."""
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


# --------------------------------------------------------------------------- written here


# The 22 onsets find_shots finds on the published mic1raw.wav (sha256 ae1b102e…), as indices into the array aligned at
# micoffsets[0] - sr; prepare/02_segment.py refuses a recording whose onsets differ.
SHOT_ONSETS: tuple[int, ...] = (
    47999, 206267, 338705, 452083,                    # firearm 1, shots 0-3
    1651577, 1796975, 1955578,                        # firearm 2
    3074057, 3254763, 3454610,                        # firearm 3
    4620836, 4774892, 4916165,                        # firearm 4
    58921869, 59426877, 59992465,                     # firearm 5
    63744158, 64250502, 64819027,                     # firearm 6
    68671437, 69162084, 69807105,                     # firearm 7
)


def clip_stems() -> list[str]:
    """The 88 clip stems in HEAR's writing order (shot by shot, microphones 1 to 4)."""
    return [f"mic{i + 1}_shot{j}_fid{shot_firearm_ids[j]}" for j in range(22) for i in range(4)]


def clip_start(stem: str, onsets: Sequence[int] = SHOT_ONSETS) -> int:
    """The first sample of a clip in its raw recording: ``micoffsets[m] - sr + onset - sr / 8``."""
    mic = int(label_of(stem)[3:]) - 1
    shot = int(stem.split("_")[1][4:])
    return micoffsets[mic] - sr + int(onsets[shot] - sr / 8)


def derive(stems: Sequence[str]) -> list[dict[str, str]]:
    """Every clip in the given order: ``{stem, label, firearm_id, shot, fold}`` (HEAR's label, split key and fold)."""
    if len(set(stems)) != len(stems):
        raise AssertionError("HEAR file stems are not unique")
    pairs = [(firearm_of(s), label_of(s)) for s in stems]
    folds = split_k_folds(pairs, generic_task_config["nfolds"])
    return [{"stem": s, "label": lab, "firearm_id": fid, "shot": s.split("_")[1][4:], "fold": folds[fid]}
            for s, (fid, lab) in zip(stems, pairs, strict=True)]
