"""HEAR 2021's two scores of ``dcase2016_task2``: ``event_onset_200ms_fms`` (primary) and ``segment_1s_er``.

Source: hear-eval-kit (https://github.com/hearbenchmark/hear-eval-kit @ ``855964977238e89dfc76394aa11c37010edb6f20``,
tag v2021.1.3, Apache-2.0), ``heareval/score.py``: ``ScoreFunction`` (``__init__``, ``__call__``, ``__str__``),
``SoundEventScore`` (``__init__``, ``_compute``, ``sed_eval_event_container``), ``EventBasedScore``,
``SegmentBasedScore``, and the ``event_onset_200ms_fms`` and ``segment_1s_er`` entries of ``available_scores``.
Changes: ``sed_eval.sound_event`` and ``dcase_util.containers.MetaDataContainer`` are the copies in
``sed_eval_metrics.py`` (``MetaDataContainer(...)`` → ``meta_container``, ``.filter(filename=...)`` →
``filter_filename``); ``validate_score_return_type`` is inlined as an assertion; ``label_to_idx`` and the
type-annotation imports trimmed; ``SoundEventScore.counts`` added (the same evaluation, returning sed_eval's per-file
counts for the folder's clip-bootstrap interval). Module scope: standard library and numpy; ``sed_eval_metrics.py``
is imported by path from this folder.

What HEAR passes: ``predictions`` and ``targets`` are ``{file name: [{"label", "start", "end"}, ...]}`` with times in
milliseconds; every file of ``predictions`` is evaluated (HEAR's predictions hold one entry per scored file, empty
when nothing was detected), against the targets of the same file; the overall (micro, over all files) scores are
read, the first one named is the score.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from collections import ChainMap
from functools import partial
from pathlib import Path
from typing import Any


def _sibling(name: str):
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


sed_eval = _sibling("sed_eval_metrics.py")

__all__ = ["ScoreFunction", "SoundEventScore", "EventBasedScore", "SegmentBasedScore", "available_scores"]


class ScoreFunction:
    """
    A simple abstract base class for score functions
    """

    def __init__(self, label_to_idx: dict, name: str | None = None, maximize: bool = True):
        self.label_to_idx = label_to_idx
        if name:
            self.name = name
        self.maximize = maximize

    def __call__(self, *args, **kwargs):
        ret = self._compute(*args, **kwargs)
        assert isinstance(ret, (tuple, float)), f"Return type {type(ret)} is unexpected"
        return ret

    def _compute(self, predictions: Any, targets: Any, **kwargs):
        raise NotImplementedError("Inheriting classes must implement this function")

    def __str__(self):
        return self.name


class SoundEventScore(ScoreFunction):
    """
    Scores for sound event detection tasks using sed_eval
    """

    # Score class must be defined in inheriting classes
    score_class: Any = None

    def __init__(self, label_to_idx: dict, scores: tuple, params: dict | None = None, name: str | None = None,
                 maximize: bool = True):
        """
        :param scores: Scores to use, from the list of overall SED eval scores.
            The first score in the tuple will be the primary score for this metric
        :param params: Parameters to pass to the scoring function,
                       see inheriting children for details.
        """
        if params is None:
            params = {}
        super().__init__(label_to_idx=label_to_idx, name=name, maximize=maximize)
        self.scores = scores
        self.params = params
        assert self.score_class is not None

    def _evaluated(self, predictions: dict, targets: dict):
        # Containers of events for sed_eval
        reference_event_list = self.sed_eval_event_container(targets)
        estimated_event_list = self.sed_eval_event_container(predictions)

        # This will break in Python < 3.6 if the dict order is not
        # the insertion order I think. I'm a little worried about this line
        scores = self.score_class(
            event_label_list=list(self.label_to_idx.keys()), **self.params
        )

        for filename in predictions:
            scores.evaluate(
                reference_event_list=sed_eval.filter_filename(reference_event_list, filename),
                estimated_event_list=sed_eval.filter_filename(estimated_event_list, filename),
            )
        return scores

    def _compute(self, predictions: dict, targets: dict, **kwargs):
        scores = self._evaluated(predictions, targets)

        # results_overall_metrics return a pretty large nested selection of scores,
        # with dicts of scores keyed on the type of scores, like f_measure, error_rate,
        # accuracy
        nested_overall_scores = scores.results_overall_metrics()
        # Open up nested overall scores
        overall_scores = dict(ChainMap(*nested_overall_scores.values()))
        # Return the required scores as tuples. The scores are returned in the
        # order they are passed in the `scores` argument
        return tuple([(score, overall_scores[score]) for score in self.scores])

    def counts(self, predictions: dict, targets: dict) -> list[dict]:
        """Added: sed_eval's per-file counts of the same evaluation (in ``predictions`` order)."""
        return list(self._evaluated(predictions, targets).file_counts)

    @staticmethod
    def sed_eval_event_container(x: dict) -> list[dict]:
        # Reformat event list for sed_eval
        reference_events = []
        for filename, event_list in x.items():
            for event in event_list:
                reference_events.append(
                    {
                        # Convert from ms to seconds for sed_eval
                        "event_label": str(event["label"]),
                        "event_onset": event["start"] / 1000.0,
                        "event_offset": event["end"] / 1000.0,
                        "file": filename,
                    }
                )
        return sed_eval.meta_container(reference_events)


class SegmentBasedScore(SoundEventScore):
    """
    segment-based scores - the ground truth and system output are compared in a
    fixed time grid; sound events are marked as active or inactive in each segment;
    """

    score_class = sed_eval.SegmentBasedMetrics


class EventBasedScore(SoundEventScore):
    """
    event-based scores - the ground truth and system output are compared at
    event instance level;
    """

    score_class = sed_eval.EventBasedMetrics


available_scores = {
    # https://tut-arg.github.io/sed_eval/generated/sed_eval.sound_event.EventBasedMetrics.html
    "event_onset_200ms_fms": partial(
        EventBasedScore,
        name="event_onset_200ms_fms",
        # If first score will be used as the primary score for this metric
        scores=("f_measure", "precision", "recall"),
        params={"evaluate_onset": True, "evaluate_offset": False, "t_collar": 0.2},
    ),
    "segment_1s_er": partial(
        SegmentBasedScore,
        name="segment_1s_er",
        scores=("error_rate",),
        params={"time_resolution": 1.0},
        maximize=False,
    ),
}
