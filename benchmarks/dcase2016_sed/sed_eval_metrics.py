# ruff: noqa: N806, E741, UP008, UP004, B008, B023, B905  -- the copied upstream code keeps its own names (Nref, Nsys, I) and style
"""The two sed_eval scorers HEAR 2021 calls for this task, copied without dcase_util.

HEAR scores ``dcase2016_task2`` with sed_eval (``heareval/score.py``, see ``hear_score.py``):
``EventBasedMetrics(evaluate_onset=True, evaluate_offset=False, t_collar=0.2)`` for the primary score and
``SegmentBasedMetrics(time_resolution=1.0)`` for the secondary one. sed_eval 0.2.1 (the release HEAR installs) is on
PyPI as a source distribution only and imports ``dcase_util`` (0.2.x, also source only, which imports librosa,
matplotlib and python-magic at module scope), so it is copied here instead of imported.

Source: sed_eval, Toni Heittola, Annamaria Mesaros, Tuomas Virtanen (Tampere University of Technology),
https://github.com/TUT-ARG/sed_eval @ ``0cb1b6d11ceec4fe500cc9b31079c9d8666ed6eb``, MIT licence (notice below). Copied:

* ``sed_eval/metric.py``: ``precision``, ``recall``, ``f_measure``, ``substitution_rate``, ``deletion_rate``,
  ``insertion_rate``, ``error_rate``; unchanged.
* ``sed_eval/util/event_matching.py``: ``bipartite_match`` (itself from mir_eval); unchanged.
* ``sed_eval/util/event_roll.py``: ``event_list_to_event_roll``, ``pad_event_roll``, ``match_event_roll_lengths``.
  Change: the event list is a plain list (the ``MetaDataContainer`` branch is the list branch).
* ``sed_eval/sound_event.py``: ``SoundEventMetrics.__init__``, ``SegmentBasedMetrics.__init__``/``evaluate``/
  ``overall_f_measure``/``overall_error_rate``, ``EventBasedMetrics.__init__``/``evaluate``/``validate_onset``/
  ``validate_offset``/``overall_f_measure``/``overall_error_rate`` and ``results_overall_metrics``. Changes:
  ``dcase_util.containers.MetaDataContainer`` replaced by a list of dicts normalised as ``MetaDataItem`` does
  (:func:`meta_item`: ``file`` → ``filename``, ``event_onset``/``event_offset`` → ``onset``/``offset`` as floats, the
  label stripped, ``""``/``"none"`` → ``None``) and its ``unique_files``/``max_offset``/``filter`` by the helpers
  below; ``EventBasedMetrics`` keeps the default ``event_matching_type='optimal'`` path only (HEAR never passes
  another), and its onset and offset hit matrices are filled with numpy (the same float64 comparisons
  ``math.fabs(a - b) <= c`` element by element); the class-wise counts and the reports are not copied (HEAR reads the
  overall metrics only); ``results_overall_metrics`` returns the ``f_measure`` and ``error_rate`` blocks (HEAR's
  ``ChainMap`` reads ``f_measure``, ``precision``, ``recall`` and ``error_rate`` from them; ``accuracy`` is not
  computed). Added: every ``evaluate`` appends the file's counts to ``self.file_counts`` (the clip bootstrap of the
  folder's interval resamples them).

Module scope: standard library and numpy.

The MIT License (MIT)

Copyright (c) 2016 Tampere University of Technology

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

from __future__ import annotations

import math

import numpy

__all__ = ["meta_item", "meta_container", "filter_filename", "EventBasedMetrics", "SegmentBasedMetrics", "bipartite_match",
           "precision", "recall", "f_measure", "error_rate"]


# --------------------------------------------------------------------------- dcase_util MetaDataItem / MetaDataContainer
# What sed_eval and HEAR use of dcase_util.containers.metadata (dcase_util @ a2694b0b9ad4592c9c27c935fb92b0e5751b8ab4):
# the MetaDataItem field normalisation, MetaDataContainer.unique_files / max_offset / filter(filename=).


def _is_float(value) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def meta_item(d: dict) -> dict:
    """``MetaDataItem(d)``: the compatibility field names and types of its constructor."""
    item = dict(d)
    if 'file' in item and 'filename' not in item:
        item['filename'] = item['file']
    if 'event_onset' in item and 'onset' not in item:
        item['onset'] = item['event_onset']
    if 'event_offset' in item and 'offset' not in item:
        item['offset'] = item['event_offset']
    if 'onset' in item:
        item['onset'] = float(item['onset']) if _is_float(item['onset']) else None
    if 'offset' in item:
        item['offset'] = float(item['offset']) if _is_float(item['offset']) else None
    if 'event_label' in item and isinstance(item['event_label'], str):
        item['event_label'] = item['event_label'].strip()
        if item['event_label'].lower() == 'none' or item['event_label'] == '':
            item['event_label'] = None
    return item


def meta_container(items) -> list[dict]:
    """``MetaDataContainer(items)``: every item a :func:`meta_item`."""
    return [meta_item(i) for i in items]


def filter_filename(container: list[dict], filename: str) -> list[dict]:
    """``MetaDataContainer.filter(filename=...)``: the items of one file, in container order."""
    return [i for i in container if i.get('filename') == filename]


def _unique_files(container: list[dict]) -> list:
    return sorted({i['filename'] for i in container if 'filename' in i})


def _max_offset(container: list[dict]) -> float:
    """``MetaDataContainer.max_offset``."""
    max_offset = 0
    for item in container:
        if 'offset' in item and item['offset'] > max_offset:
            max_offset = item['offset']
    return max_offset


# --------------------------------------------------------------------------- sed_eval/metric.py


def precision(Ntp, Nsys, eps=numpy.spacing(1)):
    if Nsys == 0:
        return numpy.nan
    else:
        return float(Ntp / float(Nsys))


def recall(Ntp, Nref, eps=numpy.spacing(1)):
    if Nref == 0:
        return numpy.nan
    else:
        return float(Ntp / float(Nref))


def f_measure(precision, recall, beta=1.0):
    if precision == 0 and recall == 0:
        return 0.0
    return float((1 + beta**2)*precision*recall/((beta**2)*precision + recall))


def substitution_rate(Nref, Nsubstitutions, eps=numpy.spacing(1)):
    return float(Nsubstitutions / (Nref + eps))


def deletion_rate(Nref, Ndeletions, eps=numpy.spacing(1)):
    return float(Ndeletions / (Nref + eps))


def insertion_rate(Nref, Ninsertions, eps=numpy.spacing(1)):
    return float(Ninsertions / (Nref + eps))


def error_rate(substitution_rate_value=0.0, deletion_rate_value=0.0, insertion_rate_value=0.0):
    return float(substitution_rate_value + deletion_rate_value + insertion_rate_value)


# --------------------------------------------------------------------------- sed_eval/util/event_matching.py


def bipartite_match(graph):
    """
    Find maximum cardinality matching of a bipartite graph (U,V,E).
    Function is borrowed from mir_eval toolbox (https://github.com/craffel/mir_eval).
    The input format is a dictionary mapping members of U to a list of their neighbors in V.
    The output is a dict M mapping members of V to their matches in U.
    """
    # Implementation is after _bipartite_match function in mir_eval toolbox:
    # Colin Raffel, Brian McFee, Eric J. Humphrey, Justin Salamon, Oriol Nieto, Dawen Liang,
    # and Daniel P. W. Ellis, "mir_eval: A Transparent Implementation of Common MIR Metrics",
    # Proceedings of the 15th International Conference on Music Information Retrieval, 2014.
    #
    # Function is originally adapted from:
    #
    # Hopcroft-Karp bipartite max-cardinality matching and max independent set
    # David Eppstein, UC Irvine, 27 Apr 2002

    # initialize greedy matching (redundant, but faster than full search)
    matching = {}
    for u in graph:
        for v in graph[u]:
            if v not in matching:
                matching[v] = u
                break

    while True:
        # structure residual graph into layers
        # pred[u] gives the neighbor in the previous layer for u in U
        # preds[v] gives a list of neighbors in the previous layer for v in V
        # unmatched gives a list of unmatched vertices in final layer of V,
        # and is also used as a flag value for pred[u] when u is in the first
        # layer
        preds = {}
        unmatched = []
        pred = dict([(u, unmatched) for u in graph])
        for v in matching:
            del pred[matching[v]]
        layer = list(pred)

        # repeatedly extend layering structure by another pair of layers
        while layer and not unmatched:
            new_layer = {}
            for u in layer:
                for v in graph[u]:
                    if v not in preds:
                        new_layer.setdefault(v, []).append(u)
            layer = []
            for v in new_layer:
                preds[v] = new_layer[v]
                if v in matching:
                    layer.append(matching[v])
                    pred[matching[v]] = v
                else:
                    unmatched.append(v)

        # did we finish layering without finding any alternating paths?
        if not unmatched:
            unlayered = {}
            for u in graph:
                for v in graph[u]:
                    if v not in preds:
                        unlayered[v] = None
            return matching

        def recurse(v):
            """Recursively search backward through layers to find alternating
            paths.  recursion returns true if found path, false otherwise
            """
            if v in preds:
                L = preds[v]
                del preds[v]
                for u in L:
                    if u in pred:
                        pu = pred[u]
                        del pred[u]
                        if pu is unmatched or recurse(pu):
                            matching[v] = u
                            return True
            return False

        for v in unmatched:
            recurse(v)


# --------------------------------------------------------------------------- sed_eval/util/event_roll.py


def event_list_to_event_roll(source_event_list, event_label_list=None, time_resolution=0.01):
    """Convert event list into event roll, binary activity matrix"""
    max_offset_value = _max_event_offset(source_event_list)
    if event_label_list is None:
        event_label_list = sorted({e['event_label'] for e in source_event_list})

    # Initialize event roll
    event_roll = numpy.zeros((int(math.ceil(max_offset_value * 1 / time_resolution)), len(event_label_list)))

    # Fill-in event_roll
    for event in source_event_list:
        pos = event_label_list.index(event['event_label'])

        if 'event_onset' in event and 'event_offset' in event:
            event_onset = event['event_onset']
            event_offset = event['event_offset']

        elif 'onset' in event and 'offset' in event:
            event_onset = event['onset']
            event_offset = event['offset']

        onset = int(math.floor(event_onset * 1 / float(time_resolution)))
        offset = int(math.ceil(event_offset * 1 / float(time_resolution)))

        event_roll[onset:offset, pos] = 1

    return event_roll


def _max_event_offset(event_list):
    """``sed_eval/util/event_list.py`` ``max_event_offset`` (a container takes ``max_offset``, which reads ``offset``)."""
    return _max_offset(event_list)


def pad_event_roll(event_roll, length):
    """Pad event roll's length to given length"""
    if length > event_roll.shape[0]:
        padding = numpy.zeros((length-event_roll.shape[0], event_roll.shape[1]))
        event_roll = numpy.vstack((event_roll, padding))

    return event_roll


def match_event_roll_lengths(event_roll_a, event_roll_b, length=None):
    """Fix the length of two event rolls"""
    # Fix durations of both event_rolls to be equal
    if length is None:
        length = max(event_roll_b.shape[0], event_roll_a.shape[0])

    else:
        length = int(length)

    if length < event_roll_a.shape[0]:
        event_roll_a = event_roll_a[0:length, :]

    else:
        event_roll_a = pad_event_roll(
            event_roll=event_roll_a,
            length=length
        )

    if length < event_roll_b.shape[0]:
        event_roll_b = event_roll_b[0:length, :]

    else:
        event_roll_b = pad_event_roll(
            event_roll=event_roll_b,
            length=length
        )

    return event_roll_a, event_roll_b


# --------------------------------------------------------------------------- sed_eval/sound_event.py


def _valid_events(container):
    """The "Evaluate only valid events" filter of both ``evaluate`` methods."""
    valid = []
    for item in container:
        if 'event_onset' in item and 'event_offset' in item and 'event_label' in item:
            valid.append(item)

        elif 'onset' in item and 'offset' in item and 'event_label' in item:
            valid.append(item)
    return valid


class SoundEventMetrics(object):
    """Base class for sound event detection metrics."""

    def __init__(self, empty_system_output_handling=None):
        self.event_label_list = []
        self.empty_system_output_handling = empty_system_output_handling

    def overall_f_measure(self):
        return {}

    def overall_error_rate(self):
        return {}

    def results_overall_metrics(self):
        """Overall metrics (change: without the ``accuracy`` block, which HEAR does not read)."""
        return {
            'f_measure': self.overall_f_measure(),
            'error_rate': self.overall_error_rate(),
        }


class SegmentBasedMetrics(SoundEventMetrics):
    def __init__(self,
                 event_label_list,
                 time_resolution=1.0):
        SoundEventMetrics.__init__(self)

        if isinstance(event_label_list, numpy.ndarray) and len(event_label_list.shape) == 1:
            # We have numpy array, convert it to list
            event_label_list = event_label_list.tolist()

        if not isinstance(event_label_list, list):
            raise ValueError(
                "event_label_list needs to be list or numpy.array"
            )

        if not isinstance(time_resolution, float) or time_resolution <= 0.0:
            raise ValueError(
                "time_resolution needs to be float > 0"
            )

        self.event_label_list = event_label_list
        self.evaluated_length_seconds = 0.0
        self.evaluated_files = 0

        self.time_resolution = time_resolution

        self.overall = {
            'Ntp': 0.0,
            'Ntn': 0.0,
            'Nfp': 0.0,
            'Nfn': 0.0,
            'Nref': 0.0,
            'Nsys': 0.0,
            'ER': 0.0,
            'S': 0.0,
            'D': 0.0,
            'I': 0.0,
        }
        self.file_counts = []

    def evaluate(self, reference_event_list, estimated_event_list, evaluated_length_seconds=None):
        """Evaluate file pair (reference and estimated)"""
        reference_event_list = meta_container(reference_event_list)
        estimated_event_list = meta_container(estimated_event_list)

        # Check that input event list have event only from one file
        reference_files = _unique_files(reference_event_list)
        if len(reference_files) > 1:
            raise ValueError(
                "reference_event_list contains events from multiple files. Evaluate only file by file."
            )

        estimated_files = _unique_files(estimated_event_list)
        if len(estimated_files) > 1:
            raise ValueError(
                "estimated_event_list contains events from multiple files. Evaluate only file by file."
            )

        # Evaluate only valid events
        reference_event_list = _valid_events(reference_event_list)
        estimated_event_list = _valid_events(estimated_event_list)

        # Convert event list into frame-based representation
        reference_event_roll = event_list_to_event_roll(
            source_event_list=reference_event_list,
            event_label_list=self.event_label_list,
            time_resolution=self.time_resolution
        )

        estimated_event_roll = event_list_to_event_roll(
            source_event_list=estimated_event_list,
            event_label_list=self.event_label_list,
            time_resolution=self.time_resolution
        )

        if evaluated_length_seconds is None:
            evaluated_length_seconds = max(_max_offset(reference_event_list), _max_offset(estimated_event_list))
            evaluated_length_segments = int(math.ceil(evaluated_length_seconds * 1 / float(self.time_resolution)))

        else:
            evaluated_length_segments = int(math.ceil(evaluated_length_seconds * 1 / float(self.time_resolution)))

        self.evaluated_length_seconds += evaluated_length_seconds
        self.evaluated_files += 1

        reference_event_roll, estimated_event_roll = match_event_roll_lengths(
            reference_event_roll,
            estimated_event_roll,
            evaluated_length_segments
        )

        counts = {k: 0.0 for k in ('Nref', 'Nsys', 'S', 'D', 'I')}
        # Compute segment-based overall metrics
        for segment_id in range(0, reference_event_roll.shape[0]):
            annotated_segment = reference_event_roll[segment_id, :]
            system_segment = estimated_event_roll[segment_id, :]

            Ntp = sum(system_segment + annotated_segment > 1)
            Ntn = sum(system_segment + annotated_segment == 0)
            Nfp = sum(system_segment - annotated_segment > 0)
            Nfn = sum(annotated_segment - system_segment > 0)

            Nref = sum(annotated_segment)
            Nsys = sum(system_segment)

            S = min(Nref, Nsys) - Ntp
            D = max(0, Nref - Nsys)
            I = max(0, Nsys - Nref)

            self.overall['Ntp'] += Ntp
            self.overall['Ntn'] += Ntn
            self.overall['Nfp'] += Nfp
            self.overall['Nfn'] += Nfn
            self.overall['Nref'] += Nref
            self.overall['Nsys'] += Nsys
            self.overall['S'] += S
            self.overall['D'] += D
            self.overall['I'] += I
            for k, v in (('Nref', Nref), ('Nsys', Nsys), ('S', S), ('D', D), ('I', I)):
                counts[k] += v

        self.file_counts.append(counts)
        return self

    def overall_f_measure(self):
        """Overall f-measure metrics (f_measure, precision, and recall)"""
        if self.overall['Nsys'] == 0 and self.empty_system_output_handling == 'zero_score':
            precision_ = 0

        else:
            precision_ = precision(
                Ntp=self.overall['Ntp'],
                Nsys=self.overall['Nsys']
            )

        recall_ = recall(
            Ntp=self.overall['Ntp'],
            Nref=self.overall['Nref']
        )

        f_measure_ = f_measure(
            precision=precision_,
            recall=recall_
        )

        return {
            'f_measure': f_measure_,
            'precision': precision_,
            'recall': recall_
        }

    def overall_error_rate(self):
        """Overall error rate metrics (error_rate, substitution_rate, deletion_rate, and insertion_rate)"""
        substitution_rate_ = substitution_rate(
            Nref=self.overall['Nref'],
            Nsubstitutions=self.overall['S']
        )

        deletion_rate_ = deletion_rate(
            Nref=self.overall['Nref'],
            Ndeletions=self.overall['D']
        )

        insertion_rate_ = insertion_rate(
            Nref=self.overall['Nref'],
            Ninsertions=self.overall['I']
        )

        error_rate_ = error_rate(
            substitution_rate_value=substitution_rate_,
            deletion_rate_value=deletion_rate_,
            insertion_rate_value=insertion_rate_
        )

        return {
            'error_rate': error_rate_,
            'substitution_rate': substitution_rate_,
            'deletion_rate': deletion_rate_,
            'insertion_rate': insertion_rate_
        }


class EventBasedMetrics(SoundEventMetrics):
    def __init__(self,
                 event_label_list,
                 evaluate_onset=True,
                 evaluate_offset=True,
                 t_collar=0.200,
                 percentage_of_length=0.5,
                 event_matching_type='optimal',
                 **kwargs):
        SoundEventMetrics.__init__(self, **kwargs)

        if isinstance(event_label_list, numpy.ndarray) and len(event_label_list.shape) == 1:
            # We have numpy array, convert it to list
            event_label_list = event_label_list.tolist()

        if not isinstance(event_label_list, list):
            raise ValueError(
                "event_label_list needs to be list or numpy.array"
            )

        if not isinstance(t_collar, float) or t_collar <= 0.0:
            raise ValueError(
                "t_collar needs to be float > 0"
            )

        if not isinstance(percentage_of_length, float) or percentage_of_length < 0.0 or percentage_of_length > 1.0:
            raise ValueError(
                "t_collar percentage_of_length to be float in [0, 1]"
            )

        if event_matching_type != 'optimal':
            raise ValueError("only the default event_matching_type 'optimal' is copied (HEAR uses it)")

        self.event_label_list = event_label_list
        self.evaluated_length = 0.0
        self.evaluated_files = 0
        if not evaluate_onset and not evaluate_offset:
            raise ValueError("Both evaluate_onset and evaluate_offset cannot be set to False")

        self.evaluate_onset = evaluate_onset
        self.evaluate_offset = evaluate_offset

        self.t_collar = t_collar
        self.percentage_of_length = percentage_of_length
        self.event_matching_type = event_matching_type
        self.overall = {
            'Nref': 0.0,
            'Nsys': 0.0,
            'Nsubs': 0.0,
            'Ntp': 0.0,
            'Nfp': 0.0,
            'Nfn': 0.0,
        }
        self.file_counts = []

    def _onset_hit_matrix(self, reference_event_list, estimated_event_list):
        """``validate_onset`` for every (reference, estimated) pair, as numpy (same field rule, same comparison)."""
        key = _time_key(reference_event_list, estimated_event_list, 'onset')
        ref = numpy.array([e[key] for e in reference_event_list], dtype=float)
        est = numpy.array([e[key] for e in estimated_event_list], dtype=float)
        return numpy.abs(ref[:, None] - est[None, :]) <= self.t_collar

    def _offset_hit_matrix(self, reference_event_list, estimated_event_list):
        """``validate_offset`` for every (reference, estimated) pair, as numpy."""
        on = _time_key(reference_event_list, estimated_event_list, 'onset')
        off = _time_key(reference_event_list, estimated_event_list, 'offset')
        ref_on = numpy.array([e[on] for e in reference_event_list], dtype=float)
        ref_off = numpy.array([e[off] for e in reference_event_list], dtype=float)
        est_off = numpy.array([e[off] for e in estimated_event_list], dtype=float)
        annotated_length = ref_off - ref_on
        tol = numpy.maximum(self.t_collar, self.percentage_of_length * annotated_length)
        return numpy.abs(ref_off[:, None] - est_off[None, :]) <= tol[:, None]

    def evaluate(self, reference_event_list, estimated_event_list):
        """Evaluate file pair (reference and estimated)"""
        reference_event_list = meta_container(reference_event_list)
        estimated_event_list = meta_container(estimated_event_list)

        # Check that input event list have event only from one file
        reference_files = _unique_files(reference_event_list)
        if len(reference_files) > 1:
            raise ValueError(
                "reference_event_list contains events from multiple files. Evaluate only file by file."
            )

        estimated_files = _unique_files(estimated_event_list)
        if len(estimated_files) > 1:
            raise ValueError(
                "estimated_event_list contains events from multiple files. Evaluate only file by file."
            )

        # Evaluate only valid events
        reference_event_list = _valid_events(reference_event_list)
        estimated_event_list = _valid_events(estimated_event_list)

        self.evaluated_length += _max_offset(reference_event_list)
        self.evaluated_files += 1

        # Overall metrics

        # Total number of detected and reference events
        Nsys = len(estimated_event_list)
        Nref = len(reference_event_list)

        # event_matching_type == 'optimal'
        ref_labels = [e['event_label'] for e in reference_event_list]
        est_labels = [e['event_label'] for e in estimated_event_list]
        label_hit_matrix = numpy.zeros((len(reference_event_list), len(estimated_event_list)), dtype=bool)
        for j in range(0, len(reference_event_list)):
            for i in range(0, len(estimated_event_list)):
                label_hit_matrix[j, i] = ref_labels[j] == est_labels[i]

        hit_matrix = label_hit_matrix
        if self.evaluate_onset and Nref and Nsys:
            onset_hit_matrix = self._onset_hit_matrix(reference_event_list, estimated_event_list)
            hit_matrix *= onset_hit_matrix

        if self.evaluate_offset and Nref and Nsys:
            offset_hit_matrix = self._offset_hit_matrix(reference_event_list, estimated_event_list)
            hit_matrix *= offset_hit_matrix

        hits = numpy.where(hit_matrix)
        G = {}
        for ref_i, est_i in zip(*hits):
            if est_i not in G:
                G[est_i] = []

            G[est_i].append(ref_i)

        matching = sorted(bipartite_match(G).items())

        ref_correct = numpy.zeros(Nref, dtype=bool)
        sys_correct = numpy.zeros(Nsys, dtype=bool)
        for item in matching:
            ref_correct[item[0]] = True
            sys_correct[item[1]] = True

        Ntp = len(matching)
        # Substitutions
        Nsubs = 0

        ref_leftover = numpy.nonzero(numpy.logical_not(ref_correct))[0]
        sys_leftover = numpy.nonzero(numpy.logical_not(sys_correct))[0]
        sys_counted = numpy.zeros(Nsys, dtype=bool)
        for j in ref_leftover:
            for i in sys_leftover:
                if not sys_counted[i]:
                    if self.evaluate_onset:
                        onset_condition = self.validate_onset(
                            reference_event=reference_event_list[j],
                            estimated_event=estimated_event_list[i],
                            t_collar=self.t_collar
                        )

                    else:
                        onset_condition = True

                    if self.evaluate_offset:
                        offset_condition = self.validate_offset(
                            reference_event=reference_event_list[j],
                            estimated_event=estimated_event_list[i],
                            t_collar=self.t_collar,
                            percentage_of_length=self.percentage_of_length
                        )

                    else:
                        offset_condition = True

                    if onset_condition and offset_condition:
                        sys_counted[i] = True
                        Nsubs += 1
                        break

        Nfp = Nsys - Ntp - Nsubs
        Nfn = Nref - Ntp - Nsubs

        self.overall['Nref'] += Nref
        self.overall['Nsys'] += Nsys
        self.overall['Ntp'] += Ntp
        self.overall['Nsubs'] += Nsubs
        self.overall['Nfp'] += Nfp
        self.overall['Nfn'] += Nfn
        self.file_counts.append({'Nref': float(Nref), 'Nsys': float(Nsys), 'Ntp': float(Ntp), 'Nsubs': float(Nsubs)})

        return self

    @staticmethod
    def validate_onset(reference_event, estimated_event, t_collar=0.200):
        """Validate estimated event based on event onset"""
        # Detect field naming style used and validate onset
        if 'event_onset' in reference_event and 'event_onset' in estimated_event:
            return math.fabs(reference_event['event_onset'] - estimated_event['event_onset']) <= t_collar

        elif 'onset' in reference_event and 'onset' in estimated_event:
            return math.fabs(reference_event['onset'] - estimated_event['onset']) <= t_collar

    @staticmethod
    def validate_offset(reference_event, estimated_event, t_collar=0.200, percentage_of_length=0.5):
        """Validate estimated event based on event offset"""
        # Detect field naming style used and validate onset
        if 'event_offset' in reference_event and 'event_offset' in estimated_event:
            annotated_length = reference_event['event_offset'] - reference_event['event_onset']

            return math.fabs(reference_event['event_offset'] - estimated_event['event_offset']) <= max(t_collar, percentage_of_length * annotated_length)

        elif 'offset' in reference_event and 'offset' in estimated_event:
            annotated_length = reference_event['offset'] - reference_event['onset']

            return math.fabs(reference_event['offset'] - estimated_event['offset']) <= max(t_collar, percentage_of_length * annotated_length)

    # Metrics
    def overall_f_measure(self):
        """Overall f-measure metrics (f_measure, precision, and recall)"""
        if self.overall['Nsys'] == 0 and self.empty_system_output_handling == 'zero_score':
            precision_ = 0

        else:
            precision_ = precision(
                Ntp=self.overall['Ntp'],
                Nsys=self.overall['Nsys']
            )

        recall_ = recall(
            Ntp=self.overall['Ntp'],
            Nref=self.overall['Nref']
        )

        f_measure_ = f_measure(
            precision=precision_,
            recall=recall_
        )

        return {
            'f_measure': f_measure_,
            'precision': precision_,
            'recall': recall_
        }

    def overall_error_rate(self):
        """Overall error rate metrics (error_rate, substitution_rate, deletion_rate, and insertion_rate)"""
        substitution_rate_ = substitution_rate(
            Nref=self.overall['Nref'],
            Nsubstitutions=self.overall['Nsubs']
        )

        deletion_rate_ = deletion_rate(
            Nref=self.overall['Nref'],
            Ndeletions=self.overall['Nfn']
        )

        insertion_rate_ = insertion_rate(
            Nref=self.overall['Nref'],
            Ninsertions=self.overall['Nfp']
        )

        error_rate_ = error_rate(
            substitution_rate_value=substitution_rate_,
            deletion_rate_value=deletion_rate_,
            insertion_rate_value=insertion_rate_
        )

        return {
            'error_rate': error_rate_,
            'substitution_rate': substitution_rate_,
            'deletion_rate': deletion_rate_,
            'insertion_rate': insertion_rate_
        }


def _time_key(reference_event_list, estimated_event_list, which):
    """The field naming style ``validate_onset`` / ``validate_offset`` detect: ``event_<which>`` when both events
    carry it, else ``<which>`` (every :func:`meta_item` carries the latter)."""
    if all(f'event_{which}' in e for e in reference_event_list) and all(f'event_{which}' in e for e in estimated_event_list):
        return f'event_{which}'
    return which
