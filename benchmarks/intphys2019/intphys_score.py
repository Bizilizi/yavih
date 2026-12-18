"""The official IntPhys 2019 error rates: the relative error rate L_R and the absolute error rate L_A.

Provenance (grounding rung 2: the benchmark authors' own scorer, not released on PyPI, copied):
    IntPhys 2019 challenge starting kit (CoML team, INRIA / ENS / EHESS / CNRS), ``score.py`` of
    https://download-intphys.cognitive-ml.fr/starting_kit.zip (the kit has no repository or version; the archive
    served in December 2026 has sha256 e37aaf7da006b7657ae03f06c9ada88b9ac3f3b79bc88c7782390fa6d4c58569; its
    ``score.py``, sha256 ca2c1a4006d6707f432e46ce6c464865499c1927c0eb6f9ce578c2ffa2b0b763, is dated 2018-11-09
    inside the zip; author: Mathieu Bernard). The site's news of 2020-01-27 says a relative error of 0.0 for null
    submissions was corrected to 0.5 "on the leaderboard and in the provided starting kit"; this ``score.py`` does
    not contain that correction: ``_score_relative`` counts a quadruplet whose summed plausibilities tie as correct
    (``if pos < imp``), copied as it is (``metrics.notes``, ``lr_tie_rate``).
    No licence is stated for the kit; the dataset is CC BY 4.0.
    - ``_score_relative`` and ``_score_absolute`` copied whole; the one change: ``sklearn.metrics.roc_auc_score`` is
      ``yavih.metrics.classification.roc_auc`` (equal to it, so the probe env needs no scikit-learn), called with
      its own argument order ``(scores, labels)``.
    - Not copied: ``score_per_block`` and ``score`` (they split the scenes by the words ``visible`` / ``occluded`` and
      the block name in the reference file's scene names; the dev archive's scenes are named ``O1/01`` .. ``O3/30``
      and carry no visibility, see ``make_manifest.py``), ``load_answer`` (its ``0 <= P <= 1`` assert belongs to the
      submission format, not to the metric), the html and file writers. The scorer calls the two functions once per
      block over that block's complete quadruplets, which is ``score``'s ``all`` entry of each block.
Module scope: stdlib, numpy, yavih core.
"""

from __future__ import annotations

import numpy as np

from yavih.metrics.classification import roc_auc as roc_auc_score

__all__ = ["_score_relative", "_score_absolute"]


# ----------------------------------------------------------------------------- copied: score.py (starting kit)
# IntPhys 2019 starting kit, score.py (author: Mathieu Bernard <mathieu.a.bernard@inria.fr>), from
# https://download-intphys.cognitive-ml.fr/starting_kit.zip (sha256 e37aaf7d...). Copied whole; roc_auc_score is
# yavih's numpy equivalent of sklearn's (imported under the same name above, arguments (scores, labels) where
# sklearn takes (labels, scores)). Nothing else changed.


def _score_relative(submitted, reference):
    """Computes the relative error rate

    Equation 1 of https://arxiv.org/pdf/1803.07616.pdf

    """
    N = len(submitted)
    score = 0

    for scene in reference.keys():
        sub, ref = submitted[scene], reference[scene]
        pos, imp = 0, 0
        for k in ('1', '2', '3', '4'):
            if ref[k] == 1:  # possible movie
                pos += sub[k]
            else:  # impossible movie
                imp += sub[k]

        if pos < imp:  # increment the relative error score
            score += 1

    # cast to float in case we are running python2
    return float(score) / float(N)


def _score_absolute(submitted, reference):
    """Computes the absolute error rate

    Equation 2 of https://arxiv.org/pdf/1803.07616.pdf

    """
    y_true = np.asarray([
        y for k, v in sorted(reference.items())
        for _, y in sorted(v.items())], dtype=np.float32)

    y_score = np.asarray([
        y for k, v in sorted(submitted.items())
        for _, y in sorted(v.items())], dtype=np.float32)

    return 1.0 - roc_auc_score(y_score, y_true)
