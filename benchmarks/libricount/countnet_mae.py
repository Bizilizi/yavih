# ruff: noqa: B905  -- the copied upstream code keeps its own style (zip without strict)
"""CountNet's evaluation of a speaker count: the mean absolute error, over all clips and per true count.

Copied from CountNet (https://github.com/faroit/CountNet @ ``ae15e1ac096862667a7bfdedf0b67a70a7543edd``, the
authors' repository of LibriCount and of the paper, MIT licence, notice below): ``eval.py`` ``mae`` and
``mae_by_count``, unchanged. Upstream, ``y`` is the true count of each clip (``len`` of its annotation json, equal
to the file name's prefix) and ``p`` the model's count (``predict.count``: the ``argmax`` of the 11 class scores
for the classification models); ``mae`` is printed as "Mean MAE" and ``mae_by_count`` as "MAE per Count". Not
copied: the Keras model loading, the STFT front end and the loop over ``test/*.wav`` (the predictions here are the
probe's argmax counts, ``eval.py``). Module scope imports numpy only.

MIT License

Copyright (c) 2017 Friedrich-Alexander University Erlangen-Nuremberg

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import numpy as np

# --------------------------------------------------------------------------- CountNet eval.py


def mae(y, p):
    return np.mean([abs(a - b) for a, b in zip(p, y)])


def mae_by_count(y, p):
    diffs = []
    for c in range(0, int(np.max(y)) + 1):
        ind = np.where(y == c)
        diff = mae(y[ind], np.round(p[ind]))
        diffs.append(diff)

    return diffs
