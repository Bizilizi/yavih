"""``dcase2016_sed``: the folder's own scorer and metrics (sound event detection, HEAR 2021's ``dcase2016_task2``).

The scorer is ``sed.py`` (next to this file): HEAR 2021's readout and scoring of its ``dcase2016_task2`` task. The
readout is HEAR's frame-wise MLP over the bridge's per-timestamp audio embeddings, with HEAR's grid, early stopping
and event decoding (``hear_predictions.py``, from hear-eval-kit). The scores are HEAR's ``event_onset_200ms_fms``
(headline) and ``segment_1s_er`` (``hear_score.py``, from hear-eval-kit), computed by sed_eval (``sed_eval_metrics.py``,
copied because sed_eval ships no wheel). The split and the events come from ``hear_split.py`` (from hear-preprocess).
Sources: https://github.com/hearbenchmark/hear-eval-kit @ ``855964977238e89dfc76394aa11c37010edb6f20`` and
https://github.com/hearbenchmark/hear-preprocess @ ``610d864b2c0f7064eaeced98ee8992d3914d58f1`` (Apache-2.0),
https://github.com/TUT-ARG/sed_eval @ ``0cb1b6d11ceec4fe500cc9b31079c9d8666ed6eb`` (MIT).
Module scope: stdlib, numpy, yavih core.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path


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


sed = _sibling("sed.py")
PROTOCOL_KEYS = frozenset(sed.PROTOCOL)
SCORER = sed.make_scorer("dcase2016_sed", module=__name__)
METRICS = sed.make_metrics("dcase2016_sed")

__all__ = ["SCORER", "METRICS", "PROTOCOL_KEYS", "sed"]
