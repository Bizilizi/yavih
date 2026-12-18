"""``intphys2019``: the folder's own training-free violation-of-expectation scorer and its metrics.

The scorer is ``surprise.py`` (next to this file): per movie the bridge returns its surprise ``[C, W]`` (context
settings x sliding windows); the scorer compares the matched possible and impossible movies of each quadruplet as
V-JEPA's intuitive-physics evaluation does (``vjepa_metrics.py``, copied from
https://github.com/facebookresearch/jepa-intuitive-physics @ 302a2e8) and computes the official relative and absolute
error rates (``intphys_score.py``, copied from the IntPhys 2019 starting kit's ``score.py``). Headline ``rel_acc``:
V-JEPA's "Relative Accuracy (avg)", per block the best of its rows, mean over O1, O2, O3; chance 0.5. No protocol
keys. Module scope: stdlib, numpy, yavih core.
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


surprise = _sibling("surprise.py")
SCORER = surprise.make_scorer(Path(__file__).resolve().parent.name, module=__name__)
METRICS = surprise.make_metrics(SCORER.name)
PROTOCOL_KEYS = surprise.PROTOCOL_KEYS

__all__ = ["SCORER", "METRICS", "PROTOCOL_KEYS", "surprise"]
