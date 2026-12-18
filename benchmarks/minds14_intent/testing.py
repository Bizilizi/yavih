"""``minds14_intent``'s own synthetic stand-in for ``yavih bench trial --synthetic``: the core ``clf`` fixture, re-cut
into the real folder's 60 ``<language>_f<k>`` folds and scored with this folder's ``eval.py`` scorer (one probe per
language and fold), so the per-language driver and the folder metrics run in every stage, not only in the
conformance stage.

``make_stand_in`` builds the core fixture with :func:`yavih.testing.make_synthetic_like` (the real folder's name,
scorer, stream and info keys over tiny generated wavs; it copies ``eval.py``) with at least ``ROWS_PER_FOLD`` rows per
fold, deals each class's rows round-robin over the 60 folds (so every language holds every class) and takes the real
folder's ``metrics`` block. The oracle and random test bridges are the core's. Module scope: stdlib and yavih core
(pyyaml through the core).
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
from pathlib import Path

import yaml

LANGUAGES = ("cs_cz", "de_de", "en_gb", "es_es", "fr_fr", "it_it", "ko_kr", "nl_nl", "pl_pl", "pt_pt", "ru_ru", "zh_cn")
FOLDS = [f"{lang}_f{k}" for lang in LANGUAGES for k in range(5)]
ROWS_PER_FOLD = 6


def make_stand_in(work, real, *, n_eval: int, n_train: int) -> Path:
    from yavih import testing
    from yavih.freeze import csv_bytes, gzip_bytes

    # one population of at least ROWS_PER_FOLD rows per fold, split into the 60 folds below
    n = max(n_eval + n_train, ROWS_PER_FOLD * len(FOLDS))
    folder = Path(testing.make_synthetic_like(work, real, n_eval=n // 2, n_train=n - n // 2))
    text = gzip.decompress((folder / "manifest.csv.gz").read_bytes()).decode("utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    header, body = rows[0], rows[1:]
    k, lab = header.index("split"), header.index("label")
    dealt = 0
    for cls in sorted({r[lab] for r in body}):  # each class dealt round-robin over the folds, continuing across classes
        for r in (r for r in body if r[lab] == cls):
            r[k] = FOLDS[dealt % len(FOLDS)]
            dealt += 1
    data = csv_bytes(header, body)
    (folder / "manifest.csv.gz").write_bytes(gzip_bytes(data))

    path = folder / "benchmark.yaml"
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    counts = {f: sum(1 for r in body if r[k] == f) for f in FOLDS}
    spec["manifest"]["sha256"] = hashlib.sha256(data).hexdigest()
    spec["splits"].update(train=[], eval=[], floor=[], folds=list(FOLDS), unused=[])
    spec["budget"]["clips"] = dict(counts)
    up = spec["manifest"].get("upstream") or {}
    if up.get("curation"):
        up["curation"]["per_split"] = {f: {"listed": c, "staged": c, "missing": 0} for f, c in counts.items()}
        up["curation"]["total_upstream"] = sum(counts.values()) + sum((up["curation"].get("excluded") or {}).values())
    real_metrics = dict(real.spec.raw["metrics"])
    real_metrics.pop("notes", None)
    spec["metrics"] = real_metrics
    path.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return folder
