"""``ucf101``'s own synthetic stand-in for ``yavih bench trial --synthetic``: the core ``clf`` fixture, re-cut into the
four group blocks of the real folder and scored with this folder's ``eval.py`` scorer (the three official splits), so
the three-split driver runs in every stage, not only in the conformance stage.

``make_stand_in`` builds the core fixture with :func:`yavih.testing.make_synthetic_like` (the real folder's name,
scorer, stream and info keys over tiny generated mp4s; it copies ``eval.py``), then deals each class's rows
round-robin to ``g01_07`` … ``g22_25`` (so every block holds every class) and takes the real folder's ``metrics``
block. The oracle and random test bridges are the core's. Module scope: stdlib and yavih core (pyyaml through the
core).
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
from pathlib import Path

import yaml

BLOCKS = ["g01_07", "g08_14", "g15_21", "g22_25"]


def make_stand_in(work, real, *, n_eval: int, n_train: int) -> Path:
    from yavih import testing
    from yavih.freeze import csv_bytes, gzip_bytes

    # one population of n_train + n_eval rows (at least two per block), split into the four blocks below
    folder = Path(testing.make_synthetic_like(work, real, n_eval=max(n_eval, 8), n_train=max(n_train, 8)))
    text = gzip.decompress((folder / "manifest.csv.gz").read_bytes()).decode("utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    header, body = rows[0], rows[1:]
    k, lab = header.index("split"), header.index("label")
    seen: dict[str, int] = {}
    for r in body:  # each class dealt round-robin over the blocks, so every block holds every class
        n = seen.get(r[lab], 0)
        r[k] = BLOCKS[n % len(BLOCKS)]
        seen[r[lab]] = n + 1
    data = csv_bytes(header, body)
    (folder / "manifest.csv.gz").write_bytes(gzip_bytes(data))

    path = folder / "benchmark.yaml"
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    counts = {b: sum(1 for r in body if r[k] == b) for b in BLOCKS}
    spec["manifest"]["sha256"] = hashlib.sha256(data).hexdigest()
    spec["splits"].update(train=[], eval=[], floor=[], folds=list(BLOCKS), unused=[])
    spec["budget"]["clips"] = dict(counts)
    up = spec["manifest"].get("upstream") or {}
    if up.get("curation"):
        up["curation"]["per_split"] = {b: {"listed": n, "staged": n, "missing": 0} for b, n in counts.items()}
        up["curation"]["total_upstream"] = sum(counts.values()) + sum((up["curation"].get("excluded") or {}).values())
    real_metrics = dict(real.spec.raw["metrics"])
    real_metrics.pop("notes", None)
    spec["metrics"] = real_metrics
    path.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return folder
