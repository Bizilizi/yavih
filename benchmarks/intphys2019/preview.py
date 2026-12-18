"""``intphys2019``: the README figure kind of the folder's own (``python -m yavih.previews intphys2019``; never hashed).

``intphys2019_quadruplet``: the four movies of one quadruplet, in the order the figure lists them (best: each pair's
possible movie, then its impossible match), one column each with its label and pair, and two stills per movie: the
first frame and the last (8 tiles in all). Module scope: stdlib, yavih core.
"""

from __future__ import annotations

from yavih.previews import Component, _chip, _esc, _fmt_t

FIRST_S, LAST_S = 0.0, 99 / 15   # the first and the last of the 100 frames at 15 fps


def _fill(ctx) -> dict:
    cols, quads = [], set()
    for i in range(4):
        ex = ctx.extra(i)
        quads.add(ex["quadruplet"])
        possible = str(ex["possible"]) == "1"
        frames, pts = ctx.frames(i, [FIRST_S, LAST_S])
        tiles = "".join(f'<div class="frame"><img src="{ctx.data_uri(f, 400)}"><span class="ts">{_fmt_t(float(p))}</span></div>'
                        for f, p in zip(frames, pts, strict=True))
        lab = "possible" if possible else "impossible"
        cols.append(f'<div class="col"><div class="head"><span class="chip {"a" if possible else "b"}">{lab}</span>'
                    f'<span class="pair">pair {_esc(str(ex["pair"])[-1])} · movie {_esc(str(ex["movie"]))}</span></div>{tiles}</div>')
    (quad,) = quads
    block = {"O1": "object permanence", "O2": "shape constancy", "O3": "spatio-temporal continuity"}.get(quad[:2], quad[:2])
    return {"title": f"one quadruplet ({block}): first and last frame of its four movies",
            "chips": [_chip("video", "a"), _chip(quad), _chip("2 possible + 2 impossible")],
            "body": f'<div class="quad">{"".join(cols)}</div>'}


CSS = (".quad{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;padding:8px 0}"
       ".quad .col{display:flex;flex-direction:column;gap:10px}"
       ".quad .head{display:flex;align-items:center;gap:10px}.quad .pair{font-family:var(--mono);opacity:.75}"
       ".quad .frame{aspect-ratio:1/1}")
COMPONENTS = [Component("intphys2019_quadruplet", 1, (1600, 960), 4, "frames.html", _fill, css=CSS, options={})]
