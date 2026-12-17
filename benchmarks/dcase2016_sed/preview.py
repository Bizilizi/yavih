"""``dcase2016_sed``: the README figure kind of the folder's own (``python -m yavih.previews dcase2016_sed``; never hashed).

``dcase2016_sed_events``: a 5 s excerpt of one mixture from ``start_s``: the annotated events as bands (overlapping
events on separate lanes), over the waveform and mel spectrogram on the same time axis. The ``intervals`` hook
reads a row's events (``onset:offset:label`` in seconds). Module scope: stdlib, numpy, yavih core.
"""

from __future__ import annotations

from typing import Any

from yavih.previews import MAX_SECONDS, Component, _chip, _esc, _fmt_t

WIDTH = 1500


def intervals(bench: Any, split: str, extra: dict) -> list[tuple[float, float, str]]:
    """``[(start_s, end_s, label)]`` of one row from its ``events`` cell."""
    cell = str((extra or {}).get("events") or "")
    return [(float(a), float(b), lab) for a, b, lab in (t.split(":") for t in filter(None, cell.split(";")))]


def _lanes(ivs: list[tuple[float, float, str]]) -> list[int]:
    ends: list[float] = []
    out = []
    for s, e, _ in ivs:
        lane = next((k for k, end in enumerate(ends) if end <= s), len(ends))
        if lane == len(ends):
            ends.append(e)
        else:
            ends[lane] = e
        out.append(lane)
    return out


def _fill(ctx) -> dict:
    secs = min(float(ctx.options["seconds"]), MAX_SECONDS)
    start = float(ctx.options["start_s"])
    y, rate = ctx.audio(0, start_s=start, seconds=secs)
    ivs = sorted(((max(s, start) - start, min(e, start + secs) - start, lab) for s, e, lab in ctx.intervals(0) if e > start and s < start + secs))
    lanes = _lanes(ivs)
    tones = ("", "b", "c")
    bands = []
    for k, ((s, e, lab), lane) in enumerate(zip(ivs, lanes, strict=True)):
        a, b = s / secs * 100, e / secs * 100
        bands.append(f'<div class="band {tones[k % 3]}" style="left:{a:.3f}%;width:{b - a:.3f}%;top:{lane * 34}px">'
                     f'<span class="lab">{_esc(lab)}</span></div>')
    ticks = "".join(f'<span class="{"first" if t == 0 else ("last" if t == int(secs) else "")}" style="left:{t / secs * 100:.3f}%">'
                    f'{_fmt_t(start + t)}</span>' for t in range(int(secs) + 1))
    names = list(dict.fromkeys(lab for _, _, lab in ivs))
    return {"title": ", ".join(names) or ctx.clip_id(0),
            "chips": [("a", "audio"), _chip(f"{len(ivs)} event(s) in {_fmt_t(secs)}"), _chip(f"from {_fmt_t(start)} of 2:00"), _chip(f"split {ctx.split}")],
            "body": (f'<div class="stack"><div class="spans lanes" style="height:{(max(lanes, default=0) + 1) * 34}px">{"".join(bands)}</div>'
                     f'<div class="sig">{ctx.wave_svg(y, WIDTH, 72)}<img class="spec" src="{ctx.mel_uri(y, rate, columns=WIDTH)}"></div></div>'
                     f'<div class="ticks">{ticks}</div>')}


CSS = ".spans.lanes{position:relative}.spans.lanes .band{position:absolute;height:30px}.strip{display:none}"
COMPONENTS = [Component("dcase2016_sed_events", 1, (1600, 520), 1, "av.html", _fill, css=CSS, options={"start_s": 0.0, "seconds": MAX_SECONDS})]
