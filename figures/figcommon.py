"""
Shared authoring conventions for this repo's figures, on top of figstyle.

`figstyle.use(width_mm=180)` scales body type up by 2.1x so that an axis label
survives placement at full page width. That leaves very little canvas, and the QC
gate reports it honestly as overlap and clearance findings rather than letting a
crowded figure through. Everything here exists to buy that space back WITHOUT
shrinking type below the floor, which is the one fix the gate forbids:

    ANN         annotations at the 8 pt floor with a white halo, so text over a
                stroke or a grid line still reads (the T3a remedy)
    tick3       at most three tick labels per axis (the T2/density remedy)
    direct      label a line at its own end instead of spending a legend box on it
                (the T4 legend-over-data remedy)
    tighten     constrained-layout pads, so cross-panel gaps clear the type floor

Convention on the accent colour. figstyle reserves ACCENT for the key finding. A
DATA mark drawn in the accent has to clear greyscale separation against the other
data marks in the same panel, and is checked that way. A REFERENCE RULE drawn in
the accent -- a threshold line, a floor marker -- is a different visual role,
carried by orientation and dash rather than by hue, and is not counted as a series.
"""

from __future__ import annotations

import matplotlib as mpl
import numpy as np

import figstyle as F

#: Annotation style: at the F17 floor, with a white halo so it survives crossing a
#: stroke. Anything smaller fails F17; anything without the halo fails F27 T3a.
ANN = dict(fontsize=8.0, zorder=12,
           bbox=dict(facecolor="white", edgecolor="none", pad=1.4))

#: Legend style for the few places a legend is unavoidable.
LEG = dict(fontsize=8.0, frameon=False, handlelength=1.5, handletextpad=0.4,
           borderpad=0.2, labelspacing=0.3)


def tighten(w_pad: float = 0.10, h_pad: float = 0.05, wspace: float = 0.10) -> None:
    """Constrained-layout pads that clear the cross-panel gap floor at 180 mm."""
    mpl.rcParams.update({"figure.constrained_layout.w_pad": w_pad,
                         "figure.constrained_layout.h_pad": h_pad,
                         "figure.constrained_layout.wspace": wspace})


def tick3(ax, axis: str = "x", values=None, labels=None) -> None:
    """Three tick labels, chosen explicitly. Tick density is the usual F27 cause."""
    if values is None:
        lo, hi = (ax.get_xlim() if axis == "x" else ax.get_ylim())
        values = np.linspace(lo, hi, 3)
    # Dedupe: when a sweep has few levels the three requested positions can
    # coincide, and two tick labels drawn on the same coordinate is a guaranteed
    # T2 finding that looks like a density problem rather than a data problem.
    seen, vals = set(), []
    for v in values:
        k = round(float(v), 9)
        if k not in seen:
            seen.add(k)
            vals.append(float(v))
    labels = labels[:len(vals)] if labels else [f"{v:g}" for v in vals]
    (ax.set_xticks if axis == "x" else ax.set_yticks)(vals, labels)


def tick_inside(ax, axis: str = "y", nd: int = 1) -> None:
    """Three tick labels placed strictly INSIDE the current limits.

    A tick label sitting exactly on the top limit lands where the panel letter
    goes, which is the usual T7 collision. Keeping the top tick at 85% of the
    range fixes the cause; moving the letter would only move the collision.
    """
    lo, hi = (ax.get_xlim() if axis == "x" else ax.get_ylim())
    vals = [round(lo + f * (hi - lo), nd) for f in (0.12, 0.5, 0.85)]
    (ax.set_xticks if axis == "x" else ax.set_yticks)(
        vals, [f"{v:g}" for v in vals])


def direct(ax, x, y, text, colour, dx: float = 4, dy: float = 0, ha: str = "left",
           va: str = "center") -> None:
    """Label a series at its own end. Costs no legend box and cannot cover data."""
    ax.annotate(text, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va=va, color=colour, **ANN)


def panel_letter(ax, letter: str, pad: float = 6.0) -> None:
    """Placed through the layout engine, never with transAxes coordinates.

    The pad is 6 rather than 5 because the T7 floor at 180 mm is 13.5 pt and a
    long top y-tick label eats into it; rounding the tick labels is the other
    half of that fix.
    """
    ax.set_title(letter, loc="left", fontweight="bold", pad=pad)


def report(name: str, series_colours, extra: str = "") -> None:
    """The two checks figure_qc does not compute. Print them next to every figure.

    `series_colours` is either one flat list of line colours, or a list of
    per-panel lists. Greyscale separation is a WITHIN-PANEL property: two colours
    that never share an axes are never compared by a reader in greyscale either,
    and pooling every colour in the figure into one check invents failures. So a
    figure whose panels use different palettes should pass its panels separately.
    """
    groups = (series_colours if series_colours
              and isinstance(series_colours[0], (list, tuple))
              else [series_colours])
    all_ok = True
    for gi, group in enumerate(groups):
        ok, findings = F.greyscale_separation(list(group))
        all_ok &= ok
        tag = f" panel {chr(ord('a') + gi)}" if len(groups) > 1 else ""
        print(f"{name}  F22 greyscale separation{tag} ({len(group)} series): "
              f"{'PASS' if ok else 'FAIL'}" + (f"  {findings}" if findings else ""))
    c = F.contrast_ratio(F.ACCENT_TEXT)
    print(f"{name}  F23 accent TEXT contrast: {c:.2f}:1 "
          f"{'PASS' if c >= 4.5 else 'FAIL'}")
    if extra:
        print(f"{name}  {extra}")
