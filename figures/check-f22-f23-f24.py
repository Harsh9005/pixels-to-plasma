"""
The three checks `figure_qc.py` does not compute, measured across the whole suite.

F22 greyscale separation, F23 WCAG text contrast and F24 size variation are not in
the QC harness, so a figure can clear every gate it runs and still collapse to one
shade on a photocopier or arrive with one panel's type half the size of another's.
Each figure script prints its own F22/F23 as it renders; this script is the suite-
level view, and it MEASURES rather than declares:

  * F22 walks the palette actually defined in figstyle and reports the luminance of
    every colour and the delta for every pair a figure could draw together.
  * F23 reports the WCAG ratio on white for each colour that carries text, which is
    the measurement that forced ACCENT_TEXT to exist.
  * F24 renders all five figures and reads the PLACED point size of every text
    artist out of the rendered objects, grouped by role. The spread is taken within
    a role across the suite -- a tick label against a tick label -- because an
    annotation and a panel letter are supposed to differ.

    /usr/local/bin/python3 figures/check-f22-f23-f24.py
"""

from __future__ import annotations

import io
import itertools
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as F              # noqa: E402

FIGS = ["fig1-percolation", "fig2-validation", "fig3-probes",
        "fig4-saliency", "fig5-limits"]

# The colour sets each figure declares as line/marker series, panel by panel.
# Kept next to the check rather than inside it so a palette change in one figure
# cannot silently pass by never being listed.
SERIES = {
    "fig1": [["black", "blue", "green", "orange"]],
    "fig2": [["black", "vermillion"],
             ["black", "orange", "vermillion"],
             ["black", "vermillion"]],
    "fig3": [["blue", "black"]],
    "fig4": [["black", "blue"], ["black", "vermillion"]],
    "fig5": [["black", "blue"]],
}


def f22() -> bool:
    print("F22  greyscale separation -- relative luminance, floor delta L >= 0.10")
    lum = {k: F._luminance(v) for k, v in F.OKABE_ITO.items()}
    for k in sorted(lum, key=lum.get):
        print(f"       {k:11s} {F.OKABE_ITO[k]}  L = {lum[k]:.3f}")
    ok_all = True
    for fig, panels in SERIES.items():
        for gi, names in enumerate(panels):
            ok, findings = F.greyscale_separation([F.OKABE_ITO[n] for n in names])
            worst = min((abs(lum[a] - lum[b])
                         for a, b in itertools.combinations(names, 2)), default=1.0)
            tag = f" panel {chr(ord('a') + gi)}" if len(panels) > 1 else ""
            print(f"       {fig}{tag}: {len(names)} series {names} "
                  f"min delta L = {worst:.3f}  {'PASS' if ok else 'FAIL ' + str(findings)}")
            ok_all &= ok
    return ok_all


def f23() -> bool:
    print("\nF23  WCAG contrast on white -- text floor 4.5:1")
    ok_all = True
    for name, hexv, role in (("ACCENT_TEXT", F.ACCENT_TEXT, "text"),
                             ("ACCENT", F.ACCENT, "stroke/fill only"),
                             ("black", F.OKABE_ITO["black"], "text"),
                             ("blue", F.OKABE_ITO["blue"], "text"),
                             ("orange", F.OKABE_ITO["orange"], "stroke/fill only"),
                             ("MUTED", F.MUTED, "text")):
        c = F.contrast_ratio(hexv)
        need = role == "text"
        verdict = ("PASS" if c >= 4.5 else "FAIL") if need else "n/a, not used for text"
        print(f"       {name:12s} {hexv}  {c:5.2f}:1  {role:17s} {verdict}")
        ok_all &= (c >= 4.5) or not need
    return ok_all


def _texts_by_role(fig) -> dict[str, list]:
    """Every text artist in the figure, grouped by the role a reader would name.

    Enumerated from the API that OWNS each role rather than by walking `findobj`
    and classifying afterwards. Two traps make the walk-and-classify version wrong,
    and both fail silently by inflating one bucket:

      * `get_xticklabels()` runs the locator and can hand back Text objects that
        are not the ones a previous `findobj` snapshot collected, so an identity
        test files real tick labels as annotations;
      * a panel letter set with `set_title(loc="left")` is NOT `ax.title` --
        matplotlib keeps three title artists per axes and only the centred one is
        `ax.title`. Miss it and an 18 pt letter is compared against an 8 pt
        annotation as though they were the same role.
    """
    out: dict[str, list] = {}

    def add(role, artists):
        for t in artists:
            if t is not None and t.get_text().strip():
                out.setdefault(role, []).append(t)

    for legend in list(fig.legends) + [ax.get_legend() for ax in fig.get_axes()]:
        if legend is not None:
            add("legend", legend.get_texts())
    add("annotation", fig.texts)
    for ax in fig.get_axes():
        add("tick label", list(ax.get_xticklabels()) + list(ax.get_yticklabels()))
        add("axis label", (ax.xaxis.label, ax.yaxis.label))
        add("panel letter", (ax.title, getattr(ax, "_left_title", None),
                             getattr(ax, "_right_title", None)))
        add("annotation", ax.texts)
    return out


def f24() -> bool:
    print("\nF24  size variation within a role, across the suite -- floor 0.50")
    by_role: dict[str, list[float]] = {}
    for stem in FIGS:
        plt.close("all")
        with redirect_stdout(io.StringIO()):
            runpy.run_path(str(HERE / f"{stem}.py"), run_name="__f24__")
        fig = plt.gcf()
        placed = 180.0 / (fig.get_size_inches()[0] * 25.4)   # authored -> placed
        n = 0
        for role, artists in _texts_by_role(fig).items():
            for t in artists:
                by_role.setdefault(role, []).append(t.get_fontsize() * placed)
                n += 1
        print(f"       {stem}: placed scale {placed:.4f}, {n} text artists")
    ok_all = True
    for r, sizes in sorted(by_role.items()):
        v = F.size_variation(sizes)
        ok_all &= v <= 0.50
        print(f"       {r:14s} n = {len(sizes):3d}  {min(sizes):5.2f}-{max(sizes):5.2f} pt"
              f"  variation {v:.2f}  {'PASS' if v <= 0.50 else 'FAIL'}")
    return ok_all


if __name__ == "__main__":
    ok = f22() & f23() & f24()
    print(f"\noverall: {'ALL PASS' if ok else 'FAILURES PRESENT'}")
    sys.exit(0 if ok else 1)
