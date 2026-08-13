"""
Figure 1 -- the two physics facts that constrain the generator.

Panel a is the reason `generator.PORE_FLOOR` exists: the pore phase of a 2-D
thresholded Gaussian random field does not span the image at drug-relevant
porosity, so a transport law built on a connected network has nothing to stand on
below the threshold. Panel b is the reason tortuosity is measured per image rather
than read off the generator settings: at fixed settings the realisation spread is
tens of percent.

Both panels are drawn from outputs/results.json, which run-experiment.py wrote.
Nothing is recomputed here.

LAYOUT was set by the gate, over three rounds, and no threshold was moved and no
type shrunk in any of them.
  Round 1 -- a per-point CV label on all six error bars and two-line y-labels:
    4 text-over-text, 2 text-over-spine. The CV labels became one annotation
    quoting the range; the y-labels lost their second line.
  Round 2 -- direct end-of-line labels in panel a: 3 text-over-text, because all
    three curves converge on 1.0 at high porosity, so their end labels land on
    top of each other. Direct labelling is the right tool for divergent series
    and the wrong one for convergent series; panel a took a legend in the empty
    upper-left instead, panel b kept direct labels because its series stay apart.
  Round 3 -- clip_canvas on a y-label (15.5 pt overflow) and 2 panel-letter
    collisions with long y-tick labels: the seed count moved out of the y-label
    into the caption and tick labels were rounded.
  Round 4 -- the panel-a legend sat over the data (T4) and under the panel letter
    (T7). Both panels now share ONE figure-level legend below the figure, with
    colour assigned by correlation length rather than by plot order so that the
    same L means the same colour in both panels. An en dash replaced the hyphen
    in the CV range.
  Round 5 -- a y-tick label sitting exactly on the upper limit collided with the
    panel letter, and the y-label overflowed the canvas by 4.9 pt. Ticks moved
    strictly inside the limits and the y-label lost the word "measured".

GATE:
    python3 <skill>/scripts/figure_qc.py fig1-percolation.py --placed-width-mm 180
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as F        # noqa: E402
import figcommon as C       # noqa: E402

F.use(width_mm=180.0)
C.tighten()

R = json.loads((HERE.parent / "outputs" / "results.json").read_text())
span = R["percolation"]["spanning_fraction"]
floor = R["percolation"]["pore_floor_applied"]
n_seed = R["percolation"]["n_seeds_per_cell"]
spread = R["tortuosity"]["realisation_spread_at_fixed_settings"]

phis = np.array(sorted(float(k) for k in span))
corr_lens = sorted(span[f"{phis[0]:.2f}"], key=float)

MK = dict(markersize=4.0, markerfacecolor="none", markeredgewidth=1.1)

# Colour is assigned by correlation length, not by plot order, so that one
# figure-level legend is correct for both panels. Four values, and CYCLE holds
# exactly four greyscale-separable colours.
ALL_L = sorted({float(k) for k in corr_lens}
               | {float(k.split("_")[0][1:]) for k in spread})
CIDX = {L: i for i, L in enumerate(ALL_L)}

fig, axes = plt.subplots(1, 2, figsize=(7.09, 3.05))

# ---------------------------------------------------------------- panel a
ax = axes[0]
ax.axvspan(floor, phis.max() + 0.02, color=F.ACCENT, alpha=0.09, lw=0)
for L in corr_lens:
    y = np.array([span[f"{p:.2f}"][L] for p in phis])
    ax.plot(phis, y, **F.series_style(CIDX[float(L)]), **MK)
ax.axvline(floor, color=F.ACCENT, lw=F.LW["reference"], zorder=1)
ax.annotate(f"floor $\\varphi$ = {floor:.2f}", xy=(floor + 0.012, 0.06),
            ha="left", va="bottom", color=F.ACCENT_TEXT, **C.ANN)
ax.set(xlabel="target porosity $\\varphi$", ylabel="spanning fraction",
       xlim=(phis.min() - 0.02, phis.max() + 0.02), ylim=(-0.05, 1.10))
C.tick3(ax, "x", [0.2, 0.45, 0.7])
C.tick3(ax, "y", [0, 0.5, 1.0])
C.panel_letter(ax, "a")

# ---------------------------------------------------------------- panel b
ax = axes[1]
cells = {}
for key, v in spread.items():
    L, phi = key.split("_")
    cells.setdefault(float(L[1:]), {})[float(phi[3:])] = v
cvs = []
for L, byphi in sorted(cells.items()):
    xs = np.array(sorted(byphi))
    mu = np.array([byphi[x]["mean"] for x in xs])
    sd = np.array([byphi[x]["sd"] for x in xs])
    cvs += [byphi[x]["cv"] for x in xs]
    ax.errorbar(xs, mu, yerr=sd, capsize=2.5, lw=F.LW["data"],
                **F.series_style(CIDX[L]), **MK)
ax.annotate(f"CV {min(cvs) * 100:.0f}\u2013{max(cvs) * 100:.0f}%\nat fixed settings",
            xy=(0.03, 0.05), xycoords="axes fraction", ha="left", va="bottom",
            color=F.ACCENT_TEXT, **C.ANN)
xs_all = sorted({x for b in cells.values() for x in b})
ax.set(xlabel="target porosity $\\varphi$", ylabel="tortuosity $\\tau$",
       xlim=(xs_all[0] - 0.02, xs_all[-1] + 0.02))
C.tick3(ax, "x", xs_all)
ax.margins(y=0.24)
C.tick_inside(ax, "y")
C.panel_letter(ax, "b")

handles = [Line2D([], [], label=f"$L$ = {L:.0f} px",
                  **F.series_style(CIDX[L]), **MK) for L in ALL_L]
fig.legend(handles=handles, loc="outside lower center", ncol=len(ALL_L),
           frameon=False, fontsize=8.0)

F.finish(fig, str(HERE / "fig1-percolation"), placed_width_mm=180.0)
C.report("fig1", [F.series_style(CIDX[L])["color"] for L in ALL_L],
         extra=f"spanning fraction measured over {n_seed} seeds per cell")
