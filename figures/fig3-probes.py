"""
Figure 3 -- what the latent kept that the loss never asked for.

Panel a is the headline probe: tortuosity, the one descriptor the generator does
not control, read linearly out of a frozen latent that was only ever trained
against a plasma curve. Panel b puts all four descriptors against the shuffled-
target control, so each R-squared is read against its floor rather than against 1.

The control is drawn as a band rather than as a second bar series. Grouped bars
would need a legend, and the legend would sit over the data; a band carries the
same information with a direct label and no box.

Every target is the per-image MEASURED descriptor. Every R-squared is 5-fold held
out. Drawn from outputs/results.json and outputs/arrays.npz.

GATE:
    python3 <skill>/scripts/figure_qc.py fig3-probes.py --placed-width-mm 180
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as F        # noqa: E402
import figcommon as C       # noqa: E402

F.use(width_mm=180.0)
C.tighten()

OUT = HERE.parent / "outputs"
R = json.loads((OUT / "results.json").read_text())
A = np.load(OUT / "arrays.npz")

NAMES = ("porosity", "tortuosity", "surface_pore_fraction", "specific_surface")
SHORT = {"porosity": "$\\varphi$", "tortuosity": "$\\tau$",
         "surface_pore_fraction": "surf.", "specific_surface": "s.s.a."}
per = R["probes"]["per_descriptor"]
shuf = R["probes"]["shuffled_control"]
desc = A["descriptors"]
pp = A["probe_predictions"]

fig, axes = plt.subplots(1, 2, figsize=(7.09, 3.05))

# ---------------------------------------------------------------- panel a
ax = axes[0]
j = NAMES.index("tortuosity")
y, yhat = desc[:, j], pp[:, j]
ax.plot(y, yhat, linestyle="none", marker="o", markersize=2.6,
        color=F.OKABE_ITO["blue"], alpha=0.40, markeredgewidth=0)
lo = float(min(y.min(), yhat.min()))
hi = float(max(y.max(), yhat.max()))
pad = 0.06 * (hi - lo)
ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=F.MUTED,
        lw=F.LW["reference"], linestyle=(0, (4, 1.5)), zorder=1)
ax.set(xlabel="measured tortuosity $\\tau$", ylabel="latent read-out",
       xlim=(lo - pad, hi + pad), ylim=(lo - pad, hi + pad))
ax.annotate(f"$R^2_\\mathrm{{CV}}$ = {per['tortuosity']['r2_cv']:.3f}\n"
            f"control {shuf['tortuosity']['r2_cv']:+.3f}\n"
            f"$n$ = {per['tortuosity']['n']}",
            xy=(0.96, 0.06), xycoords="axes fraction", ha="right", va="bottom",
            color=F.ACCENT_TEXT, **C.ANN)
C.tick_inside(ax, "x", nd=1)
C.tick_inside(ax, "y", nd=1)
C.panel_letter(ax, "a")

# ---------------------------------------------------------------- panel b
ax = axes[1]
xs = np.arange(len(NAMES))
r2 = np.array([per[n]["r2_cv"] for n in NAMES])
r2s = np.array([shuf[n]["r2_cv"] for n in NAMES])
ax.bar(xs, r2, 0.62, color=F.OKABE_ITO["blue"])
ax.axhspan(r2s.min(), r2s.max(), color=F.ACCENT, alpha=0.16, lw=0)
ax.axhline(0, color=F.MUTED, lw=F.LW["axis"])
ax.annotate("shuffled-target control", xy=(len(NAMES) - 0.5, r2s.max()),
            xytext=(0, 4), textcoords="offset points", ha="right", va="bottom",
            color=F.ACCENT_TEXT, **C.ANN)
ax.set(ylabel="probe $R^2$ (5-fold CV)",
       xlim=(-0.62, len(NAMES) - 0.38), ylim=(min(-0.25, r2s.min() - 0.1), 1.30))
ax.set_xticks(xs, [SHORT[n] for n in NAMES])
C.tick3(ax, "y", [0.0, 0.5, 1.0])
C.panel_letter(ax, "b")

F.finish(fig, str(HERE / "fig3-probes"), placed_width_mm=180.0)
C.report("fig3", [F.OKABE_ITO["blue"], F.series_style(0)["color"]],
         extra="panel b is a single fill series with a direct label, so the "
               "4-line greyscale ladder does not apply")
