"""
Figure 5 -- the two limits I can put a number on.

Panel a: batch-to-batch variability the micrograph cannot possibly encode. A
log-normal factor is applied to each plasma curve before training, and the model is
refit at each level. Formulation-level %PE -- the unit an IVIVC acceptance gate is
actually about -- averages that factor out; image-level %PE does not, and tracks
the injected variability. The gap between the two lines is why the unit of
replication has to be stated rather than assumed. Only Cmax is drawn; the AUC
version tells the same story and is in outputs/results.json.

Panel b: the non-uniqueness Grof and Stepanek (2021) describe, measured here. The
worst cross-formulation pair whose plasma curves agree within the tolerance differs
substantially in porosity and tortuosity. No endpoint-only method can separate
those two structures, and this panel is what that costs.

GATE:
    python3 <skill>/scripts/figure_qc.py fig5-limits.py --placed-width-mm 180
"""

import json
import sys
from pathlib import Path

import matplotlib as mpl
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

rows = R["noise_robustness"]["levels"]
cv = np.array([r["batch_cv"] for r in rows]) * 100
gate_ext = R["gate"]["external_threshold_pct"]
MK = dict(markersize=4.0, markerfacecolor="none", markeredgewidth=1.1)

fig, axes = plt.subplots(1, 2, figsize=(7.09, 3.05))

# ---------------------------------------------------------------- panel a
ax = axes[0]
form_pe = np.abs([r["external_pe_cmax"] for r in rows])
img_pe = np.array([r["external_image_level_abs_pe_cmax"] for r in rows])
for i, y in enumerate((form_pe, img_pe)):
    ax.plot(cv, y, **F.series_style(i), **MK)
ax.axhline(gate_ext, color=F.ACCENT, lw=F.LW["reference"], linestyle=(0, (5, 2)))

C.direct(ax, cv[-1], form_pe[-1], "per formulation",
         F.series_style(0)["color"], dx=-4, dy=-10, ha="right")
C.direct(ax, cv[-1], img_pe[-1], "per image",
         F.series_style(1)["color"], dx=-4, dy=10, ha="right")
ax.annotate(f"external gate {gate_ext:.0f}%", xy=(cv.min(), gate_ext),
            xytext=(0, 4), textcoords="offset points", ha="left", va="bottom",
            color=F.ACCENT_TEXT, **C.ANN)
ax.set(xlabel="batch CV (%)", ylabel="external $|$%PE$|$",
       xlim=(-0.5, cv.max() + 0.5))
ax.margins(y=0.22)
C.tick3(ax, "x", [float(cv.min()), float(cv[len(cv) // 2]), float(cv.max())])
C.tick_inside(ax, "y", nd=1)
C.panel_letter(ax, "a")

# ---------------------------------------------------------------- panel b
ax = axes[1]
D = R["degeneracy"]
t = A["time_grid"]
if "worst_pair" in D:
    w = D["worst_pair"]
    for i, key in enumerate(("a", "b")):
        c = A["plasma_obs"][w[f"index_{key}"]]
        st = F.series_style(i)
        ax.plot(t, c, color=st["color"], linestyle=st["linestyle"], lw=F.LW["data"])
    ca = A["plasma_obs"][w["index_a"]]
    cb = A["plasma_obs"][w["index_b"]]
    pk = int(np.argmax(ca))
    C.direct(ax, t[pk], ca[pk],
             f"$\\varphi$ {w['porosity_a']:.3f}, $\\tau$ {w['tortuosity_a']:.2f}",
             F.series_style(0)["color"], dx=10, dy=7)
    j = int(len(t) * 0.30)
    C.direct(ax, t[j], cb[j],
             f"$\\varphi$ {w['porosity_b']:.3f}, $\\tau$ {w['tortuosity_b']:.2f}",
             F.series_style(1)["color"], dx=8, dy=10)
    ax.annotate(f"curves {w['curve_distance_pct']:.2f}% apart\n"
                f"{D['n_indistinguishable_pairs']:,} of "
                f"{D['n_cross_formulation_pairs']:,} pairs agree\n"
                f"within {D['tolerance_pct']:.0f}%; $\\tau$ differs by up to\n"
                f"{D['max_rel_delta_tortuosity_pct']:.0f}% among them",
                xy=(0.97, 0.62), xycoords="axes fraction", ha="right", va="top",
                color=F.ACCENT_TEXT, **C.ANN)
ax.set(xlabel="time (h)", ylabel="plasma conc. (per L)", xlim=(0, t.max()))
ax.margins(y=0.18)
C.tick3(ax, "x", [0, 36, 72])
C.tick_inside(ax, "y", nd=3)
C.panel_letter(ax, "b")

F.finish(fig, str(HERE / "fig5-limits"), placed_width_mm=180.0)
# The role ladder as it was actually applied, read back out of rcParams rather
# than retyped -- a typed ladder cannot detect a figure that drifted off it.
_ladder = [mpl.rcParams[k] for k in ("font.size", "axes.labelsize",
                                     "axes.titlesize", "xtick.labelsize",
                                     "ytick.labelsize")]
C.report("fig5", [F.series_style(i)["color"] for i in range(2)],
         extra=f"F24 spread across this figure's role ladder: "
               f"{F.size_variation(_ladder):.2f} (floor 0.50); the suite-level "
               f"F24, within a role, is in check-f22-f23-f24.py")
