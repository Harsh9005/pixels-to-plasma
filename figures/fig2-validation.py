"""
Figure 2 -- validation against the acceptance criterion my field uses.

Panel a is the plot an IVIVC is actually accepted on: predicted against observed
Cmax, formulation by formulation, with the +/-10% and +/-15% acceptance envelopes
drawn as bands ON the axis rather than quoted in a caption. Every point in it is
out of sample. The eleven internal points come from the leave-one-formulation-out
refits, where nothing about the held-out formulation touched the fit; the twelfth
is the external formulation, held out of every fit, with its spread over three
independent seeds.

Panel b magnifies what panel a compresses onto the identity line -- the signed %PE
per fold, for Cmax and for AUC, against the internal band. Panel c is the endpoint
error as a curve, for the external formulation.

Provenance of the predicted endpoint in panel a. `results.json` stores each fold's
%PE, not its predicted Cmax, so the predicted value is recovered from the stored
%PE and the observed Cmax by the definition in validate.py,

    %PE = (observed - predicted) / observed * 100   =>   pred = obs * (1 - %PE/100)

which is algebra on numbers the run wrote, not a refit. The script asserts this
against an independent path: for the external formulation the predicted curves
themselves are in arrays.npz, and the recovered value has to match them.

Palette note. The accent is reserved here for the external hold-out, which is a
DATA mark, so it has to clear greyscale separation against the other data marks in
its panel. Blue and vermillion differ by only 0.069 in relative luminance and fail
that, which is why the internal series are black and orange rather than the first
two entries of the cycle.

GATE:
    python3 <skill>/scripts/figure_qc.py fig2-validation.py --placed-width-mm 180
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

lofo = R["lofo"]["folds"]
ext_idx = R["dataset"]["external_formulation"]
summary = R["training"]["summary"]
gate_int = R["gate"]["internal_threshold_pct"]
gate_ext = R["gate"]["external_threshold_pct"]

form = A["formulation"]
cmax_img = A["plasma_obs"].max(axis=1)          # Cmax per image, as validate.cmax
K = 1e3                                          # display units, 10^-3 per L

# ---- out-of-sample endpoint pairs -----------------------------------------
obs_lofo = np.array([cmax_img[form == f["held_out_formulation"]].mean()
                     for f in lofo])
pe_lofo = np.array([f["pe_cmax"] for f in lofo])
pred_lofo = obs_lofo * (1.0 - pe_lofo / 100.0)

obs_ext = float(cmax_img[form == ext_idx].mean())
pe_ext_seeds = np.array([s["external"]["pe_cmax"] for s in R["training"]["seeds"]])
pred_ext = obs_ext * (1.0 - pe_ext_seeds / 100.0)

# The recovery is exact, and here is the independent check: seed 0's predicted
# curves are stored, so its predicted Cmax must equal the recovered one.
pred_ext_stored = float(A["plasma_pred"][form == ext_idx].max(axis=1).mean())
assert abs(pred_ext[0] - pred_ext_stored) / pred_ext_stored < 1e-6, (
    "recovered external Cmax disagrees with the stored predicted curves")

SER = (0, 3)   # black, orange -- both greyscale-separable from the accent
MK = dict(markersize=4.5, markerfacecolor="none", markeredgewidth=1.2)

fig, axes = plt.subplots(1, 3, figsize=(7.09, 2.95))

# ---------------------------------------------------------------- panel a
ax = axes[0]
lo = min(obs_lofo.min(), obs_ext) * 0.94
hi = max(obs_lofo.max(), obs_ext) * 1.06
xs = np.array([lo, hi]) * K

# The acceptance criterion, drawn where it is read rather than quoted in prose.
ax.fill_between(xs, xs * (1 - gate_ext / 100), xs * (1 + gate_ext / 100),
                color=F.GRID, alpha=0.45, lw=0)
ax.fill_between(xs, xs * (1 - gate_int / 100), xs * (1 + gate_int / 100),
                color=F.GRID, alpha=0.95, lw=0)
ax.plot(xs, xs, color=F.MUTED, lw=F.LW["reference"], linestyle=(0, (4, 1.5)))

st = F.series_style(SER[0])
ax.plot(obs_lofo * K, pred_lofo * K, linestyle="none", marker=st["marker"],
        color=st["color"], **MK)
ax.errorbar([obs_ext * K], [pred_ext.mean() * K], yerr=[pred_ext.std() * K],
            marker="*", markersize=11, color=F.ACCENT, capsize=3,
            lw=F.LW["data"], linestyle="none")

# Band labels sit ON their own edge, inside the axes. A label hung on the band
# edge at the right-hand limit is outside the y-range and savefig clips it, so the
# anchor is chosen where the edge is still in view rather than by nudging the text.
x_ext = xs[0] + 0.52 * (xs[1] - xs[0])
ax.annotate(f"$\\pm${gate_ext:.0f}%", xy=(x_ext, x_ext * (1 + gate_ext / 100)),
            xytext=(0, -2), textcoords="offset points", ha="center", va="top",
            color=F.MUTED, **C.ANN)
x_int = xs[0] + 0.72 * (xs[1] - xs[0])
ax.annotate(f"$\\pm${gate_int:.0f}%", xy=(x_int, x_int * (1 - gate_int / 100)),
            xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
            color=F.MUTED, **C.ANN)
ax.annotate(f"external\n{summary['external_abs_pe_cmax_mean']:.2f}"
            f"$\\pm${summary['external_abs_pe_cmax_sd']:.2f}%",
            xy=(0.97, 0.05), xycoords="axes fraction",
            ha="right", va="bottom", color=F.ACCENT_TEXT, **C.ANN)
ax.set(xlabel="observed $C_\\mathrm{max}$",
       ylabel="predicted ($10^{-3}$/L)",
       xlim=(xs[0], xs[1]), ylim=(xs[0] * 0.90, xs[1] * 1.10))
C.tick3(ax, "x", [round(v) for v in (xs[0] + 3, xs.mean(), xs[1] - 3)])
C.tick_inside(ax, "y", nd=0)
C.panel_letter(ax, "a")

# ---------------------------------------------------------------- panel b
ax = axes[1]
x = np.array([f["held_out_formulation"] for f in lofo])
pe_a = np.array([f["pe_auc"] for f in lofo])

ax.axhspan(-gate_int, gate_int, color=F.GRID, alpha=0.75, lw=0)
ax.axhline(0, color=F.MUTED, lw=F.LW["axis"], zorder=1)
for k, y in zip(SER, (pe_lofo, pe_a)):
    st = F.series_style(k)
    ax.plot(x, y, linestyle="none", marker=st["marker"], color=st["color"], **MK)
ax.errorbar([ext_idx], [np.abs(pe_ext_seeds).mean()],
            yerr=[np.abs(pe_ext_seeds).std()], marker="*", markersize=11,
            color=F.ACCENT, capsize=3, lw=F.LW["data"], linestyle="none")

lim = max(gate_int * 1.25, float(np.abs(np.r_[pe_lofo, pe_a]).max()) * 1.45)
ax.set(xlabel="held-out formulation", ylabel="%PE",
       xlim=(-0.8, ext_idx + 0.8), ylim=(-lim, lim))
# Key as haloed corner labels rather than a legend box: a legend placed inside
# these axes overlaps the grid, which the gate scores as legend-over-data.
for k, (lab, colour) in enumerate((
        ("$C_\\mathrm{max}$", F.series_style(SER[0])["color"]),
        ("AUC", F.series_style(SER[1])["color"]))):
    ax.annotate(lab, xy=(0.97, 0.97 - 0.13 * k), xycoords="axes fraction",
                ha="right", va="top", color=colour, **C.ANN)
# Inside the band, not below it: hung under the band edge the label lands on the
# bottom spine, and moving the spine would only hide the collision.
ax.annotate(f"gate $\\pm${gate_int:.0f}%", xy=(-0.5, -gate_int),
            xytext=(0, 3), textcoords="offset points", ha="left", va="bottom",
            color=F.MUTED, **C.ANN)
C.tick3(ax, "x", [0, 5, ext_idx])
C.tick_inside(ax, "y", nd=0)
C.panel_letter(ax, "b")

# ---------------------------------------------------------------- panel c
ax = axes[2]
t = A["time_grid"]
m = form == ext_idx
obs, pred = A["plasma_obs"][m] * K, A["plasma_pred"][m] * K

p5, p95 = np.percentile(obs, [5, 95], axis=0)
ax.fill_between(t, p5, p95, color=F.GRID, lw=0)
ax.plot(t, obs.mean(0), color=F.series_style(0)["color"], lw=F.LW["data"])
ax.plot(t, pred.mean(0), color=F.ACCENT, linestyle=(0, (4, 1.5)), lw=F.LW["data"])

peak = int(np.argmax(obs.mean(0)))
C.direct(ax, t[peak], obs.mean(0)[peak], "obs.",
         F.series_style(0)["color"], dx=7, dy=7)
j = int(len(t) * 0.45)
C.direct(ax, t[j], pred.mean(0)[j], "pred.", F.ACCENT_TEXT, dx=5, dy=9)
ax.annotate(f"AUC {summary['external_abs_pe_auc_mean']:.2f}"
            f"$\\pm${summary['external_abs_pe_auc_sd']:.2f}%",
            xy=(0.97, 0.97), xycoords="axes fraction", ha="right", va="top",
            color=F.ACCENT_TEXT, **C.ANN)
ax.set(xlabel="time (h)", ylabel="conc. ($10^{-3}$/L)", xlim=(0, t.max()))
ax.margins(y=0.30)
ax.set_ylim(bottom=0.0)   # a concentration cannot be negative
C.tick3(ax, "x", [12, 36, 72])
C.tick_inside(ax, "y", nd=0)
C.panel_letter(ax, "c")

F.finish(fig, str(HERE / "fig2-validation"), placed_width_mm=180.0)
C.report("fig2", [[F.series_style(SER[0])["color"], F.ACCENT],
                  [F.series_style(SER[0])["color"],
                   F.series_style(SER[1])["color"], F.ACCENT],
                  [F.series_style(0)["color"], F.ACCENT]],
         extra=f"panel a: {len(lofo)} LOFO folds + external, all out of sample; "
               f"concentrations in 10^-3 per L")
