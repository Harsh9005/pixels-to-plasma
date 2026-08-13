"""
Figure 4 -- dCmax/dpixel, and the two different claims it can support.

Panel a is the gradient on the pixels. The image is the micrograph with the
highest observed Cmax in the saliency sample, and the overlay is its top decile of
|dCmax/dpixel|. The rule marks the near-surface band whose pore fraction sets the
burst in the forward model, so the panel is read against the mechanism rather than
admired: this is where the derivative concentrates and this is where the physics
says the peak is made.

Panel b is the population version of the same claim, and the one that carries it:
the trained model puts more of its Cmax gradient in the burst band than a uniform
null does, and more than an untrained network with the same architecture and seed.
The control matters, because an untrained convolutional stack already imposes
structure on its own input gradients.

Panel c is the claim it fails. Perturbing the measured near-surface pore fraction
and pushing it back through the same forward physics that built the dataset gives
the TRUE dCmax/d(surf) for every image. Controlling for porosity and tortuosity,
that true sensitivity rises with near-surface pore fraction, and the model's burst-
band gradient falls. Both axes are residuals after removing the linear effect of
porosity and tortuosity, so the panel shows the relationship that is left once the
two confounds are taken out.

Pointing at the right region and responding the right way within it are different
claims. This is why a saliency map is not a mechanism.

GATE:
    python3 <skill>/scripts/figure_qc.py fig4-saliency.py --placed-width-mm 180
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as F        # noqa: E402
import figcommon as C       # noqa: E402

F.use(width_mm=180.0)
C.tighten()

OUT = HERE.parent / "outputs"
R = json.loads((OUT / "results.json").read_text())
A = np.load(OUT / "arrays.npz")
M = np.load(OUT / "saliency-mechanism.npz")

S = R["saliency"]
AG = S["mechanism_agreement"]
depth = S["trained"]["band_depth_rows"]
prof_t = np.array(S["depth_profile_trained"])
prof_c = np.array(S["depth_profile_control"])
rows = np.arange(len(prof_t))

fig, axes = plt.subplots(1, 3, figsize=(7.09, 2.95))

# ---------------------------------------------------------------- panel a
ax = axes[0]
sal = np.abs(A["saliency"])
idx_global = A["saliency_index"]
cmax_img = A["plasma_obs"].max(axis=1)
band_share = sal[:, :depth, :].sum(axis=(1, 2)) / sal.sum(axis=(1, 2))

# The exemplar is chosen by the endpoint the figure is about -- the largest
# observed Cmax in the sample -- not by how its map looks.
j = int(np.argmax(cmax_img[idx_global]))
img = A["images_saliency"][j]
mag = sal[j]
hot = mag >= np.quantile(mag, 0.90)
desc = A["descriptors"][idx_global[j]]

# Phase map, not a photograph: the solid phase is the grey, the pore phase is the
# ground. Rendering the pore phase dark makes a 0.71-porosity image a black square
# and buries the overlay it exists to carry.
ax.grid(False)
ax.imshow(img, cmap=ListedColormap(["#BFC4C9", "#FFFFFF"]), vmin=0, vmax=1,
          interpolation="nearest")
overlay = np.zeros(img.shape + (4,))
overlay[hot] = list(int(F.ACCENT[k:k + 2], 16) / 255 for k in (1, 3, 5)) + [0.9]
ax.imshow(overlay, interpolation="nearest")
ax.axhline(depth - 0.5, color=F.ACCENT, lw=F.LW["data"])

# Both labels sit INSIDE the image. Hung above it they land on the panel letter
# and on the top y-tick, and moving the letter would only move that collision.
# The long one goes at the bottom, where the structure carries least, so the
# haloed box does not sit over the band the panel is about.
ax.annotate("burst band", xy=(1.5, depth + 1.5), ha="left", va="top",
            color=F.ACCENT_TEXT, **C.ANN)
ax.annotate(f"top decile of $|dC_\\mathrm{{max}}/dx|$\n"
            f"$\\varphi$ {desc[0]:.2f}, $\\tau$ {desc[1]:.2f}, "
            f"{100 * hot[:depth].sum() / hot.sum():.0f}% in band",
            xy=(1.0, img.shape[0] - 1.0), ha="left", va="bottom",
            color=F.ACCENT_TEXT, **C.ANN)
ax.set(xlabel="", ylabel="depth (px)", xticks=[],
       xlim=(-0.5, img.shape[1] - 0.5), ylim=(img.shape[0] - 0.5, -0.5))
# The top tick cannot sit at row 0: that is exactly where the panel letter goes.
ax.set_yticks([8, 32, 56], ["8", "32", "56"])
for side in ("left", "bottom"):
    ax.spines[side].set_visible(False)
C.panel_letter(ax, "a")

# ---------------------------------------------------------------- panel b
ax = axes[1]
ax.axvspan(-0.5, depth - 0.5, color=F.ACCENT, alpha=0.12, lw=0)
pt = prof_t / prof_t.sum()
pc = prof_c / prof_c.sum()
for i, (p, lab) in enumerate(((pt, "trained"), (pc, "untrained"))):
    st = F.series_style(i)
    ax.plot(rows, p, color=st["color"], linestyle=st["linestyle"],
            lw=F.LW["data"], label=lab)
ax.axhline(1.0 / len(rows), color=F.MUTED, lw=F.LW["reference"],
           linestyle=(0, (1, 1.2)))

# Both profiles decay to the right and run close together over most of the range,
# so there is nowhere on either curve to hang a direct label without landing on
# ink -- and a legend box placed in the axes overlaps the grid, which the gate
# scores as legend-over-data. Two haloed corner labels in the headroom carry the
# same key with no box and no overlap.
for k, (lab, colour) in enumerate((("trained", F.series_style(0)["color"]),
                                   ("untrained", F.series_style(1)["color"]))):
    ax.annotate(lab, xy=(0.97, 0.97 - 0.13 * k), xycoords="axes fraction",
                ha="right", va="top", color=colour, **C.ANN)
ax.annotate(f"band {S['trained']['enrichment']:.2f}$\\times$ null\n"
            f"control {S['untrained_control']['enrichment']:.2f}$\\times$",
            xy=(0.97, 0.04), xycoords="axes fraction", ha="right", va="bottom",
            color=F.ACCENT_TEXT, **C.ANN)
ax.set(xlabel="depth (px)", ylabel="share of $|dC_\\mathrm{max}/dx|$",
       xlim=(-0.5, len(rows) - 0.5))
ax.margins(y=0.42)   # headroom so the labels sit in empty canvas, not on ink
ax.set_ylim(bottom=0.0)   # a share cannot be negative; do not let margins imply it
C.tick3(ax, "x", [0, 32, 63])
C.tick_inside(ax, "y", nd=3)
C.panel_letter(ax, "b")

# ---------------------------------------------------------------- panel c
ax = axes[2]
xr = M["surf_residual"]
yr = M["band_residual"] / np.abs(M["band"]).mean()
tr = M["true_sensitivity_residual"] / np.abs(M["true_sensitivity"]).mean()

ax.axhline(0, color=F.MUTED, lw=F.LW["axis"], zorder=1)
ax.axvline(0, color=F.MUTED, lw=F.LW["axis"], zorder=1)
ax.plot(xr, tr, linestyle="none", marker="o", markersize=2.6,
        color=F.series_style(0)["color"], alpha=0.45, markeredgewidth=0)
ax.plot(xr, yr, linestyle="none", marker="s", markersize=2.6,
        color=F.ACCENT, alpha=0.45, markeredgewidth=0)
for series, colour in ((tr, F.series_style(0)["color"]), (yr, F.ACCENT)):
    b, a = np.polyfit(xr, series, 1)
    xs = np.array([xr.min(), xr.max()])
    ax.plot(xs, a + b * xs, color=colour, lw=F.LW["data"])

ax.annotate(f"true {AG['true_sensitivity_vs_surf_partial']:+.2f}",
            xy=(0.97, 0.97), xycoords="axes fraction", ha="right", va="top",
            color=F.series_style(0)["color"], **C.ANN)
ax.annotate(f"model {AG['model_band_magnitude_vs_surf_partial']:+.2f}",
            xy=(0.97, 0.04), xycoords="axes fraction", ha="right", va="bottom",
            color=F.ACCENT_TEXT, **C.ANN)
ax.set(xlabel="surf. resid.", ylabel="sensitivity (resid.)")
ax.margins(x=0.10, y=0.22)
# Two x ticks, not three. At this type size three signed two-decimal labels need a
# 69 mm cell and there are only 60 mm of column, so the tick track is the thing
# that has to give -- not the type size, and not the panel count.
xlo, xhi = ax.get_xlim()
ax.set_xticks([round(xlo + 0.15 * (xhi - xlo), 1), round(xhi - 0.15 * (xhi - xlo), 1)])
C.tick_inside(ax, "y", nd=1)
C.panel_letter(ax, "c")

F.finish(fig, str(HERE / "fig4-saliency"), placed_width_mm=180.0)
C.report("fig4", [[F.series_style(0)["color"], F.series_style(1)["color"]],
                  [F.series_style(0)["color"], F.ACCENT]],
         extra=f"panel a is an image panel, not a line series: exemplar image "
               f"{idx_global[j]}, band share {band_share[j]:.3f} against a suite mean "
               f"of {band_share.mean():.3f} and a uniform null of "
               f"{S['trained']['null_share']:.3f}; signs agree: {AG['signs_agree']}")
