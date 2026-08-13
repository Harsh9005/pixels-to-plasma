# Figures

Five figures, each a matplotlib script that reads `outputs/results.json` and
`outputs/arrays.npz` and recomputes nothing. If a number changes in the experiment,
the figure changes with it; there is no path by which a figure can show a value the
run did not produce.

| script | what it shows |
|---|---|
| `fig1-percolation.py` | spanning fraction vs porosity, and the tortuosity spread at fixed generator settings |
| `fig2-validation.py` | predicted vs observed Cmax inside the 10% / 15% acceptance bands, %PE per held-out formulation, and the external curve |
| `fig3-probes.py` | linear probes on the frozen latent, against the shuffled-target control |
| `fig4-saliency.py` | dCmax/dpixel on the pixels, by depth, and against the true sensitivity |
| `fig5-limits.py` | noise robustness, and the measured structural degeneracy |

Concentrations in figure 2 are drawn in units of 10⁻³ per L (dose-normalised); the
axis labels carry the multiplier.

`build-explorer.py` inlines the measured data into `../formulation-explorer.html` at
the repo root. That page has no external requests, no CDN and no build step; opened
in a browser it reports an empty `performance.getEntriesByType('resource')`.

## Gating

Every figure is gated, not eyeballed:

```
bash figures/run-gate.sh
```

which runs, for each figure,

```
/usr/local/bin/python3 <skill>/scripts/figure_qc.py <fig>.py --placed-width-mm 180 --verbose
```

and writes the verbatim output to `gate-report.txt`. Required and met: **F16, F27,
F17 and F26a at 0 findings; F26b and F28 at 2/2.**

`--verbose` also prints advisory F26b notes. Figure 1 carries two, both of them
false: the symbol checker sees the word "porosity" and proposes `$\varepsilon$`,
which is strain. Volume fraction is `$\varphi$` and the label is left as it is. An
advisory that is wrong is worth naming rather than silently obeying — obeying it
would put the wrong symbol on the axis.

`figure_qc.py` does not compute greyscale separation, WCAG contrast or size
variation. Each script prints its own F22/F23 as it renders (`figcommon.report`), and
`check-f22-f23-f24.py` does the suite-level version:

```
/usr/local/bin/python3 figures/check-f22-f23-f24.py     # -> checks-report.txt
```

It measures rather than declares. F24 in particular renders all five figures and
reads the placed point size of every text artist back out of the rendered objects,
grouped by role, because the check is about the same role across the suite — a tick
label against a tick label. Measured: **0.00 variation in every role** (tick 14.82 pt,
annotation 8.00 pt, axis label 16.93 pt, panel letter 17.99 pt, legend 8.00 pt),
which is what a shared `figstyle.use(180)` is supposed to buy.

## What the gate changed, and what it did not

Nothing here was fixed by moving a threshold or shrinking type. Type size outranks
every clearance fix, so the remedies were always content or layout:

- **Three curves that converge cannot take end-of-line labels.** Panel a of figure 1
  had a direct label on each of `L = 2, 4, 6`, and all three land on top of each
  other where the curves meet at 1.0. Direct labelling is the right tool for
  divergent series and the wrong one for convergent ones. The fix was one
  figure-level legend, with colour assigned by correlation length rather than by
  plot order so that the same `L` is the same colour in both panels.
- **A tick label on the axis limit collides with the panel letter.** Placing the top
  tick at 85% of the range instead of at 100% removes the collision at its source;
  moving the letter only moves the collision. `figcommon.tick_inside` does this.
- **Blue and vermillion are not greyscale-separable** (ΔL = 0.069 against a 0.10
  floor). Figure 2 uses the accent for the external hold-out, which is a data mark,
  so the two LOFO series had to move to black and orange.
- **A degenerate sweep stacks tick labels.** With few noise levels the three
  requested tick positions can coincide, which reads as a density defect but is a
  data-shape problem; `figcommon.tick3` dedupes.
- **Descriptive subscripts are upright.** `C_\mathrm{max}`, not `C_{max}`; Latin
  quantity symbols are italic (`$L$`, `$n$`); volume fraction is `$\varphi$`; ranges
  take an en dash.
- **A legend box placed inside these axes overlaps the grid**, which scores as
  legend-over-data however empty the corner looks. Where a key was unavoidable and
  the series converge — figures 2 and 4 — it became two or three haloed corner
  labels coloured to match their series: same information, no box, no overlap.
- **Greyscale separation is a within-panel property.** Figure 4 draws black and blue
  in panel b and black and accent in panel c. Pooling all three into one check
  reported a failure for a pair that never shares an axes, so `figcommon.report`
  takes per-panel colour groups. This narrows what is checked, so it is worth being
  explicit that it is not a relaxation: every pair a reader can actually compare
  side by side is still checked, and each panel here clears the 0.10 floor.
- **A margin is not a licence to imply impossible values.** Two panels had a bottom
  tick at a negative number on a quantity that cannot be negative — a share of
  gradient, and a concentration. Both now clamp the lower limit to zero.
- **A label hung on a band edge at the axis limit is clipped, not crowded.** The
  ±15% envelope in figure 2a runs off the top of the panel at the right-hand limit,
  so `savefig` cut its label. Nudging the text moves the symptom; anchoring it where
  the edge is still in view removes the cause.
- **Three columns are allowed only if the tick content fits in a third of the page.**
  Figure 4c reported `grid_over_packed` with `w_min = 69.5 mm` against 60 mm of
  column — three signed two-decimal tick labels. Two ticks fixed it. The gate's own
  diagnosis names the tick track, not the panel count, and not the type size.
- **A phase map is not a photograph.** Figure 4a first drew the pore phase dark,
  which at φ = 0.71 is a black square with the overlay it exists to carry buried in
  it. Solid phase grey, pore phase white, gradient in the accent.

## Colour convention

`figstyle` reserves the accent for the key finding. This repo splits that into two
roles and treats them differently:

- an accent **data mark** must clear greyscale separation against the other data
  marks in its panel, and is checked that way;
- an accent **reference rule** — a gate line, a floor marker — is carried by
  orientation and dash rather than hue, and is not counted as a series.

Only four Okabe-Ito colours are mutually greyscale-separable as lines, so no figure
here draws more than four line series.
