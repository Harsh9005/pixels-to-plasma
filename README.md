# pixels-to-plasma

A microscope image of a porous drug matrix goes in, the blood concentration-time
curve that matrix would produce comes out, and every link in between is
differentiable — so I can ask which pores drove the peak and get an answer that is a
derivative rather than a correlation.

```
micrograph ──► CNN encoder ──► 8-d latent ──► release ODE ──► ⊛ disposition ──► plasma C(t)
                                                                                     │
                          the loss is attached HERE, and nowhere else ───────────────┘
```

**The training loss sits only on the systemic endpoint.** Never on the in-vitro
release curve, never on the ODE constants. That is the point of the repo: gradients
travel from a clinical-grade number back to individual pixels. It is not a
convention I remembered to follow — the loss physically cannot see anything else
(see [Supervision, enforced](#supervision-enforced-not-intended)).

![Predicted against observed Cmax for every out-of-sample formulation, inside the ±10% and ±15% acceptance envelopes; signed %PE per fold for Cmax and AUC; and the endpoint error as a curve for the external formulation.](figures/fig2-validation.png)

*Figure 2. Validation on the criterion my field accepts an IVIVC on. Panel a: predicted
against observed C<sub>max</sub>, one point per formulation, every point out of sample —
eleven leave-one-formulation-out refits plus the external formulation held out of every
fit, with its spread over three seeds. Panel b: the signed %PE those points compress onto
the identity line. Panel c: the external formulation's plasma curve, observed against
predicted. Concentrations are dose-normalised, in units of 10⁻³ per L.*

Everything below was produced by `run-experiment.py` on the machine described in
[Reproduce it](#reproduce-it). Total wall time for the full run: **25.78 min**.

---

## What this shows

| | measured | gate |
|---|---|---|
| External hold-out \|%PE\| C<sub>max</sub> | **1.08 ± 0.62**<sup>†</sup> | ≤ 15% |
| External hold-out \|%PE\| AUC | **0.31 ± 0.18** | ≤ 15% |
| Leave-one-formulation-out mean \|%PE\| C<sub>max</sub> | **1.50** (worst fold 4.60) | ≤ 10% |
| Leave-one-formulation-out mean \|%PE\| AUC | **0.31** (worst fold 0.90) | ≤ 10% |
| Linear probe R²<sub>CV</sub>, tortuosity | **0.847** | — |
| Linear probe R²<sub>CV</sub>, near-surface pore fraction | **0.762** | — |
| Linear probe R²<sub>CV</sub>, porosity | **0.715** | — |
| Encoder parameters | 126,539 | — |
| 720 micrographs generated in | 44.2 s (61.4 ms/image) | — |

External figures are mean ± SD over **three independent fits**, because a claim
about the *method* has the model as its unit of replication, not the sample.

**Reported as %PE, not R².** An in vitro–in vivo correlation is not accepted on R²;
it is accepted on percent prediction error for C<sub>max</sub> and AUC against fixed
thresholds. R² appears nowhere in the acceptance path here.

And the result I did not expect, which is the most useful thing in the repo:

> The model clears the acceptance gate by roughly a factor of ten, **and its
> C<sub>max</sub> gradient still moves the wrong way relative to the true
> mechanism.** Controlling for porosity and tortuosity, the true
> dC<sub>max</sub>/d(near-surface pore fraction) correlates **+0.889** with that
> descriptor, while the model's burst-band gradient correlates **−0.667**. Matching
> an endpoint to 1% does not buy you a correct derivative.

---

## Why it might be wrong

### The unit of replication

Stated first because it changes the numbers.

- A **%PE is a claim about a formulation**, so images are aggregated to one observed
  and one predicted endpoint per formulation before the error is taken. Image-level
  %PE is reported too, but it answers a different question and is not what an
  acceptance gate is about.
- A claim about the **method** has the **model/seed** as its unit, which is why the
  headline external number is a mean ± SD over three independent fits.

The noise sweep shows why this is not pedantry. A log-normal batch factor is applied
to each plasma curve — variability the micrograph cannot possibly encode — and the
model is refit at each level:

| injected batch CV | formulation-level %PE C<sub>max</sub> | image-level \|%PE\| C<sub>max</sub> |
|---|---|---|
| 0% | −1.24 | 3.51 |
| 3% | +1.16 | 5.35 |
| 5% | +0.88 | 6.54 |
| 10% | +4.85 | **14.54** |

At 10% injected variability the same model looks comfortable on one unit and
marginal on the other. Nothing changed but the unit.

### What the simulator is, and is not

- **The data are synthetic.** Every micrograph is procedural and every plasma curve
  comes from a forward model I wrote. A %PE of 1.08% is a statement about the
  determinism of that simulator, not about clinical predictability; there is no
  biological variability in the ground truth unless the noise sweep puts it there.
- **The simulator does model**: a thresholded Gaussian-random-field pore space with
  per-image measured porosity, tortuosity, near-surface pore fraction and specific
  surface; Fickian matrix release with D<sub>eff</sub> = φ/τ; a near-surface burst
  term; and one-compartment disposition by convolution with a unit-impulse response.
- **The simulator does not model**: dissolution of the drug itself, matrix erosion or
  swelling, pH or hydrodynamics, first-pass metabolism, absorption-rate limitation,
  or between-subject PK variability.
- **2-D, 64×64.** The porosity floor of φ ≥ 0.55 is forced by percolation in two
  dimensions and would not be needed in three — see
  [the two physics facts](#the-two-physics-facts-that-constrain-the-generator).
- **The tortuosity label is biased low** by roughly 10% at the estimator settings
  used, and carries 6.6% repeat noise, which caps any probe of it at R² ≈ 0.931.
- **Formulation 11 is a corner of the NOMINAL design** (φ = 0.70, L = 7.0 px) — but not
  a corner of the space the endpoint actually depends on, and an earlier draft claimed
  it made the external test an extrapolation. Measured: **90.0%** of formulation-11
  images fall inside the internal bounding box of (k_matrix, f_burst), **0.0%** fall
  outside the internal range of porosity or tortuosity, and only 8.3% exceed the
  internal k_matrix range — which the aggregation of 60 images to one %PE point then
  averages away. So the external hold-out is largely an interpolation in the two
  quantities that reach the ODE. Making it a real extrapolation is a one-line change to
  `NOMINAL_POROSITY` and a re-run; that is not done here.
- **Only 85.3% of the micrographs in the dataset span** the image, so for about one
  image in seven the connected-path assumption behind D<sub>eff</sub> = φ/τ is on
  weaker ground than for the other six.
- **The saliency result is a negative one** and I have not established which of the
  two candidate explanations holds — a different internal route to the same endpoint,
  or a gradient artefact of the encoder.
- **Endpoint-only inference is degenerate by construction**, which is published
  rather than mine, and
  [measured here](#degeneracy-is-measured-not-discovered) rather than discovered.

---

## Prior art, and what is different here

**To my knowledge no published work trains an image encoder against a *systemic*
pharmacokinetic endpoint through a differentiable mechanistic release ODE; the
nearest is Galata et al. 2023, which differs in that its endpoint is the in vitro
dissolution profile and its image-to-curve map is a direct regression rather than an
ODE.** That is a claim about what I could find, not about what exists. If the paper
is out there I would like the reference.

**Galata et al. 2023** (*International Journal of Pharmaceutics*) is that nearest
work: a CNN reads Raman chemical images of tablets and predicts the dissolution
profile directly — the first use of CNNs on chemical images for that task. Three
differences here: the endpoint is **systemic** (a plasma curve) rather than in
vitro; the loss **never sees the release profile** it is nonetheless forced to get
right; and the image-to-curve path runs through a **mechanistic ODE**, which is what
makes dC<sub>max</sub>/dpixel an exact derivative instead of an attribution
heuristic.

**Al-Baghdadi et al. 2026** (*Pharmaceutics*) applies Grad-CAM to a
dissolution-imaging CNN. That is post-hoc class-activation attribution over a
predictor; the gradient here is the analytic derivative of a pharmacokinetic
endpoint through the ODE that produced it.

**Grof and Štěpánek 2021** (*Computers and Chemical Engineering*) established that
very similar dissolution profiles can arise from different tablet internal
structures. I **measure** that non-uniqueness in this dataset rather than discover
it.

**Rivera and Vanneuville 2017** (*Annales Henri Lebesgue*, arXiv:1711.05012) proved
that the critical level for excursion-set percolation of a planar Gaussian field
with Gaussian covariance is zero: at level 0 — volume fraction 0.5 — there is **no**
unbounded component, and the excursion set percolates strictly **above** it. My
generator produces that field, which is why the porosity floor below is consistent
with the planar continuum result rather than a bug.

Two caveats on how far that carries. The theorem is a continuum result and my
measurement is a 64×64 four-connected non-periodic lattice, where the transition is a
soft ramp (0.40–0.55 spanning at φ = 0.55) rather than a step. So the floor is
*consistent with* the theorem; it is not the theorem applied.

---

## Reproduce it

Pinned, because both choices are measured rather than preferred:

- **Interpreter**: `/usr/local/bin/python3` — Python 3.13.0, torch 2.6.0, numpy
  2.4.2, matplotlib 3.10.1, on Darwin 25.5.0 arm64 (Apple M2 Pro). scikit-learn is
  installed there but its compiled extension is built for the wrong architecture and
  fails on import, so nothing in this repo uses it; probes and PCA go through numpy
  `lstsq` and SVD. See `requirements.txt`.
- **Device**: `cpu`. Not a default — a measurement. One optimiser step at batch 256,
  in the recorded run: **CPU 617.7 ms, MPS 1390.8 ms**, so MPS is 2.25× *slower*
  here. The release ODE is 288 sequential RK4 steps on very small tensors, which is
  kernel-launch-latency bound rather than arithmetic bound. That is the opposite of
  the conv-heavy case. `train.device_benchmark()` re-measures it on every run, and
  the absolute numbers move with machine load — re-measured while writing this, the
  same benchmark gave 241.9 ms and 763.9 ms. The ordering is what is stable.

```bash
/usr/local/bin/python3 -m pip install -r requirements.txt

/usr/local/bin/python3 run-experiment.py           # full run
/usr/local/bin/python3 run-experiment.py --quick   # smoke test

/usr/local/bin/python3 src/generator.py --measure  # percolation + label noise only
/usr/local/bin/python3 src/release.py              # integrator verification only
/usr/local/bin/python3 src/train.py                # guard self-test + device benchmark
/usr/local/bin/python3 src/saliency.py             # redo saliency from saved weights

bash figures/run-gate.sh                             # rebuild + gate every figure
/usr/local/bin/python3 figures/check-f22-f23-f24.py  # the three checks the gate omits
/usr/local/bin/python3 figures/build-explorer.py     # rebuild the interactive page
```

Measured wall times on the machine above, one run each:

| command | wall time |
|---|---|
| `run-experiment.py` | 25.78 min (recorded in `outputs/results.json`) |
| `run-experiment.py --quick` | 33 s |
| `src/generator.py --measure` | 21 s |
| `src/release.py` | 1.3 s |
| `src/train.py` | 16 s |
| `src/saliency.py` | 2 s |
| `figures/run-gate.sh` | 20 s |
| `figures/check-f22-f23-f24.py` | 3 s |
| `figures/build-explorer.py` | 0.1 s |

Two things to know before running anything:

- **`run-experiment.py` writes into `outputs/`, and `--quick` writes there too.** A
  smoke test therefore replaces the committed full-run `results.json` with 72-image
  numbers. Copy `outputs/` first if you want to keep them.
- **`outputs/arrays.npz` (9.4 MB) is not committed**; `results.json`,
  `explorer-data.json`, the seed-0 weights, the figures and the interactive page
  are. The figure scripts read `arrays.npz`, so run `run-experiment.py` once before
  `figures/run-gate.sh` in a fresh clone.

Everything downstream reads `outputs/results.json` and `outputs/arrays.npz`. No
figure and no page recomputes physics of its own, so nothing can display a number
the run did not produce.

---

## The interactive page

**[`formulation-explorer.html`](formulation-explorer.html)** — open the file; there
is nothing to build and nothing to serve.

Pick one of the twelve formulations, then scrub the realisation slider, which is
ordered by *measured* tortuosity. The micrograph, the observed curve and the
predicted curve all change, and the readout gives φ, τ, C<sub>max</sub> and AUC
observed against predicted, and the two %PE values — so the acceptance number in the
table above is one you can watch move. The **plasma twin** toggle overlays the
nearest plasma-indistinguishable structure from a *different* formulation, which is
the degeneracy result made tangible rather than asserted.

Self-contained: no CDN, no external fetch, no build step. Every micrograph is
inlined from the measured data. Opened in a browser it issues zero resource
requests, and it is theme-aware and responsive.

---

## Supervision, enforced, not intended

The loss never receives the batch. It receives a `SupervisionGuard`, a read-only
view that raises on any key but the plasma curve. The in-vitro release profile and
the true ODE constants are carried *inside* the guard on purpose, so that reaching
for them fails loudly instead of quietly improving the numbers.

A check that cannot fire reads exactly like a check that passed, so the guard is
tested rather than trusted. `run-experiment.py` aborts before training if it does
not raise:

```
supervision guard: blocked ['descriptors', 'params_true', 'release_obs'],
                   allowed ['plasma_obs'] -> PASS
```

---

## The bug the integrator check caught

RK4 gives you the weighted slope estimate `(k1 + 2k2 + 2k3 + k4)/6` for free, and
recording *that* as the release rate is the natural thing to do. It is wrong: it
returns the mean rate over the step rather than the rate at the node. For a term
decaying at rate *k* the two differ by about *k*·dt/2, which at k<sub>burst</sub> =
1.2 h⁻¹ and dt = 0.25 h is a 14% deficit on the burst term.

The symptom was a **7.1% AUC error that no amount of training removed** — %PE for
AUC sat at 7.11% at epoch 25 and 7.13% at epoch 400 while C<sub>max</sub> converged
normally. It looked exactly like a model limitation, and I would have reported it as
one. `release.verify_integrator` compares RK4 against the closed-form solution of
the same ODE on every run, and that is what found it:

| | before | after |
|---|---|---|
| max relative rate error | 1.331e-01 | 1.804e-04 |
| max relative C<sub>max</sub> error | 1.286e-01 | 5.744e-05 |
| max relative AUC error | 7.111e-02 | **3.548e-05** |

The fix is three lines. Finding it needed a ground truth to check against, which is
the argument for keeping a closed-form solution next to a learned one.

---

## The two physics facts that constrain the generator

![Spanning fraction of the pore phase against target porosity for three correlation lengths, with the porosity floor marked; and measured tortuosity with its realisation spread at fixed generator settings.](figures/fig1-percolation.png)

*Figure 1. Panel a: the pore phase of a 2-D thresholded Gaussian random field does not
span the image at drug-relevant porosity, which is what forces the floor at φ = 0.55.
Panel b: at fixed generator settings, tortuosity varies by 6–21% CV from realisation to
realisation, which is why it is measured per image and never read off the settings.*

### 1. A 2-D thresholded-GRF pore space does not percolate at realistic porosity

Measured spanning fraction, 20 seeds per cell, 64×64:

| φ | L=2 | L=4 | L=6 |
|---|---|---|---|
| 0.20 | 0.00 | 0.00 | 0.00 |
| 0.40 | 0.15 | 0.10 | 0.20 |
| 0.50 | 0.55 | 0.40 | 0.40 |
| 0.55 | 0.85 | 0.70 | 0.55 |
| 0.60 | 0.95 | 0.80 | 0.85 |
| 0.70 | 1.00 | 0.95 | 1.00 |

The transition sits at φ ≈ 0.5, which is the planar result of Rivera and Vanneuville,
not an artefact of my code.

**Decision: I pin the generator to φ ≥ 0.55** and say so, rather than switch to a
Higuchi surface-area law. The reason is that the surface-area law needs no connected
path and therefore has no tortuosity in it, and tortuosity is the one emergent
descriptor I want the endpoint to depend on. The cost of the decision is stated
rather than hidden: even above the floor, **only 85.3% of the micrographs in the
dataset actually span**, so for about one image in seven the Fickian
D<sub>eff</sub> = φ/τ law is on weaker ground than for the other six.

**This constraint is dimensional, not physical.** In three dimensions the
percolation threshold is far lower and a real porous matrix percolates at realistic
porosity. A 2-D generator is a computational convenience here, and the floor is the
price of it.

### 2. Tortuosity is emergent, not a knob

At fixed generator settings the realisation-to-realisation spread is CV
**6.2–21.4%**, measured over 12 realisations in each of six (L, φ) cells. Every
probe, plot and physics term therefore uses the **measured per-image** tortuosity.
The requested setting is never used as a label anywhere in this repo.

There is a second, quieter number that matters more for reading the probe result.
The random-walk estimator has its own repeat noise on a *fixed* image:

| walkers × steps | τ | CV |
|---|---|---|
| 128 × 1000 | 1.520 | 9.3% |
| **256 × 2000** (used for labels) | 1.567 | **6.6%** |
| 512 × 4000 | 1.688 | 0.9% |
| 2048 × 16000 | 1.751 | 1.5% |

Two consequences I state rather than gloss. The estimator is **biased low** at the
label setting — about 10% below the converged value — though the bias is common-mode,
since the same measured τ builds the ground truth *and* scores the probe. And the
6.6% noise puts a ceiling on any probe: with the observed label variance, no
read-out of tortuosity can exceed **R² ≈ 0.931**. The measured 0.847 should be read
against that ceiling, not against 1.0.

---

> <sup>†</sup> **What the ± is over.** `train.fit(seed=s)` sets `torch.manual_seed`, which
> varies initialisation and batch order; `generate_dataset(seed_base=10000)` is fixed and
> so is the internal/external split. The three replicates therefore share all 720 images,
> and the SD is over optimiser noise with the dataset held constant (seeds 0/1/2 give
> +0.243, +1.282, +1.712). This section of the README argues that a claim about the
> *method* has the model as its unit of replication; a dataset-level SD would need a data
> seed threaded through `generate_dataset`, and is **not measured here**.

## What the latent kept that the loss never asked for

![Measured against predicted tortuosity from a linear probe on the frozen latent, and cross-validated R-squared for four descriptors against the shuffled-target control band.](figures/fig3-probes.png)

*Figure 3. Panel a: tortuosity — the one descriptor the generator does not control — read
linearly out of a latent trained only against a plasma curve. Panel b: all four
descriptors against the shuffled-target control, so each R² is read against its floor.*

Linear probes (numpy `lstsq`, 5-fold cross-validated) on the frozen 8-dimensional
latent, against per-image **measured** descriptors:

| descriptor | R²<sub>CV</sub> | shuffled-target control |
|---|---|---|
| tortuosity | **0.847** | −0.021 |
| near-surface pore fraction | **0.762** | +0.015 |
| porosity | **0.715** | −0.014 |
| specific surface | 0.393 | −0.009 |

The loss mentions none of these — but "the loss never asked for it" needs a sharper null
than a shuffled target, and the shuffled control is the wrong one. The plasma curve here
is a deterministic function of exactly two numbers, k_matrix = 0.9·φ/τ + 0.005 and
f_burst = 0.35·surf (K_BURST is constant across all 720 images). A probe on **those two
sufficient statistics alone** already recovers tortuosity at R²_CV **0.829** against the
latent's 0.847, and near-surface pore fraction at **1.000** against the latent's 0.762 —
the latent is *worse* than the endpoint-implied value there.

So the shuffled control is the floor for "any signal at all", not for "signal the endpoint
did not demand". Against the right floor the excess is **+0.018** for tortuosity,
**+0.102** for porosity, **+0.112** for specific surface, and **negative** for
near-surface pore fraction. The defensible statement is narrower and still a result: *the
latent retains the endpoint-sufficient statistics, plus roughly 0.10 R² of porosity and
specific surface it was never required to keep.* `degeneracy.py` already records why —
the map depends on φ and τ only through their ratio. The latent's variance concentrates hard — effective rank
**1.68** of 8 dimensions, with 3 components holding 99% — which is what you would
expect when only three numbers reach the ODE.

Note that porosity is exact by construction in the generator while tortuosity is
emergent, and the probe recovers the emergent one *better*. I would not have
predicted that.

---

## Saliency: two different claims, one passes and one fails

![dCmax/dpixel overlaid on a micrograph with the burst band marked; the share of gradient falling in that band for the trained model against an untrained control; and the model's band gradient against the true sensitivity, both as residuals.](figures/fig4-saliency.png)

*Figure 4. Panel a: the top decile of |dC<sub>max</sub>/dpixel| on the micrograph, against
the near-surface band the forward physics uses. Panel b: the trained model concentrates
1.45× the uniform null in that band; an untrained network with the same architecture and
seed manages 1.08×. Panel c: within the band, the model's gradient falls where the true
sensitivity rises.*

dC<sub>max</sub>/dpixel exists as an exact derivative here. Two questions can be
asked of it, and they are not the same question.

**Does it point at the right region?** Yes. The burst in the forward physics is set
by the pore fraction in the top 8 of 64 rows, so a uniform gradient would put 0.125
of its mass there. The trained model puts **0.181 (1.45× the null)**; an untrained
network with the same architecture and seed puts 0.135 (1.08×). The control matters,
because an untrained convolutional stack already imposes structure on its own input
gradients.

**Does it respond the right way within that region?** No. Perturbing the measured
near-surface pore fraction and pushing it back through the same forward physics
gives the true dC<sub>max</sub>/d(surf) for every image. Controlling for porosity and
tortuosity:

| | partial correlation with near-surface pore fraction |
|---|---|
| true dC<sub>max</sub>/d(surf) | **+0.889** |
| model burst-band \|dC<sub>max</sub>/dx\| | **−0.667** |
| model vs true | −0.577 |

The signs disagree. Three traps were live in getting to that number and all three
are handled in `saliency.py` rather than argued away: a *share* is a ratio and can
move opposite to its numerator (both are reported); porosity, tortuosity and
near-surface pore fraction are mutually correlated (the partial correlation is
reported alongside the marginal); and "points at the right place" is a different
claim from "responds the right way".

I take this as the repo's main result rather than an embarrassment. A differentiable
chain that clears a regulatory-style acceptance gate with a tenfold margin can still
have local sensitivities that anticorrelate with the mechanism that generated its
own training data — and the only reason I can say so is that the ground-truth physics
was available to check against. Outside a simulator it would not have been.

---

## Degeneracy is measured, not discovered

![Formulation-level and image-level %PE against injected batch variability, and the worst plasma-indistinguishable pair of structures.](figures/fig5-limits.png)

*Figure 5. Panel a: the two units of replication under injected batch-to-batch
variability the micrograph cannot encode — formulation-level %PE averages it out,
image-level %PE tracks it. Panel b: the worst cross-formulation pair whose plasma curves
agree to within 1%.*

Grof and Štěpánek showed that different internal structures can give the same
dissolution profile. My endpoint is one step further downstream than dissolution, so
the ambiguity can only be wider. In this dataset, of 237,600 cross-formulation image
pairs, **3,910 (1.65%) have plasma curves agreeing to within 1%**. Among those pairs
tortuosity differs by a median of 6.0% and by up to **28.8%**.

The worst case: one image with τ = 1.91, φ = 0.559 and another with τ = 2.55,
φ = 0.711 — a 33% difference in tortuosity and a 27% difference in porosity — produce
plasma curves **0.80% apart**. No endpoint-only method can separate those two
structures, this one included.

---

## Figures

Five figures, each a matplotlib script that reads `outputs/results.json` and
`outputs/arrays.npz` and recomputes nothing. They are gated rather than eyeballed:
F16, F27, F17 and F26a at 0 findings, F26b and F28 at 2/2, with the verbatim gate
output in [`figures/gate-report.txt`](figures/gate-report.txt). Greyscale
separation, WCAG contrast and size variation are computed separately, because
`figure_qc` does not compute them —
[`figures/check-f22-f23-f24.py`](figures/check-f22-f23-f24.py), output in
[`figures/checks-report.txt`](figures/checks-report.txt).

[`figures/README.md`](figures/README.md) records what the gate changed and what it
did not, including the one advisory it raises that is wrong and is not obeyed.

---

## Layout

```
src/generator.py    procedural micrographs; measures every descriptor per image
src/release.py      release ODE (RK4), disposition convolution, integrator check
src/encoder.py      126,539-parameter CNN: image -> latent -> ODE constants
src/train.py        SupervisionGuard, plasma-only loss, device benchmark
src/validate.py     %PE, leave-one-formulation-out, external hold-out, gates
src/probes.py       cross-validated linear probes on the frozen latent
src/saliency.py     dCmax/dpixel, controls, and the mechanism-agreement check
src/degeneracy.py   measuring the known non-uniqueness
run-experiment.py   the whole chain -> outputs/results.json
figures/            five gated matplotlib figures + the page builder
formulation-explorer.html   the interactive page, built from the measured data
requirements.txt    the pinned interpreter and the three packages it needs
```

---

## Licence and author

MIT. Copyright (c) 2026 Harshvardhan Modh.
[hbmodh@gmail.com](mailto:hbmodh@gmail.com) · ORCID
[0000-0001-7651-337X](https://orcid.org/0000-0001-7651-337X) · GitHub
[@Harsh9005](https://github.com/Harsh9005)
