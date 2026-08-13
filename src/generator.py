"""
Procedural porous-matrix micrographs, with every descriptor MEASURED per image.

I generate a 2-D pore space by thresholding a Gaussian random field at the quantile
that puts the pore fraction exactly where I asked for it. That gives me a structure
whose porosity I control by construction and whose *transport* properties I do not:
tortuosity, near-surface pore fraction and specific surface all fall out of the
realisation. Those emergent quantities are what the encoder is later probed against.

Two facts about this construction drove design decisions, and both are measured by
`percolation_table()` and `label_noise_table()` in this file rather than asserted:

1.  A 2-D thresholded-GRF pore space does not percolate at drug-relevant porosity.
    Below the 2-D level-set threshold the pore phase is a set of disconnected lakes,
    so a transport law of the form D_eff = phi / tau is meaningless -- there is no
    spanning path for a molecule to take. I therefore pin every formulation to
    phi >= PORE_FLOOR and print the spanning fraction that forces it. The alternative
    (a Higuchi surface-area law that needs no connected path) is a legitimate escape
    but would decouple release from tortuosity, which is the one emergent descriptor
    I want the endpoint to depend on.

2.  Tortuosity is emergent, not a knob. At fixed (phi, correlation length) the
    realisation-to-realisation spread is tens of percent. Every probe, every plot and
    every physics term in this repo uses the per-image MEASURED tortuosity. The
    requested generator setting is never used as a label.

Run this file directly to reproduce both measurements:

    /usr/local/bin/python3 src/generator.py --measure
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, asdict

import numpy as np

# ---------------------------------------------------------------------------
# Geometry and generator constants
# ---------------------------------------------------------------------------

GRID = 64                 # pixels per side; one micrograph is GRID x GRID
SURFACE_DEPTH = 8         # rows counted as "near-surface" -> drives the burst term
PORE_FLOOR = 0.55         # hard floor on porosity, set by the percolation measurement
                          # in percolation_table(). Do not lower it without re-running
                          # that measurement -- below it the pore phase stops spanning.

#: Random-walk settings used for the per-image tortuosity label. `label_noise_table()`
#: measures what this estimator's own repeat noise is, so the probe R-squared can be
#: read against a known label-noise floor rather than against 1.0.
TAU_WALKERS = 256
TAU_STEPS = 2000

#: 12 formulations = 3 nominal porosities x 4 nominal correlation lengths.
#: Nominal porosity is chosen so that the per-batch jitter below never crosses
#: PORE_FLOOR. Formulation index 11 is the external hold-out (a corner of the
#: design, so the external test is an extrapolation rather than an interpolation).
NOMINAL_POROSITY = (0.57, 0.63, 0.70)
NOMINAL_CORR_LEN = (2.0, 3.5, 5.0, 7.0)
POROSITY_JITTER = 0.02    # batch-to-batch manufacturing variability, uniform +/-
CORR_LEN_JITTER = 0.06    # relative, uniform +/-

FORMULATIONS = [(phi, L) for phi in NOMINAL_POROSITY for L in NOMINAL_CORR_LEN]
EXTERNAL_FORMULATION = 11  # (phi=0.70, L=7.0)


# ---------------------------------------------------------------------------
# Field construction
# ---------------------------------------------------------------------------

def grf(n: int = GRID, corr_len: float = 6.0, rng: np.random.Generator | None = None):
    """Gaussian random field on an n x n periodic grid, by FFT filtering of white noise.

    `corr_len` is the Gaussian filter width in pixels; larger values give coarser,
    more connected pore structures. The field is returned standardised so that the
    quantile threshold in `threshold_to_porosity` is comparable across corr_len.
    """
    rng = rng or np.random.default_rng()
    white = rng.standard_normal((n, n))
    kx = np.fft.fftfreq(n)[:, None]
    ky = np.fft.fftfreq(n)[None, :]
    k2 = kx ** 2 + ky ** 2
    filt = np.exp(-0.5 * (2 * np.pi) ** 2 * corr_len ** 2 * k2)
    f = np.fft.ifft2(np.fft.fft2(white) * filt).real
    f -= f.mean()
    s = f.std()
    return f / (s if s > 0 else 1.0)


def threshold_to_porosity(f: np.ndarray, phi: float) -> np.ndarray:
    """Level-set threshold placed at the `phi` quantile, so pore fraction == phi.

    Returns a boolean array, True = pore. Porosity is therefore exact by
    construction; it is the one descriptor in this repo that is not emergent.
    """
    return f <= np.quantile(f, phi)


# ---------------------------------------------------------------------------
# Measured descriptors
# ---------------------------------------------------------------------------

def percolates(pore: np.ndarray):
    """Flood-fill from the left edge. Does the pore phase reach the right edge?

    Non-periodic on purpose: this is the question a molecule leaving a matrix
    actually faces. Returns (spans: bool, visited mask).
    """
    n = pore.shape[0]
    seen = np.zeros_like(pore, dtype=bool)
    stack = [(i, 0) for i in range(n) if pore[i, 0]]
    for s in stack:
        seen[s] = True
    while stack:
        i, j = stack.pop()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < n and 0 <= b < n and pore[a, b] and not seen[a, b]:
                seen[a, b] = True
                stack.append((a, b))
    return bool(seen[:, -1].any()), seen


def tortuosity_randomwalk(pore: np.ndarray,
                          n_walk: int = TAU_WALKERS,
                          n_step: int = TAU_STEPS,
                          rng: np.random.Generator | None = None) -> float:
    """Blind-ant random walk on the pore lattice; tau = n_step / MSD.

    A free 2-D walker of unit step has MSD = n_step, so the ratio is the
    tortuosity factor by which the pore network slows diffusion. Blocked moves
    are rejected (the walker stays put), which is the standard blind-ant rule.
    The lattice is periodic here so a walker in a large connected cluster is not
    artificially confined by the image border.
    """
    rng = rng or np.random.default_rng()
    n = pore.shape[0]
    idx = np.argwhere(pore)
    if len(idx) == 0:
        return float("nan")
    start = idx[rng.integers(0, len(idx), n_walk)]
    pos = start.astype(np.int32).copy()
    unwrapped = start.astype(np.float64).copy()
    moves = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.int32)
    for _ in range(n_step):
        m = moves[rng.integers(0, 4, n_walk)]
        cand = (pos + m) % n
        ok = pore[cand[:, 0], cand[:, 1]]
        pos[ok] = cand[ok]
        unwrapped[ok] += m[ok]
    msd = float(np.mean(np.sum((unwrapped - start) ** 2, axis=1)))
    return n_step / msd if msd > 0 else float("nan")


def near_surface_pore_fraction(pore: np.ndarray, depth: int = SURFACE_DEPTH) -> float:
    """Pore fraction in the top `depth` rows -- the band that empties as a burst."""
    return float(pore[:depth, :].mean())


def specific_surface(pore: np.ndarray) -> float:
    """Pore-solid interface length per unit area, from 4-neighbour boundary counting."""
    n = pore.shape[0]
    horiz = int((pore[:, :-1] != pore[:, 1:]).sum())
    vert = int((pore[:-1, :] != pore[1:, :]).sum())
    return (horiz + vert) / float(n * n)


@dataclass
class Descriptors:
    """Everything measured from one micrograph. No requested value is stored here."""
    porosity: float
    tortuosity: float
    surface_pore_fraction: float
    specific_surface: float
    spans: bool

    def as_vector(self) -> np.ndarray:
        return np.array([self.porosity, self.tortuosity,
                         self.surface_pore_fraction, self.specific_surface], float)


DESCRIPTOR_NAMES = ("porosity", "tortuosity", "surface_pore_fraction", "specific_surface")


def measure(pore: np.ndarray, rng: np.random.Generator) -> Descriptors:
    """Measure every descriptor from the image itself."""
    spans, _ = percolates(pore)
    return Descriptors(
        porosity=float(pore.mean()),
        tortuosity=float(tortuosity_randomwalk(pore, rng=rng)),
        surface_pore_fraction=near_surface_pore_fraction(pore),
        specific_surface=specific_surface(pore),
        spans=spans,
    )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def generate_dataset(n_per_formulation: int = 60, seed_base: int = 10_000,
                     verbose: bool = True):
    """Build the full image set with per-image measured descriptors.

    Each image gets its own seeded generator, so any single image can be
    regenerated in isolation from (formulation index, replicate index).
    """
    images, formulation_ids, rows, spans = [], [], [], []
    requested = []
    t0 = time.perf_counter()
    for fi, (phi_nom, l_nom) in enumerate(FORMULATIONS):
        for k in range(n_per_formulation):
            rng = np.random.default_rng(seed_base * fi + k)
            phi_req = float(np.clip(phi_nom + rng.uniform(-POROSITY_JITTER, POROSITY_JITTER),
                                    PORE_FLOOR, 0.95))
            l_req = float(l_nom * (1.0 + rng.uniform(-CORR_LEN_JITTER, CORR_LEN_JITTER)))
            field = grf(GRID, l_req, rng)
            pore = threshold_to_porosity(field, phi_req)
            d = measure(pore, rng)
            if not np.isfinite(d.tortuosity):
                continue
            images.append(pore.astype(np.float32))
            formulation_ids.append(fi)
            rows.append(d.as_vector())
            spans.append(d.spans)
            requested.append((phi_req, l_req))
    dt = time.perf_counter() - t0
    if verbose:
        print(f"  generated {len(images)} micrographs across {len(FORMULATIONS)} "
              f"formulations in {dt:.1f} s ({dt / max(len(images), 1) * 1e3:.1f} ms/image)")
    return {
        "images": np.stack(images)[:, None],            # (N, 1, GRID, GRID)
        "formulation": np.array(formulation_ids, int),
        "descriptors": np.stack(rows).astype(np.float64),  # (N, 4) MEASURED
        "spans": np.array(spans, bool),
        "requested": np.array(requested, float),        # (N, 2) kept only for the record
        "seconds": dt,
    }


# ---------------------------------------------------------------------------
# The two physics measurements
# ---------------------------------------------------------------------------

def percolation_table(porosities=(0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70),
                      corr_lens=(2.0, 4.0, 6.0), n_seed: int = 20, verbose: bool = True):
    """Spanning fraction of the pore phase versus porosity. This sets PORE_FLOOR."""
    table = {}
    if verbose:
        print(f"  spanning fraction, {n_seed} seeds per cell, {GRID}x{GRID}")
        print(f"  {'phi':>6} | " + " | ".join(f"L={L:<4.1f}" for L in corr_lens))
    for phi in porosities:
        row = []
        for L in corr_lens:
            hits = 0
            for s in range(n_seed):
                rng = np.random.default_rng(int(1000 * L) + s)
                pore = threshold_to_porosity(grf(GRID, float(L), rng), phi)
                hits += percolates(pore)[0]
            row.append(hits / n_seed)
        table[f"{phi:.2f}"] = {f"{L:.1f}": v for L, v in zip(corr_lens, row)}
        if verbose:
            print(f"  {phi:6.2f} | " + " | ".join(f"{v:6.2f}" for v in row))
    return table


def label_noise_table(cells=((4.0, 0.57), (4.0, 0.63), (4.0, 0.70),
                            (7.0, 0.57), (7.0, 0.63), (7.0, 0.70)),
                      n_seed: int = 12, verbose: bool = True):
    """Realisation spread of tortuosity at FIXED generator settings.

    This is the number that makes tortuosity a measured label rather than a knob:
    the coefficient of variation here is variance the encoder could never explain
    from the requested setting, only from the image.
    """
    out = {}
    if verbose:
        print(f"  tortuosity spread at fixed (L, phi), {n_seed} realisations per cell")
    for L, phi in cells:
        taus = []
        for s in range(n_seed):
            rng = np.random.default_rng(7000 + 97 * s + int(10 * L))
            pore = threshold_to_porosity(grf(GRID, float(L), rng), phi)
            taus.append(tortuosity_randomwalk(pore, rng=rng))
        taus = np.asarray(taus, float)
        cv = float(np.nanstd(taus) / np.nanmean(taus))
        out[f"L{L:.1f}_phi{phi:.2f}"] = {
            "mean": float(np.nanmean(taus)), "sd": float(np.nanstd(taus)), "cv": cv}
        if verbose:
            print(f"    L={L:.1f} phi={phi:.2f}: tau = {np.nanmean(taus):6.3f} "
                  f"+/- {np.nanstd(taus):5.3f}  (CV = {cv * 100:4.1f}%)")
    return out


def estimator_noise(n_repeat: int = 5, verbose: bool = True):
    """Repeat noise of the tortuosity ESTIMATOR itself on ONE fixed image.

    Separates estimator noise (this) from realisation spread (label_noise_table).
    Only the second is structure; the first is a floor on any probe R-squared.
    """
    rng = np.random.default_rng(11)
    pore = threshold_to_porosity(grf(GRID, 6.0, rng), 0.63)
    out = {}
    if verbose:
        print("  tortuosity estimator repeat noise on ONE fixed image")
    for nw, ns in ((128, 1000), (TAU_WALKERS, TAU_STEPS), (512, 4000), (2048, 16000)):
        vals = [tortuosity_randomwalk(pore, nw, ns, np.random.default_rng(50 + k))
                for k in range(n_repeat)]
        m, sd = float(np.mean(vals)), float(np.std(vals))
        out[f"{nw}x{ns}"] = {"mean": m, "sd": sd, "cv": sd / m if m else float("nan")}
        tag = "  <- used for labels" if (nw, ns) == (TAU_WALKERS, TAU_STEPS) else ""
        if verbose:
            print(f"    walkers={nw:5d} steps={ns:6d}: tau = {m:6.3f} +/- {sd:5.3f}"
                  f"  (CV = {sd / m * 100:4.1f}%){tag}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--measure", action="store_true",
                    help="re-measure percolation and tortuosity label noise")
    ap.add_argument("--out", default=None, help="write the measurements to this JSON path")
    a = ap.parse_args()
    if a.measure:
        print("percolation of the 2-D thresholded-GRF pore phase")
        perc = percolation_table()
        print()
        lab = label_noise_table()
        print()
        est = estimator_noise()
        print(f"\nPORE_FLOOR in this module is {PORE_FLOOR:.2f}.")
        payload = {"grid": GRID, "pore_floor": PORE_FLOOR,
                   "spanning_fraction": perc,
                   "tortuosity_realisation_spread": lab,
                   "tortuosity_estimator_noise": est}
        if a.out:
            with open(a.out, "w") as fh:
                json.dump(payload, fh, indent=2)
            print(f"wrote {a.out}")
    else:
        ap.print_help()
