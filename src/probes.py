"""
Linear probes on the frozen latent, for factors the loss never saw.

The loss is defined on the plasma curve. Nothing in it mentions porosity,
tortuosity, near-surface pore fraction or specific surface. If a linear read-out of
the frozen latent recovers them anyway, the encoder has kept structural information
that the endpoint did not demand -- which is the checkable version of the claim
people make about representations learned under a distant objective.

Two rules I hold myself to here.

Probes are cross-validated. An in-sample R-squared on an 8-dimensional latent with
hundreds of samples is close to free, so the number I report is held out. I print
the in-sample value next to it so the gap is visible.

Probes are scored against the MEASURED per-image descriptor, never against the
generator's requested setting. For porosity those two coincide by construction; for
tortuosity they do not, and the difference is large enough that using the requested
value would flatter the result.

Solved with numpy `lstsq` throughout. scikit-learn is installed on the pinned
interpreter but its compiled extension is built for the wrong architecture and
fails on import, so it is not used anywhere in this repo.
"""

from __future__ import annotations

import numpy as np


def _design(Z: np.ndarray) -> np.ndarray:
    return np.column_stack([Z, np.ones(len(Z))])


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def linear_probe(Z: np.ndarray, y: np.ndarray, n_folds: int = 5,
                 seed: int = 0) -> dict:
    """Ordinary least squares from latent to a scalar factor, with k-fold CV."""
    Z = np.asarray(Z, float)
    y = np.asarray(y, float)
    keep = np.isfinite(y)
    Z, y = Z[keep], y[keep]

    A = _design(Z)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r2_in = _r2(y, A @ coef)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    folds = np.array_split(order, n_folds)
    preds = np.empty_like(y)
    for f in folds:
        tr = np.setdiff1d(order, f, assume_unique=False)
        c, *_ = np.linalg.lstsq(A[tr], y[tr], rcond=None)
        preds[f] = A[f] @ c
    r2_cv = _r2(y, preds)

    return {"r2_cv": float(r2_cv), "r2_in_sample": float(r2_in),
            "n": int(len(y)), "n_folds": n_folds,
            "latent_dim": int(Z.shape[1]), "predictions": preds}


def probe_all(Z: np.ndarray, descriptors: np.ndarray, names, n_folds: int = 5,
              seed: int = 0, verbose: bool = True) -> dict:
    """Run one probe per measured descriptor."""
    out = {}
    if verbose:
        print(f"  linear probes on the frozen {Z.shape[1]}-d latent "
              f"({n_folds}-fold CV, numpy lstsq)")
    for j, name in enumerate(names):
        r = linear_probe(Z, descriptors[:, j], n_folds=n_folds, seed=seed)
        out[name] = {k: v for k, v in r.items() if k != "predictions"}
        out[name]["_predictions"] = r["predictions"]
        if verbose:
            print(f"    {name:22s} R2_cv {r['r2_cv']:6.3f}   "
                  f"(in-sample {r['r2_in_sample']:6.3f})")
    return out


def effective_rank(Z: np.ndarray, threshold: float = 0.99) -> dict:
    """How many latent directions carry the variance, by SVD of the centred latent.

    A latent that collapses to the three ODE constants would show a sharp elbow at
    three; anything above that is capacity the endpoint did not force it to use.
    """
    Zc = np.asarray(Z, float) - np.asarray(Z, float).mean(0, keepdims=True)
    s = np.linalg.svd(Zc, compute_uv=False)
    var = s ** 2
    frac = var / var.sum()
    cum = np.cumsum(frac)
    n_needed = int(np.searchsorted(cum, threshold) + 1)
    entropy = float(-np.sum(frac * np.log(frac + 1e-300)))
    return {"singular_values": s.tolist(),
            "variance_fraction": frac.tolist(),
            "n_components_for_%.2f" % threshold: n_needed,
            "effective_rank": float(np.exp(entropy))}


def shuffle_control(Z: np.ndarray, y: np.ndarray, n_folds: int = 5,
                    seed: int = 0) -> dict:
    """The same probe against a shuffled target. This is the floor an R-squared
    has to beat before it means anything; with 8 predictors it is near zero but
    not exactly zero, and quoting it makes the real number readable."""
    rng = np.random.default_rng(seed + 991)
    y_shuf = np.asarray(y, float).copy()
    rng.shuffle(y_shuf)
    r = linear_probe(Z, y_shuf, n_folds=n_folds, seed=seed)
    return {"r2_cv": r["r2_cv"], "r2_in_sample": r["r2_in_sample"]}


def sufficient_statistic_control(descriptors: np.ndarray, names, n_folds: int = 5,
                                 seed: int = 0) -> dict:
    """The floor that a shuffled target does NOT give you.

    A shuffled target answers "is there any signal at all". It does not answer the
    question the latent-probe section actually asks, which is whether the latent kept
    anything the ENDPOINT did not already require.

    The plasma curve here is a deterministic function of exactly two numbers --
    k_matrix = 0.9*phi/tau + 0.005 and f_burst = 0.35*surf (K_BURST is constant across
    the dataset). Any descriptor those two determine is one the loss demanded, not one
    the latent chose to keep. So the honest floor for "R-squared in excess of what the
    endpoint required" is a probe on the sufficient statistics themselves.

    Measured on the shipped dataset, this floor recovers tortuosity at 0.829 against the
    latent's 0.847, and near-surface pore fraction at 1.000 against the latent's 0.762 --
    i.e. the latent is WORSE than the endpoint-implied value for that one. Reporting the
    latent numbers against the shuffled control alone overstates the result.
    """
    from release import mechanistic_params

    phi, tau, surf = descriptors[:, 0], descriptors[:, 1], descriptors[:, 2]
    k_m, _k_b, f_b = mechanistic_params(phi, tau, surf)
    S = np.column_stack([k_m, f_b])          # the two sufficient statistics
    return {name: linear_probe(S, descriptors[:, j], n_folds=n_folds, seed=seed)["r2_cv"]
            for j, name in enumerate(names)}
