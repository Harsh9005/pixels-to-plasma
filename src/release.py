"""
The differentiable half of the chain: release ODE -> disposition -> plasma curve.

Two pieces live here, and they are deliberately separate.

`mechanistic_params` is the FORWARD physics I use to build the dataset. It maps
measured structure to release-ODE constants and is never seen by the model or the
loss. It exists so the ground truth is known by construction.

`release_rate_rk4` and `disposition_matrix` are the INVERSE path the model trains
through. The encoder emits ODE constants, RK4 integrates the release ODE, and a
lower-triangular convolution with a unit-impulse disposition function turns the
in-vitro release rate into a plasma concentration-time curve. Every step is a torch
op, so d(Cmax)/d(pixel) exists.

Units: time in hours, amounts dose-normalised (dose = 1), volume in litres, so
concentrations are per-litre fractions of dose. Nothing here is calibrated to a
real drug -- the point is the gradient path, not the potency.
"""

from __future__ import annotations

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Sampling grid and disposition
# ---------------------------------------------------------------------------

N_STEPS = 288          # 288 x 0.25 h = 72 h
DT = 0.25              # h
K_EL = 0.15            # 1/h, first-order elimination
VOLUME = 10.0          # L, apparent volume of distribution

#: Forward-physics constants. These define the dataset's ground truth and are used
#: nowhere in training. They are surrogate values, not fitted to any compound.
K_MATRIX_GAIN = 0.9    # 1/h per unit of normalised effective diffusivity
K_MATRIX_FLOOR = 0.005  # 1/h, residual release from a fully blocked matrix
K_BURST = 1.2          # 1/h, near-surface band emptying rate
BURST_GAIN = 0.35      # fraction of dose released as burst, per unit surface pore fraction


def time_grid(n_steps: int = N_STEPS, dt: float = DT) -> np.ndarray:
    return np.arange(n_steps) * dt


def disposition_matrix(n_steps: int = N_STEPS, dt: float = DT,
                       k_el: float = K_EL, volume: float = VOLUME) -> np.ndarray:
    """Lower-triangular convolution matrix for a one-compartment unit-impulse response.

    The unit-impulse disposition function is the plasma curve after an instantaneous
    input of unit dose: c_delta(t) = exp(-k_el t) / V. Convolving the release RATE
    with it gives the plasma curve for any input profile, which is the standard
    IVIVC deconvolution relationship run forwards.

    Returned matrix D satisfies C = rate @ D.T with rate on the same grid.
    """
    t = time_grid(n_steps, dt)
    impulse = np.exp(-k_el * t) / volume
    idx = np.arange(n_steps)
    lag = np.clip(idx[:, None] - idx[None, :], 0, None)
    return np.where(idx[:, None] >= idx[None, :], impulse[lag], 0.0) * dt


# ---------------------------------------------------------------------------
# Forward physics -- dataset construction only
# ---------------------------------------------------------------------------

def mechanistic_params(porosity, tortuosity, surface_pore_fraction):
    """Structure -> release-ODE constants. Ground truth; never used in training.

    The matrix term is Fickian: the normalised effective diffusivity of a porous
    medium is porosity divided by tortuosity, and a first-order release constant
    scales with it. That law presumes a CONNECTED pore network, which is exactly
    why `generator.PORE_FLOOR` exists.

    The burst term is the near-surface band emptying at a fixed fast rate, with the
    burst fraction set by how much of that band is pore.
    """
    d_eff = np.asarray(porosity) / np.maximum(np.asarray(tortuosity), 1e-3)
    k_matrix = K_MATRIX_GAIN * d_eff + K_MATRIX_FLOOR
    k_burst = np.full_like(np.asarray(d_eff, float), K_BURST)
    f_burst = BURST_GAIN * np.asarray(surface_pore_fraction)
    return k_matrix, k_burst, f_burst


def release_rate_analytic(k_matrix, k_burst, f_burst,
                          n_steps: int = N_STEPS, dt: float = DT) -> np.ndarray:
    """Closed-form release rate for the two-population model, in numpy.

    Used to build the dataset and to verify the RK4 integrator that the model
    actually trains through.
    """
    t = time_grid(n_steps, dt)[None, :]
    k_m = np.atleast_1d(k_matrix)[:, None]
    k_b = np.atleast_1d(k_burst)[:, None]
    f_b = np.atleast_1d(f_burst)[:, None]
    return (1 - f_b) * k_m * np.exp(-k_m * t) + f_b * k_b * np.exp(-k_b * t)


# ---------------------------------------------------------------------------
# Inverse path -- differentiable, this is what the model trains through
# ---------------------------------------------------------------------------

def release_rate_rk4(params: torch.Tensor, n_steps: int = N_STEPS,
                     dt: float = DT) -> torch.Tensor:
    """Integrate the two-population release ODE with classical RK4.

    State s = (matrix fraction remaining, burst fraction remaining), with
        ds_matrix/dt = -k_matrix * s_matrix
        ds_burst /dt = -k_burst  * s_burst
    and the observable release rate is the negative total time derivative.

    `params` is (B, 3) = raw (k_matrix, k_burst, burst logit). k values are already
    positive when this is called; the burst fraction is squashed with a sigmoid so
    it stays in [0, 1] without a constraint on the encoder output.

    The recorded rate is the INSTANTANEOUS derivative at each grid node, taken
    before the step is applied. Recording the RK4 slope estimate instead -- the
    weighted average (k1 + 2k2 + 2k3 + k4)/6, which is the natural thing to reach
    for because it is already computed -- silently returns the mean rate over the
    interval rather than the rate at its left edge. For a term decaying at rate k
    the two differ by roughly k*dt/2, which at k_burst = 1.2 and dt = 0.25 h is a
    14% deficit on the burst term and about 7% on AUC. That version cost nothing in
    Cmax and could not be trained away; `verify_integrator` is what caught it.

    Returns (B, n_steps) release rate in fraction of dose per hour.
    """
    k_matrix = params[:, 0:1]
    k_burst = params[:, 1:2]
    f_burst = torch.sigmoid(params[:, 2:3])
    state = torch.cat([1 - f_burst, f_burst], dim=1)

    def rhs(s):
        return torch.cat([-k_matrix * s[:, 0:1], -k_burst * s[:, 1:2]], dim=1)

    rate = []
    for _ in range(n_steps):
        k1 = rhs(state)
        rate.append(-k1.sum(1, keepdim=True))       # instantaneous rate at t_i
        k2 = rhs(state + 0.5 * dt * k1)
        k3 = rhs(state + 0.5 * dt * k2)
        k4 = rhs(state + dt * k3)
        state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return torch.cat(rate, dim=1)


def plasma(params: torch.Tensor, disposition: torch.Tensor,
           n_steps: int = N_STEPS, dt: float = DT) -> torch.Tensor:
    """Release ODE convolved with the disposition function -> plasma curve (B, n_steps)."""
    return release_rate_rk4(params, n_steps, dt) @ disposition.T


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

def cmax(curve):
    """Peak plasma concentration. Works for torch or numpy."""
    if isinstance(curve, torch.Tensor):
        return curve.max(dim=-1).values
    return np.max(curve, axis=-1)


def auc(curve, dt: float = DT):
    """Area under the plasma curve by the trapezoidal rule."""
    if isinstance(curve, torch.Tensor):
        return (curve.sum(dim=-1) - 0.5 * (curve[..., 0] + curve[..., -1])) * dt
    return (curve.sum(axis=-1) - 0.5 * (curve[..., 0] + curve[..., -1])) * dt


def tmax(curve, dt: float = DT):
    """Time of peak plasma concentration, in hours."""
    if isinstance(curve, torch.Tensor):
        return curve.argmax(dim=-1).to(curve.dtype) * dt
    return np.argmax(curve, axis=-1) * dt


# ---------------------------------------------------------------------------
# Integrator verification
# ---------------------------------------------------------------------------

def verify_integrator(n: int = 64, seed: int = 0, verbose: bool = True) -> dict:
    """Check RK4 against the closed-form solution of the same ODE.

    If this drifts, every downstream %PE is measuring my integrator rather than my
    encoder, so it runs on every experiment.
    """
    rng = np.random.default_rng(seed)
    k_m = rng.uniform(0.005, 0.35, n)
    k_b = np.full(n, K_BURST)
    f_b = rng.uniform(0.0, 0.3, n)
    exact = release_rate_analytic(k_m, k_b, f_b)

    logit = np.log(f_b / (1 - f_b))
    p = torch.tensor(np.stack([k_m, k_b, logit], 1), dtype=torch.float64)
    got = release_rate_rk4(p).numpy()

    abs_err = float(np.abs(got - exact).max())
    rel_err = float((np.abs(got - exact) / np.maximum(np.abs(exact), 1e-12)).max())

    D = disposition_matrix()
    c_exact = exact @ D.T
    c_got = got @ D.T
    cmax_rel = float((np.abs(cmax(c_got) - cmax(c_exact)) /
                      np.abs(cmax(c_exact))).max())
    auc_rel = float((np.abs(auc(c_got) - auc(c_exact)) / np.abs(auc(c_exact))).max())

    out = {"max_abs_rate_error": abs_err, "max_rel_rate_error": rel_err,
           "max_rel_cmax_error": cmax_rel, "max_rel_auc_error": auc_rel,
           "n_cases": n, "dt_h": DT, "n_steps": N_STEPS}
    if verbose:
        print(f"  RK4 vs closed form over {n} random parameter sets:")
        print(f"    max abs rate error   {abs_err:.3e}")
        print(f"    max rel rate error   {rel_err:.3e}")
        print(f"    max rel Cmax error   {cmax_rel:.3e}")
        print(f"    max rel AUC error    {auc_rel:.3e}")
    return out


if __name__ == "__main__":
    verify_integrator()
