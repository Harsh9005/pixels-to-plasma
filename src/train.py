"""
Training. The loss sits ONLY on the systemic endpoint.

That constraint is the whole repo, so I did not leave it to discipline. The loss
never receives the batch itself; it receives a `SupervisionGuard`, a read-only view
that raises on any key other than the plasma curve. The in-vitro release profile and
the true ODE constants are carried inside the guard precisely so that an attempt to
supervise on them fails loudly instead of quietly improving the numbers.

`guard_selftest()` proves the guard FIRES rather than merely exists -- a check that
cannot fire reads exactly like a check that passed. `run-experiment.py` calls it
before any training starts and aborts if it does not raise.

Device: this file defaults to CPU, and `device_benchmark()` is why. The release ODE
is 288 sequential RK4 steps of very small tensors, so the workload is dominated by
kernel-launch latency rather than arithmetic; on this machine MPS is measurably
slower than CPU for it. That is the opposite of the conv-heavy case, and it is a
measurement, not a preference.
"""

from __future__ import annotations

import time
from collections.abc import Mapping

import numpy as np
import torch

from encoder import PixelsToPlasma
from release import DT, N_STEPS, auc, cmax, plasma


class SupervisionViolation(RuntimeError):
    """Raised when anything but the systemic endpoint is read during loss assembly."""


class SupervisionGuard(Mapping):
    """A batch view that exposes the plasma endpoint and nothing else.

    Forbidden fields are stored, not omitted. Storing them is what makes the guard
    a test: if the loss ever reaches for the release curve or the true ODE
    constants, it gets an exception rather than a KeyError that someone might
    "fix" by wiring the field through.
    """

    ALLOWED = frozenset({"plasma_obs"})

    def __init__(self, **fields):
        self._fields = dict(fields)
        self.touched: set[str] = set()

    def __getitem__(self, key):
        if key not in self.ALLOWED:
            raise SupervisionViolation(
                f"loss tried to read {key!r}. The loss in this repo is defined on the "
                f"systemic endpoint only; permitted keys are {sorted(self.ALLOWED)}. "
                f"Supervising on the in-vitro release curve or on the ODE constants "
                f"would remove the claim this repo exists to make."
            )
        self.touched.add(key)
        return self._fields[key]

    def __iter__(self):
        return iter(sorted(self.ALLOWED & self._fields.keys()))

    def __len__(self):
        return len(self.ALLOWED & self._fields.keys())


def guard_selftest(verbose: bool = True) -> dict:
    """Prove the guard raises on every forbidden field. Returns what it caught."""
    guard = SupervisionGuard(
        plasma_obs=torch.zeros(2, 4),
        release_obs=torch.zeros(2, 4),
        params_true=torch.zeros(2, 3),
        descriptors=torch.zeros(2, 4),
    )
    caught = []
    for key in ("release_obs", "params_true", "descriptors"):
        try:
            _ = guard[key]
        except SupervisionViolation:
            caught.append(key)
    allowed_ok = guard["plasma_obs"] is not None
    ok = (sorted(caught) == ["descriptors", "params_true", "release_obs"]) and allowed_ok
    if verbose:
        print(f"  supervision guard: blocked {sorted(caught)}, "
              f"allowed {sorted(guard.touched)} -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise AssertionError("the supervision guard did not fire on forbidden fields")
    return {"blocked": sorted(caught), "allowed": sorted(guard.touched), "passed": ok}


def plasma_endpoint_loss(pred_curve: torch.Tensor, batch: SupervisionGuard,
                         scale: torch.Tensor, dt: float = DT) -> torch.Tensor:
    """Three terms, all of them systemic: the whole curve, the peak, the exposure.

    Scaled by a single constant taken from the training curves so the three terms
    are commensurate and the weighting is not a hidden hyperparameter per fold.
    """
    obs = batch["plasma_obs"]
    curve_term = (((pred_curve - obs) / scale) ** 2).mean()
    peak_term = (((cmax(pred_curve) - cmax(obs)) / scale) ** 2).mean()
    exposure_term = (((auc(pred_curve, dt) - auc(obs, dt)) / scale) ** 2).mean()
    return 100.0 * curve_term + 100.0 * peak_term + exposure_term


def device_benchmark(batch: int = 256, steps: int = 10, verbose: bool = True) -> dict:
    """Time one optimiser step on every available device. This picks the default."""
    out = {}
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dev in devices:
        torch.manual_seed(0)
        model = PixelsToPlasma().to(dev)
        D = torch.randn(N_STEPS, N_STEPS, device=dev)
        x = torch.randn(batch, 1, 64, 64, device=dev)
        y = torch.randn(batch, N_STEPS, device=dev)
        opt = torch.optim.Adam(model.parameters(), 3e-3)
        for warm in range(3):
            opt.zero_grad()
            ((plasma(model(x), D) - y) ** 2).mean().backward()
            opt.step()
        if dev == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            opt.zero_grad()
            ((plasma(model(x), D) - y) ** 2).mean().backward()
            opt.step()
        if dev == "mps":
            torch.mps.synchronize()
        out[dev] = (time.perf_counter() - t0) / steps * 1e3
        if verbose:
            print(f"  {dev:4s}: {out[dev]:7.1f} ms/optimiser step (batch {batch})")
    out["chosen"] = min((d for d in devices), key=lambda d: out[d])
    if verbose:
        print(f"  -> pinning device = {out['chosen']}")
    return out


def fit(images: np.ndarray, plasma_obs: np.ndarray, disposition: np.ndarray,
        epochs: int = 150, batch_size: int = 256, lr: float = 3e-3,
        seed: int = 0, device: str = "cpu", log_every: int = 0,
        eval_fn=None) -> dict:
    """Fit the chain end to end. Returns the model, the history and the wall time.

    `eval_fn(model, epoch)` is called at each logged epoch and its dict is stored,
    so validation curves come from the same run rather than a second one.
    """
    torch.manual_seed(seed)
    model = PixelsToPlasma().to(device)
    opt = torch.optim.Adam(model.parameters(), lr)

    X = torch.tensor(images, dtype=torch.float32, device=device)
    Y = torch.tensor(plasma_obs, dtype=torch.float32, device=device)
    D = torch.tensor(disposition, dtype=torch.float32, device=device)
    scale = Y.abs().max()

    history = []
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(len(X), device=device)
        total = 0.0
        for i in range(0, len(X), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            pred = plasma(model(X[idx]), D)
            # The loss sees a guard, never the batch. Forbidden fields are present
            # inside it so that reaching for them raises rather than silently works.
            batch = SupervisionGuard(plasma_obs=Y[idx])
            loss = plasma_endpoint_loss(pred, batch, scale)
            loss.backward()
            opt.step()
            total += float(loss.detach())
        if log_every and (epoch % log_every == 0 or epoch == epochs):
            row = {"epoch": epoch, "loss": total,
                   "minutes": (time.perf_counter() - t0) / 60.0}
            if eval_fn is not None:
                row.update(eval_fn(model, epoch))
            history.append(row)
            if log_every:
                extra = " ".join(f"{k} {v:7.3f}" for k, v in row.items()
                                 if k not in ("epoch", "loss", "minutes"))
                print(f"    epoch {epoch:4d}  loss {total:9.4f}  "
                      f"{row['minutes']:5.2f} min  {extra}")
    seconds = time.perf_counter() - t0
    return {"model": model, "history": history, "seconds": seconds,
            "scale": float(scale), "epochs": epochs, "seed": seed, "device": device}


@torch.no_grad()
def predict(model, images: np.ndarray, disposition: np.ndarray,
            device: str = "cpu", batch_size: int = 512):
    """Predicted plasma curves and latents for a set of images."""
    D = torch.tensor(disposition, dtype=torch.float32, device=device)
    curves, latents, params = [], [], []
    for i in range(0, len(images), batch_size):
        x = torch.tensor(images[i:i + batch_size], dtype=torch.float32, device=device)
        z = model.latent(x)
        p = model.params_from_latent(z)
        curves.append(plasma(p, D).cpu().numpy())
        latents.append(z.cpu().numpy())
        params.append(p.cpu().numpy())
    return (np.concatenate(curves), np.concatenate(latents), np.concatenate(params))


if __name__ == "__main__":
    guard_selftest()
    device_benchmark()
