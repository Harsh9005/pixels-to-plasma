"""
dCmax/dpixel -- the gradient that only exists because the chain is differentiable.

Cmax is the endpoint a clinical pharmacologist cares about. Because the release ODE
and the disposition convolution are both torch ops, the derivative of that number
with respect to an individual pixel of the micrograph is available by
backpropagation, and it answers a question a correlation cannot: which part of the
structure would have to change to move the peak.

The mechanistically relevant structure here is the near-surface band. In the forward
physics that built the dataset, the burst fraction is set by the pore fraction in
the top `SURFACE_DEPTH` rows and the burst is what produces the peak, so a model
that has recovered the mechanism should put a disproportionate share of its Cmax
gradient in that band. The band occupies SURFACE_DEPTH/GRID of the image area, so
that ratio is the null expectation, and `band_mass` reports the enrichment over it.

An untrained model with the same architecture and seed is scored the same way as a
control, because a saliency map that looks structured is not evidence on its own.

The forward physics is known here in closed form, so the saliency can be checked
against it rather than admired. `mechanism_agreement` does that, and the answer is
the most useful thing in this repo: see the README. Three traps were live in this
measurement and all three are handled here rather than argued away.

  1. A SHARE is a ratio, and a ratio can move opposite to its numerator. Both the
     band share and the raw band magnitude are reported.
  2. Porosity, tortuosity and near-surface pore fraction are mutually correlated,
     so a marginal correlation attributes to one what may belong to another. The
     partial correlation controlling for the other two is reported alongside.
  3. "Points at the right region" and "responds the right way within that region"
     are different claims. The first is `band_mass`; the second is
     `mechanism_agreement`. This model passes the first and fails the second.
"""

from __future__ import annotations

import pathlib

import numpy as np
import torch

from encoder import PixelsToPlasma
from generator import GRID, SURFACE_DEPTH
from release import plasma


def dcmax_dpixel(model, images: np.ndarray, disposition: np.ndarray,
                 device: str = "cpu", batch_size: int = 64) -> np.ndarray:
    """Gradient of peak plasma concentration with respect to every input pixel."""
    D = torch.tensor(disposition, dtype=torch.float32, device=device)
    out = []
    for i in range(0, len(images), batch_size):
        x = torch.tensor(images[i:i + batch_size], dtype=torch.float32,
                         device=device).requires_grad_(True)
        curve = plasma(model(x), D)
        curve.max(dim=1).values.sum().backward()
        out.append(x.grad.detach().cpu().numpy()[:, 0])
    return np.concatenate(out)


def depth_profile(saliency: np.ndarray) -> np.ndarray:
    """Mean absolute gradient per row, averaged over images. Row 0 is the surface."""
    return np.abs(saliency).mean(axis=(0, 2))


def band_mass(saliency: np.ndarray, depth: int = SURFACE_DEPTH,
              grid: int = GRID) -> dict:
    """Share of total |dCmax/dpixel| that sits in the near-surface band."""
    total = np.abs(saliency).sum(axis=(1, 2))
    band = np.abs(saliency[:, :depth, :]).sum(axis=(1, 2))
    share = band / np.maximum(total, 1e-30)
    null = depth / grid
    return {
        "band_depth_rows": depth,
        "null_share": float(null),
        "mean_share": float(share.mean()),
        "sd_share": float(share.std()),
        "enrichment": float(share.mean() / null),
        "per_image_share": share,
    }


def _residual(y: np.ndarray, controls: np.ndarray) -> np.ndarray:
    X = np.column_stack([controls, np.ones(len(y))])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ coef


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def partial_corr(a: np.ndarray, b: np.ndarray, controls: np.ndarray) -> float:
    """Correlation of a and b with the linear effect of `controls` removed from both."""
    return _corr(_residual(a, controls), _residual(b, controls))


def mechanism_agreement(saliency: np.ndarray, descriptors: np.ndarray,
                        disposition: np.ndarray, depth: int = SURFACE_DEPTH,
                        eps: float = 0.01, verbose: bool = True) -> dict:
    """Does the model's Cmax gradient move the way the true mechanism moves?

    The comparison is like for like. For every image I take the model's total
    |dCmax/dpixel| inside the burst band, and the TRUE dCmax/d(surface pore
    fraction) obtained by perturbing that descriptor and pushing it back through the
    same forward physics that built the dataset. Both are then correlated with the
    measured near-surface pore fraction, marginally and partially.

    A model that had recovered the burst mechanism would agree in sign.
    """
    from release import mechanistic_params, release_rate_analytic

    phi, tau, surf = descriptors[:, 0], descriptors[:, 1], descriptors[:, 2]
    controls = np.column_stack([phi, tau])

    total = np.abs(saliency).sum(axis=(1, 2))
    band = np.abs(saliency[:, :depth, :]).sum(axis=(1, 2))
    share = band / np.maximum(total, 1e-30)

    def peak(s):
        k_m, k_b, f_b = mechanistic_params(phi, tau, s)
        return np.max(release_rate_analytic(k_m, k_b, f_b) @ disposition.T, axis=-1)

    true_sens = (peak(surf * (1.0 + eps)) - peak(surf)) / (surf * eps)

    out = {
        "n": int(len(saliency)),
        "model_band_share_vs_surf": _corr(share, surf),
        "model_band_magnitude_vs_surf": _corr(band, surf),
        "model_band_magnitude_vs_surf_partial": partial_corr(band, surf, controls),
        "true_sensitivity_vs_surf": _corr(true_sens, surf),
        "true_sensitivity_vs_surf_partial": partial_corr(true_sens, surf, controls),
        "model_vs_true_partial": partial_corr(band, true_sens, controls),
        "signs_agree": bool(np.sign(partial_corr(band, surf, controls))
                            == np.sign(partial_corr(true_sens, surf, controls))),
    }
    if verbose:
        print("  does the gradient move the way the mechanism moves?"
              "  (partial, controlling for porosity and tortuosity)")
        print(f"    TRUE  dCmax/d(surf) vs surf : "
              f"{out['true_sensitivity_vs_surf_partial']:+.3f}")
        print(f"    MODEL band |dCmax/dx| vs surf: "
              f"{out['model_band_magnitude_vs_surf_partial']:+.3f}")
        print(f"    model vs true                : {out['model_vs_true_partial']:+.3f}")
        print(f"    signs agree: {out['signs_agree']}"
              f"{'' if out['signs_agree'] else '   <- they do not; see the README'}")
        print(f"    (band SHARE vs surf {out['model_band_share_vs_surf']:+.3f}, "
              f"band MAGNITUDE vs surf {out['model_band_magnitude_vs_surf']:+.3f} "
              f"-- the share is a ratio and is reported so the two cannot be confused)")
    return out


def mechanistic_sensitivity(descriptors: np.ndarray, disposition: np.ndarray,
                            eps: float = 0.01, verbose: bool = True) -> dict:
    """What does the FORWARD physics say dCmax/d(surface pore fraction) should do?

    I expected the near-surface saliency share to rise with an image's near-surface
    pore fraction, and measured the opposite. Before reading that as a defect in the
    encoder, it has to be checked against the mechanism, because the mechanism is
    known in closed form here: perturb the measured surface pore fraction, push it
    back through the same forward physics that built the dataset, and see which way
    the true sensitivity moves.

    If the true dCmax/d(surf) falls as surf rises, then an image whose surface is
    already open has less Cmax left to gain from one more surface pore, and a
    negative correlation is what the physics predicts rather than a failure to find
    the mechanism. This function does not involve the model at all.
    """
    from release import mechanistic_params, release_rate_analytic  # local import

    phi, tau, surf = descriptors[:, 0], descriptors[:, 1], descriptors[:, 2]

    def peak(s):
        k_m, k_b, f_b = mechanistic_params(phi, tau, s)
        return np.max(release_rate_analytic(k_m, k_b, f_b) @ disposition.T, axis=-1)

    c0 = peak(surf)
    c1 = peak(surf * (1.0 + eps))
    dsurf = surf * eps
    sensitivity = (c1 - c0) / dsurf                     # dCmax / d(surf)
    elasticity = sensitivity * surf / c0                # relative, unit-free

    r_sens = float(np.corrcoef(surf, sensitivity)[0, 1])
    r_elas = float(np.corrcoef(surf, elasticity)[0, 1])
    out = {"corr_surf_vs_dCmax_dsurf": r_sens,
           "corr_surf_vs_elasticity": r_elas,
           "sensitivity_mean": float(sensitivity.mean()),
           "sensitivity_sd": float(sensitivity.std()),
           "eps": eps, "n": int(len(surf))}
    if verbose:
        print("  forward-physics check, model not involved:")
        print(f"    corr(surface pore fraction, true dCmax/d(surf))  = {r_sens:+.3f}")
        print(f"    corr(surface pore fraction, elasticity)          = {r_elas:+.3f}")
    return out


def analyse(model, images: np.ndarray, disposition: np.ndarray,
            descriptors: np.ndarray, seed: int = 0,
            device: str = "cpu", verbose: bool = True) -> dict:
    """Saliency for the trained model, the untrained control, and the mechanism check."""
    sal = dcmax_dpixel(model, images, disposition, device=device)
    trained = band_mass(sal)

    torch.manual_seed(seed)
    control_model = PixelsToPlasma().to(device)
    sal_ctrl = dcmax_dpixel(control_model, images, disposition, device=device)
    control = band_mass(sal_ctrl)

    if verbose:
        print(f"  near-surface band = top {SURFACE_DEPTH} of {GRID} rows, "
              f"null share {trained['null_share']:.3f}")
        print(f"    trained model:   share {trained['mean_share']:.3f} "
              f"+/- {trained['sd_share']:.3f}  (enrichment {trained['enrichment']:.2f}x)")
        print(f"    untrained control: share {control['mean_share']:.3f} "
              f"+/- {control['sd_share']:.3f}  (enrichment {control['enrichment']:.2f}x)")
    agreement = mechanism_agreement(sal, descriptors, disposition, verbose=verbose)
    return {
        "mechanism_agreement": agreement,
        "trained": {k: v for k, v in trained.items() if k != "per_image_share"},
        "untrained_control": {k: v for k, v in control.items()
                              if k != "per_image_share"},
        "depth_profile_trained": depth_profile(sal).tolist(),
        "depth_profile_control": depth_profile(sal_ctrl).tolist(),
        "_saliency": sal,
        "_saliency_control": sal_ctrl,
    }


def write_mechanism_npz(out_dir, sal, desc, D):
    """Write the residual series that figure 4 panel c draws.

    This lives here, and is called from run-experiment.py stage 8, so the file cannot
    outlive the run that produced it. It previously existed only inside this module's
    __main__ block, which meant the documented fresh-clone sequence
    (run-experiment.py -> figures/run-gate.sh) failed on a clone with a
    FileNotFoundError -- and worse, on a clone that carried a committed copy it
    silently drew panels a and b from the new run beside panel c from the old one.

    `sal` is the saliency map the caller already computed; nothing is recomputed here.
    """
    import numpy as _np
    from release import mechanistic_params, release_rate_analytic

    phi, tau, surf = desc[:, 0], desc[:, 1], desc[:, 2]
    controls = _np.column_stack([phi, tau])
    band = _np.abs(sal[:, :SURFACE_DEPTH, :]).sum(axis=(1, 2))

    def _peak(x):
        k_m, k_b, f_b = mechanistic_params(phi, tau, x)
        return _np.max(release_rate_analytic(k_m, k_b, f_b) @ D.T, axis=-1)

    true_sens = (_peak(surf * 1.01) - _peak(surf)) / (surf * 0.01)
    path = pathlib.Path(out_dir) / "saliency-mechanism.npz"
    _np.savez_compressed(
        path,
        band_residual=_residual(band, controls),
        true_sensitivity_residual=_residual(true_sens, controls),
        surf_residual=_residual(surf, controls),
        band=band, true_sensitivity=true_sens, surf=surf)
    return path


if __name__ == "__main__":
    # Recompute the whole saliency stage from the saved seed-0 weights, without
    # refitting anything, and write it back into outputs/results.json.
    #
    #     /usr/local/bin/python3 src/saliency.py
    import json
    from pathlib import Path

    from release import disposition_matrix

    out = Path(__file__).resolve().parent.parent / "outputs"
    arrays = np.load(out / "arrays.npz")
    idx = arrays["saliency_index"]
    images = arrays["images_saliency"][:, None].astype(np.float32)
    desc = arrays["descriptors"][idx]
    D = disposition_matrix()

    model = PixelsToPlasma()
    model.load_state_dict(torch.load(out / "model-seed0.pt", map_location="cpu"))
    model.eval()

    print(f"recomputed from {out / 'model-seed0.pt'} on {len(images)} micrographs")
    res = analyse(model, images, D, desc, seed=0, device="cpu")
    res.pop("_saliency", None)
    res.pop("_saliency_control", None)

    # Export the two residual series so the figure can DRAW the comparison
    # without recomputing any physics of its own.
    from release import mechanistic_params, release_rate_analytic
    phi, tau, surf = desc[:, 0], desc[:, 1], desc[:, 2]
    sal = dcmax_dpixel(model, images, D)
    written = write_mechanism_npz(out, sal, desc, D)
    print(f"  wrote {written}")

    path = out / "results.json"
    payload = json.loads(path.read_text())
    payload["saliency"] = res
    path.write_text(json.dumps(payload, indent=2, default=float))
    print(f"  wrote {path}")
