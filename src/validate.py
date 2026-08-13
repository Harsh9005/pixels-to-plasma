"""
Validation against the acceptance criterion my field actually uses.

An IVIVC is not accepted on R-squared. It is accepted on percent prediction error
for Cmax and AUC, formulation by formulation, against fixed thresholds. So that is
what this file computes, and R-squared appears nowhere in the headline result.

    %PE = (observed - predicted) / observed * 100

Thresholds used here: mean absolute %PE <= 10% for internal predictability and
<= 15% for the external hold-out. The FDA guidance on extended-release IVIVC sets
internal predictability at an average absolute %PE <= 10% with no single
formulation above 15%, and treats an external %PE of 10-20% as inconclusive; the
15% external gate below sits inside that inconclusive band deliberately, as the
stricter of the two readings.

Unit of replication. A %PE is a claim about a FORMULATION, so the formulation is
the unit: I aggregate the images belonging to a formulation into one observed and
one predicted endpoint before taking the error. Image-level %PE is reported too,
but it answers a different question (how well one micrograph maps to one curve) and
it is not what an IVIVC acceptance gate is about. A claim about the METHOD -- for
instance "this chain clears the external gate" -- has the model/seed as its unit,
which is why the headline external number is reported over three independent fits.
"""

from __future__ import annotations

import numpy as np

from release import DT, auc, cmax

INTERNAL_THRESHOLD = 10.0   # % absolute, averaged over internal formulations
EXTERNAL_THRESHOLD = 15.0   # % absolute, external hold-out formulation


def percent_prediction_error(observed, predicted):
    """Signed %PE, FDA sign convention: positive means under-prediction."""
    observed = np.asarray(observed, float)
    predicted = np.asarray(predicted, float)
    return (observed - predicted) / observed * 100.0


def endpoints(curves: np.ndarray, dt: float = DT) -> dict:
    """Cmax and AUC for every curve in a set."""
    return {"cmax": cmax(curves), "auc": auc(curves, dt)}


def formulation_level(observed: np.ndarray, predicted: np.ndarray,
                      formulation_ids: np.ndarray, dt: float = DT) -> dict:
    """%PE per formulation, aggregating images to one endpoint per formulation."""
    rows = []
    for fi in np.unique(formulation_ids):
        m = formulation_ids == fi
        obs, pred = observed[m], predicted[m]
        rows.append({
            "formulation": int(fi),
            "n_images": int(m.sum()),
            "cmax_obs": float(cmax(obs).mean()),
            "cmax_pred": float(cmax(pred).mean()),
            "auc_obs": float(auc(obs, dt).mean()),
            "auc_pred": float(auc(pred, dt).mean()),
        })
    for r in rows:
        r["pe_cmax"] = float(percent_prediction_error(r["cmax_obs"], r["cmax_pred"]))
        r["pe_auc"] = float(percent_prediction_error(r["auc_obs"], r["auc_pred"]))
    return {
        "per_formulation": rows,
        "mean_abs_pe_cmax": float(np.mean([abs(r["pe_cmax"]) for r in rows])),
        "mean_abs_pe_auc": float(np.mean([abs(r["pe_auc"]) for r in rows])),
        "max_abs_pe_cmax": float(np.max([abs(r["pe_cmax"]) for r in rows])),
        "max_abs_pe_auc": float(np.max([abs(r["pe_auc"]) for r in rows])),
    }


def image_level(observed: np.ndarray, predicted: np.ndarray, dt: float = DT) -> dict:
    """Mean absolute %PE taken image by image. Reported for transparency, not gated."""
    pe_c = percent_prediction_error(cmax(observed), cmax(predicted))
    pe_a = percent_prediction_error(auc(observed, dt), auc(predicted, dt))
    return {
        "mean_abs_pe_cmax": float(np.abs(pe_c).mean()),
        "mean_abs_pe_auc": float(np.abs(pe_a).mean()),
        "sd_pe_cmax": float(pe_c.std()),
        "sd_pe_auc": float(pe_a.std()),
    }


def gate(internal_cmax: float, internal_auc: float,
         external_cmax: float, external_auc: float) -> dict:
    """Pass/fail against the two thresholds. Reported whether it passes or not."""
    return {
        "internal_threshold_pct": INTERNAL_THRESHOLD,
        "external_threshold_pct": EXTERNAL_THRESHOLD,
        "internal_cmax_pass": bool(abs(internal_cmax) <= INTERNAL_THRESHOLD),
        "internal_auc_pass": bool(abs(internal_auc) <= INTERNAL_THRESHOLD),
        "external_cmax_pass": bool(abs(external_cmax) <= EXTERNAL_THRESHOLD),
        "external_auc_pass": bool(abs(external_auc) <= EXTERNAL_THRESHOLD),
        "all_pass": bool(abs(internal_cmax) <= INTERNAL_THRESHOLD
                         and abs(internal_auc) <= INTERNAL_THRESHOLD
                         and abs(external_cmax) <= EXTERNAL_THRESHOLD
                         and abs(external_auc) <= EXTERNAL_THRESHOLD),
    }


def leave_one_formulation_out(images, plasma_obs, formulation_ids, disposition,
                              fit_fn, held_out_formulations, epochs: int = 120,
                              seed: int = 0, device: str = "cpu", verbose: bool = True):
    """Refit once per internal formulation, each time predicting the one left out.

    `fit_fn` must have the signature of `train.fit`. Nothing about the excluded
    formulation touches the fit: not its images, not its curves, not the loss scale.
    """
    folds = []
    for fi in held_out_formulations:
        train_mask = formulation_ids != fi
        test_mask = ~train_mask
        t = fit_fn(images[train_mask], plasma_obs[train_mask], disposition,
                   epochs=epochs, seed=seed, device=device)
        from train import predict  # local import keeps this module importable alone
        pred, _, _ = predict(t["model"], images[test_mask], disposition, device=device)
        obs = plasma_obs[test_mask]
        f_level = formulation_level(obs, pred, formulation_ids[test_mask])
        row = f_level["per_formulation"][0]
        folds.append({
            "held_out_formulation": int(fi),
            "n_test_images": int(test_mask.sum()),
            "pe_cmax": row["pe_cmax"],
            "pe_auc": row["pe_auc"],
            "image_level": image_level(obs, pred),
            "fit_seconds": t["seconds"],
        })
        if verbose:
            print(f"    fold f{fi:02d}: %PE Cmax {row['pe_cmax']:+7.2f}  "
                  f"AUC {row['pe_auc']:+7.2f}   ({t['seconds'] / 60:4.2f} min)")
    abs_c = [abs(f["pe_cmax"]) for f in folds]
    abs_a = [abs(f["pe_auc"]) for f in folds]
    return {
        "folds": folds,
        "mean_abs_pe_cmax": float(np.mean(abs_c)),
        "mean_abs_pe_auc": float(np.mean(abs_a)),
        "max_abs_pe_cmax": float(np.max(abs_c)),
        "max_abs_pe_auc": float(np.max(abs_a)),
        "n_folds": len(folds),
    }
