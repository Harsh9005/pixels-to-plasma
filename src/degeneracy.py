"""
Measuring a known non-uniqueness, not discovering one.

Grof and Stepanek showed that identical dissolution profiles can arise from
different internal structures ("Artificial intelligence based design of 3D-printed
tablets for personalised medicine", Computers and Chemical Engineering, 2021).
Their abstract puts it directly: the spatial arrangement of material domains
uniquely defines the release profile, but the inverse is not true -- very similar
dissolution profiles can come from different internal structures. Nothing in this
repo escapes that, and the endpoint here is one step further downstream than
dissolution, so the ambiguity can only be wider. What I
can do is quantify how much structural difference this particular forward physics
hides behind a given plasma-curve tolerance, so that any claim about reading
structure back out of an endpoint is stated with its own limit attached.

The mechanism is visible in the forward map. The matrix release constant depends on
porosity and tortuosity only through their ratio -- the normalised effective
diffusivity -- so two structures with different porosity and different tortuosity
but the same ratio, and the same near-surface pore fraction, produce the same
plasma curve exactly. This module finds those pairs in the generated set and
reports how far apart their structures are.
"""

from __future__ import annotations

import numpy as np


def curve_distance_matrix(curves: np.ndarray) -> np.ndarray:
    """Pairwise relative RMS difference between plasma curves, in percent."""
    c = np.asarray(curves, float)
    norm = np.sqrt((c ** 2).mean(axis=1))
    g = c @ c.T
    sq = np.diag(g)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * g, 0.0)
    rms = np.sqrt(d2 / c.shape[1])
    return rms / np.maximum(0.5 * (norm[:, None] + norm[None, :]), 1e-30) * 100.0


def analyse(curves: np.ndarray, descriptors: np.ndarray, formulation_ids: np.ndarray,
            names, tolerance_pct: float = 1.0, verbose: bool = True) -> dict:
    """Among pairs whose plasma curves agree to within `tolerance_pct`, how
    different are the structures?

    Only cross-formulation pairs are counted. Two realisations of one formulation
    being similar is uninteresting; two realisations from different formulations
    being indistinguishable in plasma while differing in porosity and tortuosity is
    the non-uniqueness.
    """
    D = curve_distance_matrix(curves)
    n = len(curves)
    iu = np.triu_indices(n, k=1)
    cross = formulation_ids[iu[0]] != formulation_ids[iu[1]]
    dist = D[iu][cross]
    ia, ib = iu[0][cross], iu[1][cross]

    close = dist <= tolerance_pct
    idx_por, idx_tau = names.index("porosity"), names.index("tortuosity")
    por = descriptors[:, idx_por]
    tau = descriptors[:, idx_tau]
    d_eff = por / np.maximum(tau, 1e-9)

    out = {
        "tolerance_pct": tolerance_pct,
        "n_cross_formulation_pairs": int(cross.sum()),
        "n_indistinguishable_pairs": int(close.sum()),
        "fraction_indistinguishable": float(close.mean()),
    }

    if close.sum() > 0:
        a, b = ia[close], ib[close]
        d_por = np.abs(por[a] - por[b])
        d_tau_rel = np.abs(tau[a] - tau[b]) / (0.5 * (tau[a] + tau[b]))
        d_deff_rel = np.abs(d_eff[a] - d_eff[b]) / (0.5 * (d_eff[a] + d_eff[b]))
        worst = int(np.argmax(d_tau_rel))
        out.update({
            "median_abs_delta_porosity": float(np.median(d_por)),
            "max_abs_delta_porosity": float(d_por.max()),
            "median_rel_delta_tortuosity_pct": float(np.median(d_tau_rel) * 100),
            "max_rel_delta_tortuosity_pct": float(d_tau_rel.max() * 100),
            "median_rel_delta_d_eff_pct": float(np.median(d_deff_rel) * 100),
            "worst_pair": {
                "index_a": int(a[worst]), "index_b": int(b[worst]),
                "formulation_a": int(formulation_ids[a[worst]]),
                "formulation_b": int(formulation_ids[b[worst]]),
                "porosity_a": float(por[a[worst]]), "porosity_b": float(por[b[worst]]),
                "tortuosity_a": float(tau[a[worst]]), "tortuosity_b": float(tau[b[worst]]),
                "curve_distance_pct": float(dist[close][worst]),
            },
        })

    if verbose:
        print(f"  cross-formulation pairs whose plasma curves agree within "
              f"{tolerance_pct:.1f}%: {out['n_indistinguishable_pairs']:,} of "
              f"{out['n_cross_formulation_pairs']:,} "
              f"({out['fraction_indistinguishable'] * 100:.2f}%)")
        if close.sum() > 0:
            w = out["worst_pair"]
            print(f"    among those, tortuosity differs by a median of "
                  f"{out['median_rel_delta_tortuosity_pct']:.1f}% "
                  f"and up to {out['max_rel_delta_tortuosity_pct']:.1f}%")
            print(f"    worst pair: tau {w['tortuosity_a']:.2f} vs {w['tortuosity_b']:.2f}, "
                  f"porosity {w['porosity_a']:.3f} vs {w['porosity_b']:.3f}, "
                  f"curves {w['curve_distance_pct']:.2f}% apart")
    return out


def nearest_cross_formulation_twin(curves: np.ndarray, formulation_ids: np.ndarray,
                                   index: int) -> tuple[int, float]:
    """The image from another formulation whose plasma curve is closest to `index`."""
    c = np.asarray(curves, float)
    ref = c[index]
    diff = c - ref
    rms = np.sqrt((diff ** 2).mean(axis=1))
    scale = np.sqrt((ref ** 2).mean())
    rel = rms / max(scale, 1e-30) * 100.0
    rel[formulation_ids == formulation_ids[index]] = np.inf
    j = int(np.argmin(rel))
    return j, float(rel[j])
