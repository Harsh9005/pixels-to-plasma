#!/usr/bin/env python3
"""
End to end: micrographs -> encoder -> release ODE -> plasma curve -> everything I claim.

Every number in the README comes out of this script. It writes outputs/results.json,
the arrays the figure scripts read, and the measured data the interactive page is
driven by. Nothing downstream recomputes physics; they all read what this produced.

    /usr/local/bin/python3 run-experiment.py            # full run
    /usr/local/bin/python3 run-experiment.py --quick    # smoke test, small and fast

Pinned interpreter: /usr/local/bin/python3 (Python 3.13.0, torch 2.6.0).
Device: chosen by measurement in stage 2, see train.device_benchmark.
"""

from __future__ import annotations

import argparse
import base64
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import degeneracy                                          # noqa: E402
import generator as gen                                    # noqa: E402
import probes                                              # noqa: E402
import saliency as sal_mod                                 # noqa: E402
import validate as val                                     # noqa: E402
from encoder import PixelsToPlasma, parameter_count        # noqa: E402
from release import (DT, N_STEPS, auc, cmax, disposition_matrix,  # noqa: E402
                     mechanistic_params, release_rate_analytic, tmax,
                     verify_integrator)
from train import (device_benchmark, fit, guard_selftest,  # noqa: E402
                   predict)

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def banner(text: str) -> None:
    print(f"\n{'=' * 74}\n{text}\n{'=' * 74}")


def build_observed(descriptors: np.ndarray, disposition: np.ndarray) -> dict:
    """Forward physics -> release rate -> plasma curve. This is the ground truth."""
    porosity = descriptors[:, 0]
    tortuosity = descriptors[:, 1]
    surface = descriptors[:, 2]
    k_m, k_b, f_b = mechanistic_params(porosity, tortuosity, surface)
    rate = release_rate_analytic(k_m, k_b, f_b)
    curves = rate @ disposition.T
    return {"release_rate": rate.astype(np.float32),
            "plasma": curves.astype(np.float32),
            "params_true": np.stack([k_m, k_b, f_b], 1)}


def stratified(formulation_ids: np.ndarray, per_formulation: int) -> np.ndarray:
    """An equal number of images from EVERY formulation.

    Taking the first N rows instead would take whole formulations in order, which
    for this dataset means one nominal porosity and no coverage of the rest of the
    design. Any statistic computed on that subset would describe a corner of the
    design space while reading as if it described the dataset.
    """
    out = []
    for fi in np.unique(formulation_ids):
        idx = np.where(formulation_ids == fi)[0]
        out.append(idx[:min(per_formulation, len(idx))])
    return np.concatenate(out)


def pack_image(img: np.ndarray) -> str:
    """64x64 binary micrograph -> base64 of packed bits, for the interactive page."""
    return base64.b64encode(np.packbits(img.astype(bool).ravel())).decode("ascii")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lofo-epochs", type=int, default=120)
    ap.add_argument("--per-formulation", type=int, default=60)
    args = ap.parse_args()

    if args.quick:
        args.seeds, args.epochs, args.lofo_epochs, args.per_formulation = 1, 12, 8, 6

    t_start = time.perf_counter()
    results: dict = {"run": {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "interpreter": sys.executable,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "quick": args.quick,
        "config": {"seeds": args.seeds, "epochs": args.epochs,
                   "lofo_epochs": args.lofo_epochs,
                   "images_per_formulation": args.per_formulation},
    }}

    # ---------------------------------------------------------------- stage 0
    banner("STAGE 0  supervision guard -- prove the loss cannot see anything but plasma")
    results["supervision_guard"] = guard_selftest()

    # ---------------------------------------------------------------- stage 1
    banner("STAGE 1  integrator verification -- RK4 against the closed-form solution")
    results["integrator"] = verify_integrator(verbose=True)

    # ---------------------------------------------------------------- stage 2
    banner("STAGE 2  device benchmark -- the pin is measured, not assumed")
    bench = device_benchmark(batch=256, steps=10 if not args.quick else 3)
    device = bench["chosen"]
    results["device_benchmark"] = bench

    # ---------------------------------------------------------------- stage 3
    banner("STAGE 3  physics trap 1 -- does a 2-D thresholded-GRF pore space percolate?")
    n_seed = 20 if not args.quick else 4
    perc = gen.percolation_table(n_seed=n_seed)
    print()
    banner("STAGE 3b physics trap 2 -- tortuosity is emergent, so how noisy is the label?")
    spread = gen.label_noise_table(n_seed=12 if not args.quick else 3)
    est = gen.estimator_noise(n_repeat=5 if not args.quick else 2)
    results["percolation"] = {
        "grid": gen.GRID, "n_seeds_per_cell": n_seed,
        "pore_floor_applied": gen.PORE_FLOOR,
        "spanning_fraction": perc,
    }
    results["tortuosity"] = {
        "realisation_spread_at_fixed_settings": spread,
        "estimator_repeat_noise": est,
        "walkers": gen.TAU_WALKERS, "steps": gen.TAU_STEPS,
    }

    # ---------------------------------------------------------------- stage 4
    banner("STAGE 4  dataset")
    data = gen.generate_dataset(n_per_formulation=args.per_formulation)
    images = data["images"]
    formulation = data["formulation"]
    desc = data["descriptors"]
    D = disposition_matrix()
    obs = build_observed(desc, D)
    plasma_obs = obs["plasma"]

    span_rate = float(data["spans"].mean())
    print(f"  measured porosity  {desc[:, 0].min():.3f} - {desc[:, 0].max():.3f}")
    print(f"  measured tortuosity {desc[:, 1].min():.3f} - {desc[:, 1].max():.3f} "
          f"(mean {desc[:, 1].mean():.3f})")
    print(f"  pore phase spans the image in {span_rate * 100:.1f}% of micrographs "
          f"(floor phi >= {gen.PORE_FLOOR})")
    print(f"  observed Cmax {cmax(plasma_obs).min():.4f} - {cmax(plasma_obs).max():.4f}, "
          f"Tmax {tmax(plasma_obs).min():.2f} - {tmax(plasma_obs).max():.2f} h")
    results["dataset"] = {
        "n_images": int(len(images)), "grid": gen.GRID,
        "n_formulations": len(gen.FORMULATIONS),
        "images_per_formulation": args.per_formulation,
        "seconds": data["seconds"],
        "ms_per_image": data["seconds"] / len(images) * 1e3,
        "spanning_fraction_in_dataset": span_rate,
        "external_formulation": gen.EXTERNAL_FORMULATION,
        "formulations": [{"index": i, "nominal_porosity": p, "nominal_corr_len": L}
                         for i, (p, L) in enumerate(gen.FORMULATIONS)],
        "measured_ranges": {
            name: {"min": float(desc[:, j].min()), "max": float(desc[:, j].max()),
                   "mean": float(desc[:, j].mean()), "sd": float(desc[:, j].std())}
            for j, name in enumerate(gen.DESCRIPTOR_NAMES)},
        "cmax_range": [float(cmax(plasma_obs).min()), float(cmax(plasma_obs).max())],
        "tmax_range_h": [float(tmax(plasma_obs).min()), float(tmax(plasma_obs).max())],
    }

    ext = gen.EXTERNAL_FORMULATION
    internal_mask = formulation != ext
    external_mask = ~internal_mask
    internal_forms = sorted(set(formulation[internal_mask].tolist()))
    print(f"  internal {internal_mask.sum()} images / external hold-out "
          f"{external_mask.sum()} images (formulation {ext} = "
          f"phi {gen.FORMULATIONS[ext][0]}, L {gen.FORMULATIONS[ext][1]})")

    # ---------------------------------------------------------------- stage 5
    banner("STAGE 5  train on the systemic endpoint only -- %d seed(s)" % args.seeds)
    n_params = parameter_count(PixelsToPlasma())
    print(f"  encoder parameters: {n_params:,}")

    def make_eval(model_ext_images, model_ext_obs, ext_ids):
        def _eval(model, epoch):
            pred, _, _ = predict(model, model_ext_images, D, device=device)
            fl = val.formulation_level(model_ext_obs, pred, ext_ids)
            r = fl["per_formulation"][0]
            return {"ext_pe_cmax": r["pe_cmax"], "ext_pe_auc": r["pe_auc"]}
        return _eval

    eval_fn = make_eval(images[external_mask], plasma_obs[external_mask],
                        formulation[external_mask])

    seed_runs = []
    models = []
    for s in range(args.seeds):
        print(f"  seed {s}")
        t = fit(images[internal_mask], plasma_obs[internal_mask], D,
                epochs=args.epochs, seed=s, device=device,
                log_every=max(args.epochs // 8, 1), eval_fn=eval_fn)
        models.append(t["model"])
        pred_int, _, _ = predict(t["model"], images[internal_mask], D, device=device)
        pred_ext, _, _ = predict(t["model"], images[external_mask], D, device=device)
        fl_int = val.formulation_level(plasma_obs[internal_mask], pred_int,
                                       formulation[internal_mask])
        fl_ext = val.formulation_level(plasma_obs[external_mask], pred_ext,
                                       formulation[external_mask])
        row_ext = fl_ext["per_formulation"][0]
        seed_runs.append({
            "seed": s, "minutes": t["seconds"] / 60.0,
            "history": t["history"],
            "internal_in_sample": {
                "mean_abs_pe_cmax": fl_int["mean_abs_pe_cmax"],
                "mean_abs_pe_auc": fl_int["mean_abs_pe_auc"],
                "max_abs_pe_cmax": fl_int["max_abs_pe_cmax"],
                "max_abs_pe_auc": fl_int["max_abs_pe_auc"],
                "per_formulation": fl_int["per_formulation"],
                "image_level": val.image_level(plasma_obs[internal_mask], pred_int),
            },
            "external": {
                "pe_cmax": row_ext["pe_cmax"], "pe_auc": row_ext["pe_auc"],
                "image_level": val.image_level(plasma_obs[external_mask], pred_ext),
            },
        })
        print(f"    seed {s}: internal in-sample mean |%PE| Cmax "
              f"{fl_int['mean_abs_pe_cmax']:.2f} AUC {fl_int['mean_abs_pe_auc']:.2f}  |  "
              f"external %PE Cmax {row_ext['pe_cmax']:+.2f} AUC {row_ext['pe_auc']:+.2f}  "
              f"({t['seconds'] / 60:.2f} min)")

    ext_c = np.array([abs(r["external"]["pe_cmax"]) for r in seed_runs])
    ext_a = np.array([abs(r["external"]["pe_auc"]) for r in seed_runs])
    int_c = np.array([r["internal_in_sample"]["mean_abs_pe_cmax"] for r in seed_runs])
    int_a = np.array([r["internal_in_sample"]["mean_abs_pe_auc"] for r in seed_runs])
    print(f"\n  across {args.seeds} seeds (the unit of replication for a claim about "
          f"the method):")
    print(f"    external  |%PE| Cmax {ext_c.mean():.2f} +/- {ext_c.std():.2f}   "
          f"AUC {ext_a.mean():.2f} +/- {ext_a.std():.2f}")
    print(f"    internal  |%PE| Cmax {int_c.mean():.2f} +/- {int_c.std():.2f}   "
          f"AUC {int_a.mean():.2f} +/- {int_a.std():.2f}")
    results["training"] = {
        "encoder_parameters": n_params,
        "device": device,
        "epochs": args.epochs,
        "seeds": seed_runs,
        "summary": {
            "external_abs_pe_cmax_mean": float(ext_c.mean()),
            "external_abs_pe_cmax_sd": float(ext_c.std()),
            "external_abs_pe_auc_mean": float(ext_a.mean()),
            "external_abs_pe_auc_sd": float(ext_a.std()),
            "internal_abs_pe_cmax_mean": float(int_c.mean()),
            "internal_abs_pe_cmax_sd": float(int_c.std()),
            "internal_abs_pe_auc_mean": float(int_a.mean()),
            "internal_abs_pe_auc_sd": float(int_a.std()),
            "minutes_per_fit_mean": float(np.mean([r["minutes"] for r in seed_runs])),
        },
    }

    # ---------------------------------------------------------------- stage 6
    banner("STAGE 6  leave-one-formulation-out over the %d internal formulations"
           % len(internal_forms))
    lofo = val.leave_one_formulation_out(
        images[internal_mask], plasma_obs[internal_mask], formulation[internal_mask],
        D, fit, internal_forms, epochs=args.lofo_epochs, seed=0, device=device)
    print(f"  LOFO mean |%PE|: Cmax {lofo['mean_abs_pe_cmax']:.2f} "
          f"(max {lofo['max_abs_pe_cmax']:.2f}), AUC {lofo['mean_abs_pe_auc']:.2f} "
          f"(max {lofo['max_abs_pe_auc']:.2f})")
    results["lofo"] = lofo

    g = val.gate(lofo["mean_abs_pe_cmax"], lofo["mean_abs_pe_auc"],
                 float(ext_c.mean()), float(ext_a.mean()))
    results["gate"] = g
    print(f"  gate (LOFO internal <= {val.INTERNAL_THRESHOLD}%, external <= "
          f"{val.EXTERNAL_THRESHOLD}%): "
          f"{'PASS' if g['all_pass'] else 'FAIL'}  {g}")

    # ---------------------------------------------------------------- stage 7
    banner("STAGE 7  linear probes on the frozen latent -- factors the loss never saw")
    model0 = models[0]
    pred_all, Z_all, params_all = predict(model0, images, D, device=device)
    pr = probes.probe_all(Z_all, desc, gen.DESCRIPTOR_NAMES)
    rank = probes.effective_rank(Z_all)
    shuf = {name: probes.shuffle_control(Z_all, desc[:, j])
            for j, name in enumerate(gen.DESCRIPTOR_NAMES)}
    print(f"  shuffled-target control R2_cv: "
          + ", ".join(f"{k} {v['r2_cv']:+.3f}" for k, v in shuf.items()))
    print(f"  latent participation ratio {rank['participation_ratio']:.2f} of "
          f"{Z_all.shape[1]} dimensions; "
          f"{rank['n_components_for_0.99']} components hold 99% of the variance")
    probe_preds = {k: pr[k].pop("_predictions") for k in list(pr)}
    results["probes"] = {"per_descriptor": pr, "shuffled_control": shuf,
                         "latent_structure": rank,
                         "note": "R2_cv is 5-fold held out; targets are per-image "
                                 "MEASURED descriptors, never the requested setting"}

    # ---------------------------------------------------------------- stage 8
    banner("STAGE 8  dCmax/dpixel saliency")
    sal_idx = stratified(formulation, max(args.per_formulation // 3, 2))
    print(f"  measured on {len(sal_idx)} micrographs, "
          f"{len(sal_idx) // len(gen.FORMULATIONS)} from each of "
          f"{len(gen.FORMULATIONS)} formulations")
    sal_res = sal_mod.analyse(model0, images[sal_idx], D, desc[sal_idx],
                              seed=0, device=device)
    results["saliency_sample"] = {"n_images": int(len(sal_idx)),
                                  "per_formulation": int(len(sal_idx)
                                                         // len(gen.FORMULATIONS)),
                                  "selection": "stratified across all formulations"}
    sal_map = sal_res.pop("_saliency")
    sal_ctrl = sal_res.pop("_saliency_control")
    results["saliency"] = sal_res

    # figure 4 panel c reads this. Written HERE, in the run that produced the saliency
    # map, so a stale copy from an earlier run can never be drawn beside fresh panels.
    written = sal_mod.write_mechanism_npz(OUT, sal_map, desc[sal_idx], D)
    print(f"  wrote {written.name} for figure 4 panel c")

    # ---------------------------------------------------------------- stage 9
    banner("STAGE 9  degeneracy -- measuring the known non-uniqueness, not finding it")
    deg = degeneracy.analyse(plasma_obs, desc, formulation,
                             list(gen.DESCRIPTOR_NAMES), tolerance_pct=1.0)
    results["degeneracy"] = deg

    # ---------------------------------------------------------------- stage 10
    banner("STAGE 10 noise robustness -- batch-level variability the image cannot see")
    noise_rows = []
    levels = (0.0, 0.03, 0.05, 0.10) if not args.quick else (0.0, 0.10)
    for cv in levels:
        rng = np.random.default_rng(4242)
        if cv > 0:
            factor = np.exp(rng.normal(0.0, cv, size=(len(plasma_obs), 1)))
        else:
            factor = np.ones((len(plasma_obs), 1))
        noisy = (plasma_obs * factor).astype(np.float32)
        t = fit(images[internal_mask], noisy[internal_mask], D,
                epochs=args.lofo_epochs, seed=0, device=device)
        p_ext, _, _ = predict(t["model"], images[external_mask], D, device=device)
        fl = val.formulation_level(noisy[external_mask], p_ext,
                                   formulation[external_mask])
        r = fl["per_formulation"][0]
        il = val.image_level(noisy[external_mask], p_ext)
        noise_rows.append({
            "batch_cv": cv,
            "external_pe_cmax": r["pe_cmax"], "external_pe_auc": r["pe_auc"],
            "external_image_level_abs_pe_cmax": il["mean_abs_pe_cmax"],
            "external_image_level_abs_pe_auc": il["mean_abs_pe_auc"],
            "minutes": t["seconds"] / 60.0,
        })
        print(f"  batch CV {cv * 100:4.1f}%: formulation-level %PE Cmax "
              f"{r['pe_cmax']:+6.2f} AUC {r['pe_auc']:+6.2f}  |  image-level |%PE| "
              f"Cmax {il['mean_abs_pe_cmax']:5.2f} AUC {il['mean_abs_pe_auc']:5.2f}")
    results["noise_robustness"] = {
        "description": "log-normal multiplicative factor applied per curve, "
                       "representing batch-to-batch variability the micrograph "
                       "cannot possibly encode",
        "levels": noise_rows,
    }

    # ---------------------------------------------------------------- stage 11
    banner("STAGE 11 export arrays and the interactive page's data")
    np.savez_compressed(
        OUT / "arrays.npz",
        descriptors=desc, formulation=formulation, spans=data["spans"],
        plasma_obs=plasma_obs, plasma_pred=pred_all.astype(np.float32),
        release_obs=obs["release_rate"], params_true=obs["params_true"],
        params_pred=params_all.astype(np.float32), latent=Z_all.astype(np.float32),
        saliency=sal_map.astype(np.float32),
        saliency_control=sal_ctrl.astype(np.float32),
        saliency_index=sal_idx,
        images_saliency=images[sal_idx, 0].astype(np.uint8),
        probe_predictions=np.stack([probe_preds[n] for n in gen.DESCRIPTOR_NAMES], 1),
        time_grid=np.arange(N_STEPS) * DT,
    )
    print(f"  wrote {OUT / 'arrays.npz'}")
    torch.save(models[0].state_dict(), OUT / "model-seed0.pt")
    print(f"  wrote {OUT / 'model-seed0.pt'} "
          f"(seed-0 weights, so any downstream analysis can be redone "
          f"without refitting)")

    stride = 4
    cards = []
    for fi in range(len(gen.FORMULATIONS)):
        idx = np.where(formulation == fi)[0]
        order = idx[np.argsort(desc[idx, 1])]
        picks = order[np.linspace(0, len(order) - 1, min(6, len(order))).astype(int)]
        for i in picks:
            twin, twin_dist = degeneracy.nearest_cross_formulation_twin(
                plasma_obs, formulation, int(i))
            cards.append({
                "i": int(i), "f": int(fi),
                "img": pack_image(images[i, 0]),
                "phi": round(float(desc[i, 0]), 4),
                "tau": round(float(desc[i, 1]), 3),
                "surf": round(float(desc[i, 2]), 4),
                "ssa": round(float(desc[i, 3]), 4),
                "obs": [round(float(v), 6) for v in plasma_obs[i, ::stride]],
                "pred": [round(float(v), 6) for v in pred_all[i, ::stride]],
                "rate": [round(float(v), 6) for v in obs["release_rate"][i, ::stride]],
                "twin": int(twin), "twin_dist": round(twin_dist, 3),
                "twin_img": pack_image(images[twin, 0]),
                "twin_phi": round(float(desc[twin, 0]), 4),
                "twin_tau": round(float(desc[twin, 1]), 3),
                "twin_f": int(formulation[twin]),
                "twin_obs": [round(float(v), 6) for v in plasma_obs[twin, ::stride]],
                "pe_cmax": round(float(val.percent_prediction_error(
                    cmax(plasma_obs[i]), cmax(pred_all[i]))), 3),
                "pe_auc": round(float(val.percent_prediction_error(
                    auc(plasma_obs[i]), auc(pred_all[i]))), 3),
            })
    explorer = {
        "t": [round(float(v), 3) for v in (np.arange(N_STEPS) * DT)[::stride]],
        "formulations": [{"i": i, "phi": p, "L": L}
                         for i, (p, L) in enumerate(gen.FORMULATIONS)],
        "external": ext,
        "grid": gen.GRID,
        "surface_depth": gen.SURFACE_DEPTH,
        "cards": cards,
        "gate": {"internal": val.INTERNAL_THRESHOLD,
                 "external": val.EXTERNAL_THRESHOLD},
        "headline": results["training"]["summary"],
    }
    (OUT / "explorer-data.json").write_text(json.dumps(explorer, separators=(",", ":")))
    print(f"  wrote {OUT / 'explorer-data.json'} "
          f"({(OUT / 'explorer-data.json').stat().st_size / 1024:.0f} kB, "
          f"{len(cards)} micrographs)")

    # ---------------------------------------------------------------- done
    results["run"]["total_minutes"] = (time.perf_counter() - t_start) / 60.0
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float))
    banner("DONE")
    print(f"  total wall time {results['run']['total_minutes']:.2f} min")
    print(f"  wrote {OUT / 'results.json'}")
    print(f"\n  HEADLINE")
    print(f"    encoder parameters                {n_params:,}")
    print(f"    dataset                           {len(images)} micrographs in "
          f"{data['seconds']:.1f} s")
    print(f"    external hold-out |%PE| Cmax      {ext_c.mean():.2f} +/- {ext_c.std():.2f} "
          f"(threshold {val.EXTERNAL_THRESHOLD})")
    print(f"    external hold-out |%PE| AUC       {ext_a.mean():.2f} +/- {ext_a.std():.2f} "
          f"(threshold {val.EXTERNAL_THRESHOLD})")
    print(f"    LOFO internal mean |%PE| Cmax     {lofo['mean_abs_pe_cmax']:.2f} "
          f"(threshold {val.INTERNAL_THRESHOLD})")
    print(f"    LOFO internal mean |%PE| AUC      {lofo['mean_abs_pe_auc']:.2f} "
          f"(threshold {val.INTERNAL_THRESHOLD})")
    for name in gen.DESCRIPTOR_NAMES:
        print(f"    probe R2_cv {name:22s} {pr[name]['r2_cv']:.3f}")


if __name__ == "__main__":
    main()
