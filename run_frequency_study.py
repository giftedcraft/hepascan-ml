"""Test whether three drive frequencies recover simulated shear-wave dispersion."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

import numpy as np

import hosa_ml as hosa
from run_spectral_study import STIFFNESSES_KPA


DRIVE_HZ = (35, 50, 75)
METHODS = ("spectral", "spectral-consensus")


def evaluate(case):
    seed, stiffness, rheology, backend = case
    readings = {}
    for drive in DRIVE_HZ:
        settings = {}
        rf, speed, fs, prf = hosa.simulate_vcte_scan(
            stiffness, seed=seed, duration_s=0.105, n_scatterers=400, snr_db=34,
            simulation_model="physiological", shear_rheology=rheology, rf_backend=backend,
            tissue_model="heterogeneous", drive_hz=drive, metadata=settings,
        )
        maps, depth, quality, usable = hosa.rf_motion_maps(rf, fs, prf, hosa.PROBE_CENTER_HZ, 1540, (0.00065,))
        estimates = {
            method: asdict(hosa.estimate_from_motion(
                maps[0.00065], depth, quality, usable, prf, method, drive_hz=drive,
            ))
            for method in METHODS
        }
        readings[drive] = {"reference_speed_m_s": speed, "outcomes": estimates}
    return {"seed": seed, "apparent_nominal_kpa_at_50_hz": stiffness, "material": rheology,
            "rf_backend": backend, "frequencies": readings}


def summary(results, planned):
    totals = {}
    for method in METHODS:
        valid = []
        frequency_summary = {}
        for drive in DRIVE_HZ:
            scans = [row["frequencies"][drive] for row in results]
            measured = [scan["outcomes"][method]["shear_speed_m_s"] for scan in scans]
            errors = [abs(value - scan["reference_speed_m_s"])
                      for value, scan in zip(measured, scans) if value is not None]
            frequency_summary[drive] = {"accepted": len(errors), "retakes": len(scans) - len(errors),
                                        "accepted_mae_m_s": float(np.mean(errors)) if errors else None}
        for row in results:
            low, high = (row["frequencies"][drive] for drive in (DRIVE_HZ[0], DRIVE_HZ[-1]))
            estimated_low = low["outcomes"][method]["shear_speed_m_s"]
            estimated_high = high["outcomes"][method]["shear_speed_m_s"]
            if estimated_low is None or estimated_high is None:
                continue
            scale = np.log(DRIVE_HZ[-1] / DRIVE_HZ[0])
            true_index = np.log(high["reference_speed_m_s"] / low["reference_speed_m_s"]) / scale
            estimated_index = np.log(estimated_high / estimated_low) / scale
            valid.append((true_index, estimated_index))
        totals[method] = {
            "frequency_results": frequency_summary, "both_endpoints_returned": len(valid),
            "dispersion_index_mae": float(np.mean([abs(truth - estimate) for truth, estimate in valid])) if valid else None,
            "direction_correct": int(sum((truth > 0) == (estimate > 0) for truth, estimate in valid)),
        }
    return {"planned_targets": planned, "completed_targets": len(results), "methods": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--replicates", type=int, default=4)
    parser.add_argument("--rf-backend", choices=hosa.RF_BACKENDS, default="bandlimited")
    parser.add_argument("--seed", type=int, default=86205)
    args = parser.parse_args()
    if min(args.replicates, args.workers) < 1:
        parser.error("Replicates and workers must be positive.")
    rng = np.random.default_rng(args.seed)
    cases = [(int(rng.integers(2**32)), stiffness, rheology, args.rf_backend)
             for _, stiffness, rheology in product(range(args.replicates), STIFFNESSES_KPA, hosa.SHEAR_RHEOLOGIES)]
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    with (args.output / "frequency_results.jsonl").open("x", encoding="utf-8") as record:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(evaluate, cases):
                record.write(json.dumps(row, allow_nan=False) + "\n")
                record.flush()
                results.append(row)
                staging = args.output / "summary.tmp"
                staging.write_text(json.dumps(summary(results, len(cases)), indent=2, allow_nan=False) + "\n",
                                   encoding="utf-8")
                staging.replace(args.output / "summary.json")
                print(f"Completed material target {len(results)}/{len(cases)}", flush=True)


if __name__ == "__main__":
    main()
