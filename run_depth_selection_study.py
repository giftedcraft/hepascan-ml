"""Quantify the value of an independently supplied liver capsule depth."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

import numpy as np

import hosa_ml as hosa
from liver_simulation import LiverScanPhysics
from run_spectral_study import STIFFNESSES_KPA


METHODS = ("waveform-ml", "spectral-consensus")


def evaluate(case):
    seed, stiffness, artifact, backend = case
    conditions = {}
    rf, speed, fs, prf = hosa.simulate_vcte_scan(
        stiffness, seed=seed, n_scatterers=400, snr_db=28, simulation_model="physiological",
        tissue_model="heterogeneous", artifact=artifact, metadata=conditions, rf_backend=backend,
    )
    physics = LiverScanPhysics(**conditions["physics"])
    capsule_mm = float(1000 * physics.acoustic_depth(physics.capsule_m, 1540))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 331]))
    offset_mm = float(rng.uniform(-3, 3))
    choices = (
        ("fixed-window", ()), ("known-capsule", ((0, capsule_mm + 3),)),
        ("approximate-capsule", ((0, capsule_mm + offset_mm + 3),)),
    )
    reference = float(hosa.speed_to_kpa(speed))
    rows = []
    for label, excluded in choices:
        outcomes = {
            method: asdict(hosa.predict_stiffness(rf, fs, prf, method=method, exclude_depth_mm=excluded))
            for method in METHODS
        }
        errors = {
            method: None if value["stiffness_kpa"] is None else abs(value["stiffness_kpa"] - reference)
            for method, value in outcomes.items()
        }
        rows.append({
            "group": label, "cluster": str(seed), "seed": seed, "reference_kpa": reference,
            "nominal_kpa": stiffness, "conditions": conditions | {"capsule_apparent_mm": capsule_mm,
                                                                 "approximate_capsule_offset_mm": offset_mm},
            "outcomes": outcomes, "errors_kpa": errors,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replicates", type=int, default=6)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--rf-backend", choices=hosa.RF_BACKENDS, default="pymust")
    parser.add_argument("--seed", type=int, default=54101)
    args = parser.parse_args()
    if min(args.replicates, args.workers) < 1:
        parser.error("Replicates and workers must be positive.")
    rng = np.random.default_rng(args.seed)
    cases = [(int(rng.integers(2**32)), stiffness, artifact, args.rf_backend)
             for _, stiffness, artifact in product(range(args.replicates), STIFFNESSES_KPA, ("clean", "large-vessel"))]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for index, rows in enumerate(pool.map(evaluate, cases), start=1):
                for row in rows:
                    output.write(json.dumps(row, allow_nan=False) + "\n")
                output.flush()
                if index % 4 == 0 or index == len(cases):
                    print(f"Completed original captures {index}/{len(cases)}", flush=True)


if __name__ == "__main__":
    main()
