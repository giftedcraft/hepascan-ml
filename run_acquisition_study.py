"""Compare capture duration and pulse rate on identical simulated tissue."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np

import hosa_ml as hosa
from run_spectral_study import Case, STIFFNESSES_KPA, measure_methods


BASE_RATE_HZ = 6000
DURATIONS_MS = (60, 80, 100)
LINE_RATES_HZ = (1500, 3000)


def evaluate(case):
    scenario, artifact, extra, snr_db = case.scenario
    metadata = {}
    full_rf, speed, fs, _ = hosa.simulate_vcte_scan(
        case.stiffness_kpa, prf=BASE_RATE_HZ, duration_s=max(DURATIONS_MS) / 1000,
        n_scatterers=case.scatterers, seed=case.seed, tissue_model="heterogeneous",
        snr_db=snr_db, artifact=artifact, extra_artifacts=extra, simulation_model="physiological",
        shear_rheology=case.rheology, metadata=metadata,
    )
    reference_kpa = float(hosa.speed_to_kpa(speed))
    rows = []
    for pulse_rate, duration_ms in product(LINE_RATES_HZ, DURATIONS_MS):
        stride = BASE_RATE_HZ // pulse_rate
        count = round(BASE_RATE_HZ * duration_ms / 1000)
        rf = full_rf[:, :count:stride]
        outcomes, errors = measure_methods(rf, fs, pulse_rate, reference_kpa)
        rows.append({
            "group": f"{pulse_rate}-Hz_{duration_ms}-ms", "cluster": str(case.seed), "seed": case.seed,
            "nominal_kpa": case.stiffness_kpa, "reference_kpa": reference_kpa,
            "conditions": metadata | {"duration_s": duration_ms / 1000, "prf_hz": pulse_rate, "scenario": scenario},
            "outcomes": outcomes, "errors_kpa": errors,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--replicates", type=int, default=2)
    parser.add_argument("--scatterers", type=int, default=400)
    parser.add_argument("--seed", type=int, default=75729)
    args = parser.parse_args()
    if min(args.replicates, args.scatterers, args.workers) < 1:
        parser.error("Replicates, scatterers, and workers must be positive.")
    rng = np.random.default_rng(args.seed)
    scenarios = (("clean", "clean", (), 32), ("large-vessel", "large-vessel", (), 29))
    cases = [
        Case(int(rng.integers(2**32)), stiffness, rheology, scenario, replicate, args.scatterers)
        for replicate, stiffness, rheology, scenario in product(
            range(args.replicates), STIFFNESSES_KPA, hosa.SHEAR_RHEOLOGIES, scenarios,
        )
    ]
    order = rng.permutation(len(cases))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        print(f"Planned original captures: {len(cases)} with {len(LINE_RATES_HZ) * len(DURATIONS_MS)} settings each.")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for index, rows in enumerate(pool.map(evaluate, (cases[i] for i in order)), start=1):
                for row in rows:
                    output.write(json.dumps(row, allow_nan=False) + "\n")
                output.flush()
                print(f"Completed original captures {index}/{len(cases)}", flush=True)


if __name__ == "__main__":
    main()
