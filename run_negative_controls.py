"""Check whether the estimators report stiffness when no shear wave was sent."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import hosa_ml as hosa
from run_spectral_study import measure_methods


METHODS = ("waveform-ml", "spectral", "spectral-consensus", "spectral-multilag")
PRESETS = (("clean", ()), ("probe-vibration", ()), ("motion", ()),
           ("probe-vibration", ("reverberation",)))


def evaluate(case):
    seed, artifact, extra, backend = case
    conditions = {}
    rf, speed, fs, prf = hosa.simulate_vcte_scan(
        12, seed=seed, n_scatterers=400, snr_db=29, excitation_on=False,
        tissue_model="heterogeneous", simulation_model="physiological",
        artifact=artifact, extra_artifacts=extra, metadata=conditions, rf_backend=backend,
    )
    outcomes, _ = measure_methods(rf, fs, prf, float(hosa.speed_to_kpa(speed)), METHODS)
    return {"seed": seed, "group": "+".join((artifact, *extra)), "conditions": conditions, "outcomes": outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replicates", type=int, default=7)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--rf-backend", choices=hosa.RF_BACKENDS, default="pymust")
    parser.add_argument("--seed", type=int, default=7904)
    args = parser.parse_args()
    if min(args.replicates, args.workers) < 1:
        parser.error("Replicates and workers must be positive.")
    rng = np.random.default_rng(args.seed)
    cases = [(int(rng.integers(2**32)), artifact, extra, args.rf_backend)
             for _ in range(args.replicates) for artifact, extra in PRESETS]
    args.output.mkdir(parents=True, exist_ok=True)
    groups = {"all": {method: {"attempts": 0, "false_readings": 0} for method in METHODS}}
    summary = args.output / "summary.json"
    with (args.output / "negative_controls.jsonl").open("x", encoding="utf-8") as record:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for index, result in enumerate(pool.map(evaluate, cases), start=1):
                record.write(json.dumps(result, allow_nan=False) + "\n")
                record.flush()
                specific = groups.setdefault(result["group"], {
                    method: {"attempts": 0, "false_readings": 0} for method in METHODS
                })
                for method in METHODS:
                    for tally in (groups["all"][method], specific[method]):
                        tally["attempts"] += 1
                        tally["false_readings"] += result["outcomes"][method]["stiffness_kpa"] is not None
                staging = summary.with_suffix(".tmp")
                staging.write_text(
                    json.dumps({"completed": index, "planned": len(cases), "groups": groups}, indent=2) + "\n",
                    encoding="utf-8",
                )
                staging.replace(summary)
                print(f"Completed negative control {index}/{len(cases)}", flush=True)


if __name__ == "__main__":
    main()
