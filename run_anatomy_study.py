"""Test synthetic echo estimation across multiple public IRCAD geometries."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np

import hosa_ml as hosa
from run_spectral_study import STIFFNESSES_KPA, measure_methods


METHODS = ("waveform-ml", "spectral", "spectral-consensus", "spectral-multilag")
get_anatomy = lru_cache(maxsize=2)(hosa.load_ircad_anatomy)


def evaluate(case):
    case_zip, seed, stiffness, backend = case
    anatomy = get_anatomy(case_zip)
    settings = {}
    try:
        rf, speed, fs, prf = hosa.simulate_vcte_scan(
            stiffness, seed=seed, n_scatterers=400, snr_db=30, anatomy=anatomy,
            simulation_model="physiological", tissue_model="heterogeneous", rf_backend=backend,
            metadata=settings,
        )
    except ValueError as error:
        if not str(error).startswith("No suitable vessel-bearing scan window"):
            raise
        return {"group": case_zip.stem, "seed": seed, "geometry_error": str(error)}
    reference_kpa = float(hosa.speed_to_kpa(speed))
    outcomes, errors = measure_methods(rf, fs, prf, reference_kpa, METHODS)
    return {
        "group": case_zip.stem, "seed": seed, "cluster": str(seed), "nominal_kpa": stiffness,
        "reference_kpa": reference_kpa, "conditions": settings, "outcomes": outcomes, "errors_kpa": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--replicates", type=int, default=4)
    parser.add_argument("--rf-backend", choices=hosa.RF_BACKENDS, default="pymust")
    parser.add_argument("--seed", type=int, default=81192)
    args = parser.parse_args()
    if min(args.replicates, args.workers) < 1:
        parser.error("Replicates and workers must be positive.")
    if len({path.stem for path in args.cases}) != len(args.cases):
        parser.error("Each source case needs a unique archive name.")
    rng = np.random.default_rng(args.seed)
    targets = [(int(rng.integers(2**32)), stiffness)
               for _, stiffness in product(range(args.replicates), STIFFNESSES_KPA)]
    cases = [(case_zip, seed, stiffness, args.rf_backend) for case_zip in args.cases for seed, stiffness in targets]
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "held_out.jsonl").open("x", encoding="utf-8") as records:
        with (args.output / "geometry_rejections.jsonl").open("x", encoding="utf-8") as rejected:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for index, row in enumerate(pool.map(evaluate, cases), start=1):
                    selected = rejected if "geometry_error" in row else records
                    selected.write(json.dumps(row, allow_nan=False) + "\n")
                    selected.flush()
                    if index % len(targets) == 0 or index == len(cases):
                        print(f"Completed {index}/{len(cases)} scheduled captures", flush=True)


if __name__ == "__main__":
    main()
