"""Compare three measurement methods on the same synthetic RF captures."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

import hosa_ml as hosa


METHODS = ("waveform-ml", "spectral-point", "spectral")
STIFFNESSES_KPA = (6, 12, 21, 36)
SCENARIOS = (
    ("clean", "clean", (), 32),
    ("large-vessel", "large-vessel", (), 32),
    ("weak-deep-echo", "attenuation", (), 25),
    ("motion", "motion", (), 29),
    ("compound", "large-vessel", ("dropout",), 24),
    ("ircad", "clean", (), 32),
)
_anatomy = None


@dataclass(frozen=True)
class Case:
    seed: int
    stiffness_kpa: float
    rheology: str
    scenario: tuple
    replicate: int
    scatterers: int
    methods: tuple = METHODS
    rf_backend: str = "pymust"


def load_case_anatomy(path):
    global _anatomy
    _anatomy = hosa.load_ircad_anatomy(path) if path else None


def measure_methods(rf, fs, prf, reference_kpa, methods=METHODS):
    windows = tuple(dict.fromkeys(hosa.tracking_window_for(method) for method in methods))
    maps, depth, quality, usable = hosa.rf_motion_maps(rf, fs, prf, hosa.PROBE_CENTER_HZ, 1540, windows)
    model = hosa.load_depth_weights(hosa.MODEL_PATH)
    outcomes = {
        method: asdict(hosa.estimate_from_motion(
            maps[hosa.tracking_window_for(method)], depth, quality, usable, prf, method, model,
        ))
        for method in methods if method not in ("spectral-multilag", "hybrid")
    }
    if "spectral-multilag" in methods:
        outcomes["spectral-multilag"] = asdict(hosa.predict_stiffness(rf, fs, prf, method="spectral-multilag"))
    if "hybrid" in methods:
        outcomes["hybrid"] = asdict(hosa.predict_stiffness(rf, fs, prf, method="hybrid"))
    errors = {}
    for method, result in outcomes.items():
        measured = result["stiffness_kpa"]
        errors[method] = None if measured is None else abs(measured - reference_kpa)
    return outcomes, errors


def evaluate(case):
    group, artifact, extra, snr_db = case.scenario
    conditions = {}
    rf, speed, fs, prf = hosa.simulate_vcte_scan(
        case.stiffness_kpa, seed=case.seed, n_scatterers=case.scatterers, snr_db=snr_db,
        tissue_model="heterogeneous", simulation_model="physiological", shear_rheology=case.rheology,
        artifact=artifact, extra_artifacts=extra, anatomy=_anatomy if group == "ircad" else None,
        metadata=conditions, rf_backend=case.rf_backend,
    )
    reference_kpa = float(hosa.speed_to_kpa(speed))
    outcomes, errors = measure_methods(rf, fs, prf, reference_kpa, case.methods)
    return {
        "group": group, "seed": case.seed, "cluster": f"{case.stiffness_kpa}-{case.replicate}",
        "nominal_kpa": case.stiffness_kpa, "reference_kpa": reference_kpa,
        "conditions": conditions, "outcomes": outcomes, "errors_kpa": errors,
    }


def design(replicates, seed, scatterers, include_ircad, methods=METHODS, rf_backend="pymust"):
    rng = np.random.default_rng(seed)
    scenarios = SCENARIOS if include_ircad else SCENARIOS[:-1]
    cases = []
    for replicate in range(replicates):
        for stiffness in STIFFNESSES_KPA:
            same_target_seed = int(rng.integers(2**32))
            for rheology in hosa.SHEAR_RHEOLOGIES:
                cases.extend(Case(same_target_seed, stiffness, rheology, scenario, replicate, scatterers,
                                  methods, rf_backend)
                             for scenario in scenarios)
    # Each prefix covers different depths, materials and artifacts when viewed live.
    return [cases[index] for index in rng.permutation(len(cases))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New JSONL file for per-scan results.")
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--seed", type=int, default=84221)
    parser.add_argument("--scatterers", type=int, default=400)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--ircad-case", type=Path)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--consensus", action="store_true", help="Include the spectral subset-agreement experiment.")
    comparison.add_argument("--multilag", action="store_true", help="Compare adjacent and two-pulse tracking.")
    comparison.add_argument("--hybrid", action="store_true", help="Compare the learned waveform confirmation rule.")
    parser.add_argument("--rf-backend", choices=hosa.RF_BACKENDS, default="pymust")
    args = parser.parse_args()
    if min(args.replicates, args.scatterers, args.workers) < 1:
        parser.error("Replicates, scatterers, and workers must be positive.")
    methods = (*METHODS, "spectral-consensus") if args.consensus else METHODS
    if args.multilag:
        methods = ("waveform-ml", "spectral-consensus", "spectral-multilag")
    if args.hybrid:
        methods = ("waveform-ml", "spectral", "spectral-consensus", "hybrid")
    cases = design(args.replicates, args.seed, args.scatterers, args.ircad_case is not None, methods, args.rf_backend)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        print(f"Planned captures: {len(cases)}", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=load_case_anatomy,
                                 initargs=(args.ircad_case,)) as pool:
            for index, result in enumerate(pool.map(evaluate, cases), start=1):
                output.write(json.dumps(result, allow_nan=False) + "\n")
                output.flush()
                if index % 4 == 0 or index == len(cases):
                    print(f"Completed {index}/{len(cases)}", flush=True)


if __name__ == "__main__":
    main()
