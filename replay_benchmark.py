"""Compare new methods on an existing benchmark cohort without changing its scans."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

import hosa_ml as hosa
from analyze_simulation import load_records


_anatomy = None
_current = None
_candidate = None
_scatterers = 400


def prepare(case_path, model_path, candidate_path, scatterers):
    global _anatomy, _current, _candidate, _scatterers
    _anatomy = hosa.load_ircad_anatomy(case_path) if case_path else None
    _current = hosa.load_depth_weights(model_path)
    _candidate = hosa.load_depth_weights(candidate_path)
    _scatterers = scatterers


def replay(row):
    settings = row["conditions"]
    artifacts = settings["artifacts"]
    case_anatomy = _anatomy if row["group"] == "ircad" else None
    if row["group"] == "ircad" and case_anatomy is None:
        raise ValueError("An IRCAD capture requires the benchmark's original anatomy ZIP.")
    rf, reference_speed, fs, prf = hosa.simulate_vcte_scan(
        row["nominal_kpa"], seed=row["seed"], n_scatterers=_scatterers, artifact=artifacts[0] if artifacts else "clean",
        extra_artifacts=artifacts[1:], snr_db=settings["snr_db"], tissue_model=settings["tissue_model"],
        duration_s=settings["duration_s"], simulation_model=settings["simulation_model"], anatomy=case_anatomy,
    )
    reference_kpa = float(hosa.speed_to_kpa(reference_speed))
    if not np.isclose(reference_kpa, row["reference_kpa"], atol=1e-8, rtol=1e-8):
        raise ValueError(f"Replayed case {row['seed']} has a different reference stiffness.")
    maps, depth, quality, usable = hosa.rf_motion_maps(rf, fs, prf, hosa.PROBE_CENTER_HZ, 1540, (0, 0.00065))
    phase_rows = hosa.prepare_phase_rows(maps[0], depth, prf, rf_quality=quality, usable=usable)
    outcomes = {
        "robust": asdict(hosa.estimate_from_rows(phase_rows, "waveform")),
        "current_ml": asdict(hosa.estimate_from_rows(phase_rows, "waveform-ml", _current)),
        "candidate_ml": asdict(hosa.estimate_from_rows(phase_rows, "waveform-ml", _candidate)),
        "spectral": asdict(hosa.estimate_from_motion(maps[0.00065], depth, quality, usable, prf, "spectral")),
        "spectral-consensus": asdict(hosa.estimate_from_motion(
            maps[0.00065], depth, quality, usable, prf, "spectral-consensus",
        )),
        "spectral-multilag": asdict(hosa.predict_stiffness(rf, fs, prf, method="spectral-multilag")),
    }
    for name in ("robust", "current_ml", "candidate_ml"):
        original, rerun = row["outcomes"][name]["stiffness_kpa"], outcomes[name]["stiffness_kpa"]
        if (original is None) != (rerun is None) or (
            original is not None and not np.isclose(original, rerun, atol=0.001, rtol=1e-5)
        ):
            raise ValueError(f"Replayed case {row['seed']} disagrees with the saved {name} measurement.")
    errors = {
        name: None if outcome["stiffness_kpa"] is None else abs(outcome["stiffness_kpa"] - reference_kpa)
        for name, outcome in outcomes.items()
    }
    return row | {"outcomes": outcomes, "errors_kpa": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--start", type=int, default=0, help="Zero-based starting record in the benchmark log.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--model", type=Path, help="Path to the original model if the benchmark folder has moved.")
    parser.add_argument("--ircad-case", type=Path, help="Path to the original anatomy ZIP if the benchmark folder has moved.")
    args = parser.parse_args()
    if min(args.workers, args.limit) < 1 or args.start < 0:
        parser.error("The replay limit and worker count must be positive. The starting record must be nonnegative.")
    config = json.loads((args.benchmark / "config.json").read_text(encoding="utf-8"))
    data = list(load_records(args.benchmark / "held_out.jsonl"))[args.start:args.start + args.limit]
    if not data:
        parser.error("The original benchmark has not logged a complete held-out record yet.")
    model_path = args.model or Path(config["model"])
    if not model_path.is_file():
        parser.error("The original depth-weight model is missing. Supply its location with --model.")
    candidate_path = args.benchmark / "candidate_depth_weights.joblib"
    if not candidate_path.is_file():
        parser.error("The benchmark folder is missing candidate_depth_weights.joblib.")
    anatomy_path = None
    if any(row["group"] == "ircad" for row in data):
        configured_path = config.get("ircad_case")
        anatomy_path = args.ircad_case or (Path(configured_path) if configured_path else None)
        if anatomy_path is None or not anatomy_path.is_file():
            parser.error("The selected records need the original anatomy ZIP. Supply it with --ircad-case.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    setup = (anatomy_path, model_path, candidate_path, config["scatterers"])
    with args.output.open("x", encoding="utf-8") as records:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=prepare, initargs=setup) as pool:
            for index, result in enumerate(pool.map(replay, data), start=1):
                records.write(json.dumps(result, allow_nan=False) + "\n")
                records.flush()
                print(f"Verified replay {index}/{len(data)}", flush=True)


if __name__ == "__main__":
    main()
