"""Retrain RF depth weights on physical stiffness and benchmark them on held-out simulations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import joblib
import numpy as np

import hosa_ml as hosa
from liver_condition_scenarios import LIVER_SCENARIOS
from portal_simulation import PORTAL_SCENARIOS
from run_portal_hypertension_benchmark import RESEARCH_THRESHOLD_KPA, published_cohort_report


def simulate_scan(case):
    seed, stiffness, artifact = case[:3]
    fat_effect = case[3] if len(case) > 3 else None
    rng = np.random.default_rng(seed)
    rf, speed, fs, prf = hosa.simulate_vcte_scan(
        stiffness, seed=seed, n_scatterers=400, duration_s=0.06,
        snr_db=float(rng.uniform(27, 39)), tissue_model="heterogeneous", artifact=artifact,
        simulation_model="physiological", rf_backend="bandlimited", fat_acoustic_effect=fat_effect,
    )
    motion, depth, quality, usable = hosa.rf_motion_and_quality(rf, fs, prf, hosa.PROBE_CENTER_HZ, 1540.0)
    rows = hosa.prepare_phase_rows(motion, depth, prf, rf_quality=quality, usable=usable)
    return rows, speed


def score(results, reference):
    accepted = np.isfinite(results)
    errors = np.abs(results[accepted] - reference[accepted])
    # The threshold is applied to simulated stiffness and is not a clinical label.
    threshold_mismatch = (results[accepted] >= RESEARCH_THRESHOLD_KPA) != (
        reference[accepted] >= RESEARCH_THRESHOLD_KPA
    )
    return {
        "readings_returned": int(accepted.sum()),
        "retakes": int((~accepted).sum()),
        "mean_absolute_error_kpa_on_returned_readings": float(errors.mean()) if len(errors) else None,
        "within_2_kpa_of_reference": int(np.count_nonzero(errors <= 2)),
        "on_wrong_side_of_25_kpa_on_returned_readings": int(np.count_nonzero(threshold_mismatch)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--include-liver-conditions", action="store_true",
                        help="Include additional liver confounder scenarios and independent fat-related acoustic variation.")
    parser.add_argument("--comparison-model", type=Path, help="Optional earlier research weights to evaluate on the same holdout.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count.")
    previous = hosa.load_depth_weights(hosa.MODEL_PATH)
    rng = np.random.default_rng(800219 if args.include_liver_conditions else 361027)
    anchors = [value for scenario in PORTAL_SCENARIOS.values() for value in scenario.mean_stiffness_kpa]
    if args.include_liver_conditions:
        anchors.extend(value for scenario in LIVER_SCENARIOS.values() for value in scenario.stiffness_kpa)
    # Mix published anchors with ordinary simulator settings and near-threshold stress cases.
    train_values = anchors * 8 + rng.uniform(4, 24, 24).tolist() + rng.uniform(22, 28, 24).tolist()
    test_values = anchors * 5 + rng.uniform(4, 58, 18).tolist() + rng.uniform(22, 28, 18).tolist()
    artifacts = ("clean", "clean", "clean", "motion", "attenuation", "dropout")
    cases = [(int(seed), stiffness, artifacts[index % len(artifacts)])
             for index, (seed, stiffness) in enumerate(zip(
                 rng.choice(2**32, size=len(train_values) + len(test_values), replace=False),
                 train_values + test_values,
             ))]
    if args.include_liver_conditions:
        cases = [(*case, float(fat_effect)) for case, fat_effect in zip(cases, rng.uniform(0, 1, len(cases)))]
    captures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(simulate_scan, cases), 1):
            captures.append(result)
            if i % 24 == 0 or i == len(cases):
                print(f"Simulated {i}/{len(cases)} captures", flush=True)

    train, test = captures[:len(train_values)], captures[len(train_values):]
    candidate = hosa.train_depth_weights(train)
    reference = hosa.speed_to_kpa(np.array([speed for _, speed in test]))
    models = {"existing_model": previous, "retrained_model": candidate}
    if args.comparison_model:
        models["earlier_research_model"] = hosa.load_depth_weights(args.comparison_model)
    predictions = {
        name: np.array([hosa.estimate_from_rows(rows, "waveform-ml", model).stiffness_kpa
                        for rows, _ in test], dtype=float)
        for name, model in models.items()
    }
    common = np.isfinite(predictions["existing_model"]) & np.isfinite(predictions["retrained_model"])
    report = {
        "training_target": "Simulator's effective shear-wave speed, without disease labels",
        "published_nominal_stiffness_anchors_kpa": anchors,
        "training_scans": len(train),
        "training_scans_with_depth_rows": sum(rows is not None for rows, _ in train),
        "held_out_simulated_scans": len(test),
        "held_out_backend": "bandlimited",
        "additional_liver_scenarios": list(LIVER_SCENARIOS) if args.include_liver_conditions else [],
        "both_models_returned_a_reading": int(common.sum()),
        "held_out_simulation": {name: score(result, reference) for name, result in predictions.items()},
        "common_readings": {name: score(predictions[name][common], reference[common])
                            for name in ("existing_model", "retrained_model")},
        "public_clinical_comparison": "Unavailable. Both cohorts report already-computed stiffness and lack input RF.",
        "public_clinical_fixed_rule_reference": published_cohort_report(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    joblib.dump(candidate, args.output / "candidate_depth_weights.joblib")
    with (args.output / "held_out.jsonl").open("x", encoding="utf-8") as stream:
        for i, case in enumerate(cases[len(train_values):]):
            seed, nominal, artifact = case[:3]
            row = {"seed": seed, "nominal_kpa": nominal, "artifact": artifact, "reference_kpa": reference[i]}
            if args.include_liver_conditions:
                row["fat_acoustic_effect"] = case[3]
            row.update({name: float(result[i]) if np.isfinite(result[i]) else None
                        for name, result in predictions.items()})
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
