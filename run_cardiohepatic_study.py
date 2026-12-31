"""Test a synthetic venous-flow cue for separating two effects on liver stiffness."""

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_simulation import load_records


FLOW_LINKS = {"assumed": 0.9, "weaker": 0.4, "no_link": 0.0}


def virtual_cases(rows, method, seed):
    """Reuse each recorded RF outcome as the shared observation of two virtual cases."""
    rng = np.random.default_rng(seed)
    time = np.arange(0, 4, 0.025)
    cases = []
    for row in rows:
        total = row["reference_kpa"]
        measured = row["outcomes"][method]["stiffness_kpa"]
        for congestion_fraction in (rng.uniform(0, 0.08), rng.uniform(0.14, 0.38)):
            baseline = total * (1 - congestion_fraction)
            heart_frequency = rng.uniform(0.8, 1.5)
            pulse = np.sin(2 * np.pi * heart_frequency * time + rng.uniform(0, 2 * np.pi))
            mean_flow = rng.uniform(0.09, 0.18)
            # Background variability and a baseline-stiffness term let flow overlap
            # between categories. These coefficients define an experiment, not physiology.
            variation = rng.uniform(0.05, 0.26) + 0.004 * baseline
            noise = rng.normal(0, 0.012, len(time))
            features = {}
            for name, gain in FLOW_LINKS.items():
                velocity = mean_flow * (1 + (variation + gain * congestion_fraction) * pulse) + noise
                low, high = np.quantile(velocity, [0.1, 0.9])
                features[name] = float((high - low) / np.mean(velocity))
            cases.append({
                "rf_seed": row["seed"], "measured_total_kpa": measured,
                "baseline_stiffness_kpa": baseline, "simulated_congestion_increment_kpa": total - baseline,
                "flow_features": features,
            })
    return cases


def design(cases, flow=None):
    measured = np.array([case["measured_total_kpa"] for case in cases])
    columns = [np.ones(len(cases)), measured]
    if flow:
        pulsatility = np.array([case["flow_features"][flow] for case in cases])
        columns.extend((pulsatility, measured * pulsatility))
    return np.column_stack(columns)


def score(predicted, target, threshold):
    elevated = target >= threshold
    called_elevated = predicted >= threshold
    return {
        "baseline_mae_kpa": float(np.mean(np.abs(predicted - target))),
        "within_2_kpa": int(np.count_nonzero(np.abs(predicted - target) <= 2)),
        "virtual_false_elevations": int(np.count_nonzero(~elevated & called_elevated)),
        "virtual_missed_elevations": int(np.count_nonzero(elevated & ~called_elevated)),
    }


def run_study(training, evaluation, method, threshold=12):
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("The experimental threshold must be positive and finite.")
    if {row["seed"] for row in training} & {row["seed"] for row in evaluation}:
        raise ValueError("Training and evaluation must use separate RF simulation seeds.")
    simulated_train = virtual_cases(training, method, seed=651)
    simulated_eval = virtual_cases(evaluation, method, seed=402)
    fit = [case for case in simulated_train if case["measured_total_kpa"] is not None]
    test = [case for case in simulated_eval if case["measured_total_kpa"] is not None]
    if len(fit) < 12 or not test:
        raise ValueError("Too few returned readings to train and test the study.")
    train_target = np.array([case["baseline_stiffness_kpa"] for case in fit])
    target = np.array([case["baseline_stiffness_kpa"] for case in test])
    stiffness_fit = np.linalg.lstsq(design(fit), train_target, rcond=None)[0]
    flow_fit = np.linalg.lstsq(design(fit, "assumed"), train_target, rcond=None)[0]
    stiffness_only = design(test) @ stiffness_fit
    with_flow = {name: design(test, name) @ flow_fit for name in FLOW_LINKS}
    summary = {
        "measurement_method": method,
        "training_rf_captures": len(training),
        "test_rf_captures": len(evaluation),
        "test_rf_captures_with_reading": len(test) // 2,
        "test_virtual_cases": len(simulated_eval),
        "test_virtual_cases_with_reading": len(test),
        "test_virtual_retakes": len(simulated_eval) - len(test),
        "experimental_threshold_kpa": threshold,
        "virtual_elevations_among_returned_cases": int(np.count_nonzero(target >= threshold)),
        "uncorrected": score(design(test)[:, 1], target, threshold),
        "learned_stiffness_only": score(stiffness_only, target, threshold),
        "learned_stiffness_and_simulated_flow": {
            name: score(predicted, target, threshold) for name, predicted in with_flow.items()
        },
    }
    for case in simulated_eval:
        case["predictions_kpa"] = None
    for index, case in enumerate(test):
        case["predictions_kpa"] = {"stiffness_only": float(stiffness_only[index]),
                                  **{name: float(values[index]) for name, values in with_flow.items()}}
    return summary, simulated_eval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path, help="Path for the summary JSON.")
    parser.add_argument("--method", default="spectral-consensus")
    parser.add_argument("--experimental-threshold", type=float, default=12)
    args = parser.parse_args()
    try:
        summary, cases = run_study(list(load_records(args.training)), list(load_records(args.evaluation)),
                                   args.method, args.experimental_threshold)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        args.output.with_suffix(".jsonl").write_text(
            "".join(json.dumps(case, allow_nan=False) + "\n" for case in cases), encoding="utf-8",
        )
        print(json.dumps(summary, indent=2, allow_nan=False))
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
