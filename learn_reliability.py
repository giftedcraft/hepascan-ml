"""Test whether learned scan reliability transfers between RF simulators."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from analyze_simulation import load_records


FEATURES = ("log_stiffness", "depth_span_mm", "spectral_coherence", "log_spectral_margin", "spectral_frequencies")
AGREEMENT_FEATURES = ("waveform_returned", "log_difference_from_waveform", "strict_spectral_returned")


def examples(records, method, tolerance, with_agreement=False):
    inputs, target, groups = [], [], []
    for row in records:
        result = row["outcomes"][method]
        value = result["stiffness_kpa"]
        if value is None:
            continue
        feature = [np.log(value), result["depth_span_mm"], result["spectral_coherence"],
                   np.log(max(result["spectral_margin"], 1e-6)), result["spectral_frequencies"]]
        if with_agreement:
            waveform = row["outcomes"]["waveform-ml"]["stiffness_kpa"]
            strict = row["outcomes"]["spectral"]["stiffness_kpa"]
            disagreement = abs(np.log(value / waveform)) if waveform is not None else 0
            feature.extend((waveform is not None, disagreement, strict is not None))
        if not np.all(np.isfinite(feature)):
            raise ValueError("A returned reading has missing or invalid reliability features.")
        inputs.append(feature)
        target.append(abs(value - row["reference_kpa"]) <= tolerance)
        groups.append(row["seed"])
    if not inputs:
        raise ValueError("No returned stiffness readings were available for this method.")
    return np.asarray(inputs), np.asarray(target), np.asarray(groups)


def train_reliability(features, hits):
    if len(hits) < 12 or np.count_nonzero(hits) < 3 or np.count_nonzero(~hits) < 3:
        raise ValueError("Training requires at least 12 accepted scans and three examples of each outcome.")
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-6)
    normalized = (features - mean) / scale
    design = np.column_stack((np.ones(len(hits)), normalized))
    labels = hits.astype(float)
    regularization = 0.08

    def loss(parameters):
        linear = design @ parameters
        value = np.mean(np.logaddexp(0, linear) - labels * linear)
        penalty = 0.5 * regularization * np.sum(parameters[1:]**2)
        gradient = ((expit(linear) - labels) @ design) / len(labels)
        gradient[1:] += regularization * parameters[1:]
        return value + penalty, gradient

    optimum = minimize(loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not optimum.success:
        raise RuntimeError(f"Reliability fitting failed: {optimum.message}")
    return {"mean": mean, "scale": scale, "intercept": optimum.x[0], "coefficients": optimum.x[1:]}


def score(model, features):
    return expit(model["intercept"] + ((features - model["mean"]) / model["scale"]) @ model["coefficients"])


def outcomes(scores, hits, total, threshold):
    kept = scores >= threshold
    accurate = int(np.count_nonzero(kept & hits))
    inaccurate = int(np.count_nonzero(kept & ~hits))
    return {"attempts": total, "within_tolerance": accurate, "outside_tolerance": inaccurate,
            "retakes": total - accurate - inaccurate}


def discrimination(scores, hits):
    good = np.count_nonzero(hits)
    bad = len(hits) - good
    if good == 0 or bad == 0:
        return None
    ranks = rankdata(scores)
    return float((np.sum(ranks[hits]) - good * (good + 1) / 2) / (good * bad))


def experiment(training_rows, evaluation_rows, method, tolerance, keep_fraction, seed, with_agreement=False):
    if not np.isfinite(tolerance) or tolerance <= 0 or not 0 < keep_fraction <= 1:
        raise ValueError("Tolerance must be positive and the keep fraction must be in (0, 1].")
    if {row["seed"] for row in training_rows} & {row["seed"] for row in evaluation_rows}:
        raise ValueError("Training and evaluation may not share simulated target seeds.")
    features, hits, groups = examples(training_rows, method, tolerance, with_agreement)
    targets = np.random.default_rng(seed).permutation(np.unique(groups))
    if len(targets) < 6:
        raise ValueError("Use at least six independent accepted target seeds before splitting.")
    calibration_targets = targets[:max(2, len(targets) // 4)]
    calibration = np.isin(groups, calibration_targets)
    model = train_reliability(features[~calibration], hits[~calibration])
    cal_scores = score(model, features[calibration])
    threshold = 0.0 if keep_fraction == 1 else float(np.quantile(cal_scores, 1 - keep_fraction))
    test_features, test_hits, test_groups = examples(evaluation_rows, method, tolerance, with_agreement)
    test_scores = score(model, test_features)
    return {
        "method": method, "tolerance_kpa": tolerance,
        "features": (*FEATURES, *AGREEMENT_FEATURES) if with_agreement else FEATURES,
        "train_accepted_scans": int(np.count_nonzero(~calibration)),
        "train_accurate_scans": int(np.count_nonzero(hits & ~calibration)),
        "calibration_accepted_scans": int(np.count_nonzero(calibration)),
        "calibration_target_seeds": len(calibration_targets), "evaluation_accepted_target_seeds": len(set(test_groups)),
        "score_threshold": threshold, "target_calibration_keep_fraction": keep_fraction,
        "observed_calibration_keep_fraction": float(np.mean(cal_scores >= threshold)),
        "evaluation_auc_among_returned_readings": discrimination(test_scores, test_hits),
        "evaluation_brier_among_returned_readings": float(np.mean((test_scores - test_hits)**2)),
        "base": outcomes(test_scores, test_hits, len(evaluation_rows), 0),
        "with_learned_gate": outcomes(test_scores, test_hits, len(evaluation_rows), threshold),
        "model": {key: value.tolist() for key, value in model.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--method", default="spectral-consensus")
    parser.add_argument("--tolerance-kpa", type=float, default=2)
    parser.add_argument("--keep-fraction", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=6891)
    parser.add_argument("--with-agreement", action="store_true",
                        help="Also use whether the existing waveform and stricter spectral methods agree.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        data = experiment(list(load_records(args.training)), list(load_records(args.evaluation)),
                          args.method, args.tolerance_kpa, args.keep_fraction, args.seed, args.with_agreement)
        encoded = json.dumps(data, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(encoded, end="")
        else:
            args.output.write_text(encoded, encoding="utf-8")
    except (KeyError, OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
