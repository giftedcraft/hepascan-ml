"""Benchmark stiffness-only predictions against independent follow-up congestion labels."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata


def load_cohort(path):
    fields = ("patient_id", "baseline_kpa", "followup_kpa", "followup_congestion")
    patients, readings, labels = set(), [], []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name} requires columns {', '.join(fields)}.")
        for row in reader:
            patient, before, after, label = ((row[field] or "").strip() for field in fields)
            if not patient or patient in patients or label not in {"0", "1"}:
                raise ValueError(f"{path.name} line {reader.line_num} requires a unique patient ID and a 0/1 label.")
            pair = np.array([float(before), float(after)])
            if not np.all(np.isfinite(pair) & (pair > 0)):
                raise ValueError(f"{path.name} line {reader.line_num} requires two positive finite stiffness readings.")
            patients.add(patient)
            readings.append(pair)
            labels.append(label == "1")
    if len(set(labels)) != 2:
        raise ValueError(f"{path.name} must include both confirmed congested and non-congested follow-up visits.")
    return patients, np.array(readings), np.array(labels)


def roc_auc(labels, scores):
    positives = np.count_nonzero(labels)
    negatives = len(labels) - positives
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def stiffness_features(readings):
    before, after = readings.T
    return np.column_stack((np.log(after), np.log(after) - np.log(before)))


def benchmark(train, test, train_source, test_source, reference):
    train_ids, train_readings, train_labels = load_cohort(train)
    test_ids, test_readings, test_labels = load_cohort(test)
    if train_ids & test_ids:
        raise ValueError("Training and held-out cohorts share patient IDs. Use a common ID namespace and disjoint patients.")

    features = stiffness_features(train_readings)
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale == 0] = 1
    x = np.column_stack((np.ones(len(features)), (features - mean) / scale))

    def loss(beta):
        logits = x @ beta
        penalty = 0.01 * np.r_[0, beta[1:]]
        value = np.mean(np.logaddexp(0, logits) - train_labels * logits) + beta @ penalty / 2
        gradient = (expit(logits) - train_labels) @ x / len(x) + penalty
        return value, gradient

    fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method="BFGS")
    if not fit.success:
        raise ValueError(f"Model fit failed: {fit.message}")
    held_out = (stiffness_features(test_readings) - mean) / scale
    ml_scores = fit.x[0] + held_out @ fit.x[1:]
    before, after = test_readings.T
    change_scores = after - before
    change_auc = roc_auc(test_labels, change_scores)
    ml_auc = roc_auc(test_labels, ml_scores)

    rng = np.random.default_rng(2026)
    positives = np.flatnonzero(test_labels)
    negatives = np.flatnonzero(~test_labels)
    differences = []
    for _ in range(2000):
        sample = np.r_[rng.choice(positives, len(positives)), rng.choice(negatives, len(negatives))]
        labels = test_labels[sample]
        differences.append(roc_auc(labels, ml_scores[sample]) - roc_auc(labels, change_scores[sample]))

    return {
        "target": "Heart-related congestion at the follow-up visit",
        "independent_reference": reference,
        "training": {"source": train_source, "sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
                     "patients": len(train_ids), "positive": int(train_labels.sum())},
        "held_out": {"source": test_source, "sha256": hashlib.sha256(test.read_bytes()).hexdigest(),
                     "patients": len(test_ids), "positive": int(test_labels.sum())},
        "roc_auc": {"signed_change_kpa": change_auc, "followup_kpa": roc_auc(test_labels, after),
                    "stiffness_only_ml": ml_auc},
        "ml_minus_signed_change_auc": ml_auc - change_auc,
        "paired_bootstrap_95_percent_interval": np.quantile(differences, [0.025, 0.975]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--train-source", required=True, help="Citation or identifier for the real training cohort.")
    parser.add_argument("--test-source", required=True, help="Citation or identifier for the real held-out cohort.")
    parser.add_argument("--reference", required=True, help="How follow-up congestion was independently confirmed in both cohorts.")
    args = parser.parse_args()
    try:
        result = benchmark(args.train, args.test, args.train_source, args.test_source, args.reference)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
