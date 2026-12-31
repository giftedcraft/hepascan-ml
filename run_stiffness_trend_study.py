"""Train and compare research classifiers on simulated three-visit stiffness trends."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

import hosa_ml as hosa


LABELS = ("stable", "temporary_increase", "sustained_increase")


def simulate_series(case):
    seed, kind, split, backend = case
    rng = np.random.default_rng(np.random.SeedSequence([seed, 662]))
    baseline = rng.uniform(8, 23)
    increase = rng.uniform(2.5, 6)
    changes = ((0, 0, 0), (0, increase, 0), (0, increase, increase))[kind]
    visits = []
    for change in changes:
        offset = rng.uniform(-1, 1) * (0.001 if split == "test" else 0.0007)
        artifact = rng.choice(("clean", "motion", "attenuation"), p=(0.78, 0.12, 0.10))
        snr = float(rng.uniform(27, 39))
        rf, speed, fs, prf = hosa.simulate_vcte_scan(
            baseline + change, seed=seed, n_scatterers=400, snr_db=300,
            duration_s=0.06, tissue_model="heterogeneous", simulation_model="physiological",
            rf_backend=backend, artifact=artifact, lateral_probe_offset_m=offset,
        )
        # Vary receiver noise independently while holding the tissue realization fixed.
        sigma = np.sqrt(np.mean(rf**2)) * 10**(-snr / 20)
        rf += rng.normal(0, sigma, size=rf.shape).astype(rf.dtype)
        result = hosa.predict_stiffness(rf, fs, prf, method="spectral-consensus")
        visits.append({"nominal_kpa": baseline + change, "reference_kpa": float(hosa.speed_to_kpa(speed)),
                       "estimated_kpa": result.stiffness_kpa, "retake_reason": result.reason,
                       "offset_mm": offset * 1000, "artifact": str(artifact), "snr_db": snr})
    return {"seed": seed, "label": LABELS[kind], "split": split, "backend": backend, "visits": visits}


def accepted(rows):
    complete = [row for row in rows if all(visit["estimated_kpa"] is not None for visit in row["visits"])]
    x = np.array([[visit["estimated_kpa"] for visit in row["visits"]] for row in complete])
    y = np.array([LABELS.index(row["label"]) for row in complete], dtype=int)
    if len(np.unique(y)) != len(LABELS):
        raise ValueError("All three patterns need complete scans in each split to score the experiment.")
    return x, y


def classify_rule(readings, limit):
    first_change = readings[:, 1] - readings[:, 0]
    second_change = readings[:, 2] - readings[:, 0]
    return np.where(first_change > limit, np.where(second_change > limit, 2, 1), 0)


def features(readings):
    baseline, first, last = readings.T
    return np.column_stack((baseline, first - baseline, last - baseline))


def score(y, prediction):
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (y, prediction), 1)
    return {"confusion_matrix": matrix.tolist(), "accuracy": float(np.mean(prediction == y)),
            "balanced_accuracy": float(np.mean(matrix.diagonal() / matrix.sum(axis=1))),
            "sustained_increases_found": int(matrix[2, 2]),
            "false_sustained_increases": int(matrix[:2, 2].sum())}


def fit_and_score(rows):
    train, train_y = accepted([row for row in rows if row["split"] == "train"])
    test, test_y = accepted([row for row in rows if row["split"] == "test"])
    limits = np.arange(0.5, 5.01, 0.25)
    tuned_limit = max(limits, key=lambda limit: (
        score(train_y, classify_rule(train, limit))["balanced_accuracy"], -abs(limit - 2)
    ))
    x = features(train)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    x = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    targets = np.eye(len(LABELS))[train_y]

    def loss(flat):
        beta = flat.reshape(x.shape[1], len(LABELS))
        logits = x @ beta
        log_p = logits - logsumexp(logits, axis=1, keepdims=True)
        value = -np.mean(log_p[np.arange(len(x)), train_y]) + 0.025 * np.sum(beta[1:]**2)
        gradient = x.T @ (np.exp(log_p) - targets) / len(x)
        gradient[1:] += 0.05 * beta[1:]
        return value, gradient.ravel()

    fit = minimize(loss, np.zeros(x.shape[1] * len(LABELS)), jac=True, method="BFGS")
    if not fit.success:
        raise ValueError(f"Trend training failed: {fit.message}")
    beta = fit.x.reshape(x.shape[1], len(LABELS))
    holdout = np.column_stack((np.ones(len(test)), (features(test) - mean) / scale))
    return {
        "labels": LABELS,
        "train_complete": len(train), "test_complete": len(test),
        "model": {"mean": mean.tolist(), "scale": scale.tolist(), "coefficients": beta.tolist()},
        "held_out": {"fixed_rule_2_kpa": score(test_y, classify_rule(test, 2)),
                     "train_tuned_rule": score(test_y, classify_rule(test, tuned_limit)) | {"limit_kpa": tuned_limit},
                     "stiffness_only_ml": score(test_y, (holdout @ beta).argmax(axis=1))},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-per-pattern", type=int, default=24)
    parser.add_argument("--test-per-pattern", type=int, default=15)
    parser.add_argument("--test-backend", choices=hosa.RF_BACKENDS, default="bandlimited")
    parser.add_argument("--test-seed", type=int, help="Use fresh test tissues for a separate confirmation run.")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if min(args.train_per_pattern, args.test_per_pattern, args.workers) < 1:
        parser.error("Use positive counts.")
    rng = np.random.default_rng(572332)
    test_rng = rng if args.test_seed is None else np.random.default_rng(args.test_seed)
    cases = [(int(generator.integers(2**32)), kind, split, backend)
             for split, count, backend, generator in (("train", args.train_per_pattern, "bandlimited", rng),
                                                       ("test", args.test_per_pattern, args.test_backend, test_rng))
             for _ in range(count) for kind in range(len(LABELS))]
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with (args.output / "series.jsonl").open("x", encoding="utf-8") as log:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, row in enumerate(pool.map(simulate_series, cases), start=1):
                rows.append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                if i % 12 == 0 or i == len(cases):
                    print(f"Completed {i}/{len(cases)} series", flush=True)
    report = fit_and_score(rows)
    report.update(train_series=args.train_per_pattern * 3, test_series=args.test_per_pattern * 3,
                  test_backend=args.test_backend)
    report["test_series_needing_retake"] = report["test_series"] - report["test_complete"]
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (args.output / "summary.json").write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
