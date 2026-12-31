"""Generate paired RF scans and benchmark estimation of physical stiffness changes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import hosa_ml as hosa


def simulate_pair(case):
    seed, baseline, change, backend = case
    visits = []
    observed = []
    for visit, (stiffness, snr) in enumerate(((baseline, 35), (baseline + change, 31))):
        rf, speed, fs, prf = hosa.simulate_vcte_scan(
            stiffness, seed=seed, n_scatterers=400, snr_db=300, tissue_model="heterogeneous",
            simulation_model="physiological", rf_backend=backend,
        )
        # Keep tissue fixed and give each visit an independent receiver-noise draw.
        noise_rng = np.random.default_rng(np.random.SeedSequence([seed, visit, 190]))
        sigma = np.sqrt(np.mean(rf**2)) * 10**(-snr / 20)
        rf += noise_rng.normal(0, sigma, size=rf.shape).astype(rf.dtype)
        result = hosa.predict_stiffness(rf, fs, prf, method="spectral-consensus")
        reference = float(hosa.speed_to_kpa(speed))
        observed.append(result.stiffness_kpa)
        visits.append({"nominal_kpa": stiffness, "reference_kpa": reference, "snr_setting_db": snr,
                       "estimated_kpa": result.stiffness_kpa, "retake_reason": result.reason})
    reference_change = visits[1]["reference_kpa"] - visits[0]["reference_kpa"]
    return {"seed": seed, "rf_backend": backend, "visits": visits,
            "reference_change_kpa": reference_change,
            "observed_change_kpa": observed[1] - observed[0] if None not in observed else None}


def experiment(args):
    rng = np.random.default_rng(78153)
    changes = (0, 0, -4, -2, 2, 4)
    cases = [(int(rng.integers(2**32)), float(rng.uniform(9, 22)), changes[i % len(changes)],
              "bandlimited" if i < args.train else "pymust") for i in range(args.train + args.test)]
    args.output.mkdir(parents=True, exist_ok=True)
    groups = {"train": [], "test": []}
    with (args.output / "pairs.jsonl").open("x", encoding="utf-8") as log:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, row in enumerate(pool.map(simulate_pair, cases)):
                group = "train" if i < args.train else "test"
                groups[group].append(row)
                log.write(json.dumps(row | {"split": group}, allow_nan=False) + "\n")
                log.flush()
                if (i + 1) % 12 == 0 or i + 1 == len(cases):
                    print(f"Completed {i + 1}/{len(cases)} pairs", flush=True)
    train, test = ([row for row in groups[split] if row["observed_change_kpa"] is not None]
                   for split in ("train", "test"))
    if len(train) < 4 or not test:
        raise ValueError("Too few paired readings to fit and evaluate a change estimator.")
    x = np.array([row["observed_change_kpa"] for row in train])
    y = np.array([row["reference_change_kpa"] for row in train])
    # A nonnegative slope with zero intercept preserves direction and visit-order symmetry.
    scale = max(0.0, float((x @ y) / (x @ x + 2)))
    measured = np.array([row["observed_change_kpa"] for row in test])
    reference = np.array([row["reference_change_kpa"] for row in test])
    stable = np.isclose(reference, 0)
    report = {"train_pairs": args.train, "test_pairs": args.test, "train_complete_pairs": len(train),
              "test_complete_pairs": len(test), "test_retake_pairs": args.test - len(test),
              "learned_change_scale": scale, "no_change_complete_test_pairs": int(stable.sum()),
              "evaluation": {}}
    for name, prediction in (("raw_difference", measured), ("learned_difference", scale * measured)):
        report["evaluation"][name] = {
            "change_mae_kpa": float(np.mean(np.abs(prediction - reference))),
            "false_changes_over_2_kpa_on_stable_pairs": int(np.count_nonzero(stable & (np.abs(prediction) > 2))),
        }
    path = args.output / "summary.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for name, default in (("train", 60), ("test", 24), ("workers", 6)):
        parser.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args()
    if min(args.train, args.test, args.workers) < 1:
        parser.error("Use positive counts.")
    experiment(args)
