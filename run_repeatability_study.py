"""Measure the effect of independent receiver noise and repeated readings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np

import hosa_ml as hosa
from run_spectral_study import METHODS, STIFFNESSES_KPA, measure_methods


SNR_SETTINGS_DB = (16, 24, 32)
REPEATS = 6


def evaluate(case):
    stiffness, seed, trial, scatterers = case
    rf, speed, fs, prf = hosa.simulate_vcte_scan(
        stiffness, seed=seed, n_scatterers=scatterers, snr_db=300,
        simulation_model="physiological", tissue_model="heterogeneous",
    )
    reference = float(hosa.speed_to_kpa(speed))
    depth = np.arange(len(rf)) * 1540 / (2 * fs)
    window = (depth >= hosa.ROI_START_M) & (depth <= hosa.ROI_END_M)
    signal_rms = float(np.sqrt(np.mean(rf[window]**2)))
    rows = []
    for snr in SNR_SETTINGS_DB:
        noise_std = signal_rms * 10**(-snr / 20)
        for index in range(REPEATS):
            # The same base noise is scaled at different SNRs so paired
            # comparisons across settings isolate its amplitude.
            rng = np.random.default_rng(np.random.SeedSequence([seed, index, 335]))
            received = rf + rng.normal(0, noise_std, size=rf.shape).astype(rf.dtype)
            outcomes, errors = measure_methods(received, fs, prf, reference)
            rows.append({
                "group": f"{snr}-dB", "seed": seed, "cluster": str(seed), "replicate": index,
                "nominal_kpa": stiffness, "reference_kpa": reference,
                "conditions": {"snr_db": snr, "target_trial": trial, "duration_s": 0.08},
                "outcomes": outcomes, "errors_kpa": errors,
            })
    return rows


def summarize_repeats(rows, tolerance):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["group"], {}).setdefault(row["cluster"], []).append(row)
    summary = {}
    for snr, targets in grouped.items():
        output = {}
        for method in METHODS:
            first_reads, medians, reference = [], [], []
            residual_squares, degrees = 0.0, 0
            for samples in targets.values():
                reads = np.array([item["outcomes"][method]["stiffness_kpa"] for item in samples], dtype=float)
                valid = reads[np.isfinite(reads)]
                if len(valid) >= 2:
                    residual_squares += float(np.sum((valid - valid.mean())**2))
                    degrees += len(valid) - 1
                first_reads.append(reads[0])
                first_three = reads[:3][np.isfinite(reads[:3])]
                medians.append(np.median(first_three) if len(first_three) >= 2 else np.nan)
                reference.append(samples[0]["reference_kpa"])
            first_error = np.abs(np.array(first_reads) - reference)
            median_error = np.abs(np.array(medians) - reference)
            first_hits = first_error <= tolerance
            median_hits = median_error <= tolerance
            output[method] = {
                "targets": len(targets),
                "first_read_successes": int(first_hits.sum()),
                "first_read_retakes": int(np.isnan(first_error).sum()),
                "median_of_three_successes": int(median_hits.sum()),
                "median_of_three_retakes": int(np.isnan(median_error).sum()),
                "new_successes_with_three": int(np.count_nonzero(median_hits & ~first_hits)),
                "lost_successes_with_three": int(np.count_nonzero(first_hits & ~median_hits)),
                "within_target_sd_kpa_among_accepted_reads": float(np.sqrt(residual_squares / degrees)) if degrees else None,
                "repeat_pairs_degrees_of_freedom": degrees,
            }
        summary[snr] = output
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--targets-per-stiffness", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--scatterers", type=int, default=400)
    parser.add_argument("--seed", type=int, default=12021)
    args = parser.parse_args()
    if min(args.targets_per_stiffness, args.scatterers, args.workers) < 1:
        parser.error("Targets, scatterers, and workers must be positive.")
    rng = np.random.default_rng(args.seed)
    cases = [
        (stiffness, int(rng.integers(2**32)), trial, args.scatterers)
        for stiffness, trial in product(STIFFNESSES_KPA, range(args.targets_per_stiffness))
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "repeatability.json"
    results = []
    with (args.output / "held_out.jsonl").open("x", encoding="utf-8") as record:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for completed, rows in enumerate(pool.map(evaluate, cases), start=1):
                for row in rows:
                    record.write(json.dumps(row, allow_nan=False) + "\n")
                record.flush()
                results.extend(rows)
                report = {"targets_completed": completed, "target_total": len(cases),
                          "groups": summarize_repeats(results, 2.0)}
                temporary = summary_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                temporary.replace(summary_path)
                print(f"Completed target {completed}/{len(cases)}", flush=True)


if __name__ == "__main__":
    main()
