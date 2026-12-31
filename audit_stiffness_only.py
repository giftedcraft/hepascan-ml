"""Check what liver stiffness alone identifies in matched synthetic cases."""

import argparse
import json
from pathlib import Path

import numpy as np


def audit(cases, threshold_kpa):
    if not cases or len(cases) % 2 or not np.isfinite(threshold_kpa) or threshold_kpa <= 0:
        raise ValueError("Expected complete case pairs and a positive experimental threshold.")
    examples = []
    gaps = []
    retakes = 0
    for first, second in zip(cases[::2], cases[1::2]):
        measured = first["measured_total_kpa"]
        if first["rf_seed"] != second["rf_seed"] or measured != second["measured_total_kpa"]:
            raise ValueError("Matched cases must share the same RF observation.")
        if first["simulated_congestion_increment_kpa"] >= second["simulated_congestion_increment_kpa"]:
            raise ValueError("Expected distinct lower and higher virtual congestion in each pair.")
        if measured is None:
            retakes += 1
            continue
        high, low = sorted((first["baseline_stiffness_kpa"], second["baseline_stiffness_kpa"]), reverse=True)
        gaps.append(high - low)
        if low < threshold_kpa <= high:
            examples.append({"observed_kpa": measured, "possible_baselines_kpa": [low, high]})
    if not gaps:
        raise ValueError("No scan returned a stiffness reading.")
    return {
        "synthetic_only": True,
        "paired_rf_captures": len(cases) // 2,
        "returned_rf_captures": len(gaps),
        "retakes": retakes,
        "max_stiffness_only_accuracy_for_congestion_labels_in_balanced_matched_pairs": 0.5,
        "median_matched_baseline_difference_kpa": float(np.median(gaps)),
        "experimental_baseline_threshold_kpa": threshold_kpa,
        "pairs_straddling_experimental_baseline_threshold": len(examples),
        "illustrative_straddling_pair": min(examples, key=lambda x: abs(x["observed_kpa"] - threshold_kpa))
        if examples else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--experimental-threshold", type=float, default=12)
    args = parser.parse_args()
    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines()]
    report = json.dumps(audit(cases, args.experimental_threshold), indent=2, allow_nan=False) + "\n"
    args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
