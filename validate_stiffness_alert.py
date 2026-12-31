"""Check alert sensitivity to the change limit on real cases and stable simulated controls."""

import argparse
import json
import math
from pathlib import Path

from run_portal_hypertension_benchmark import published_cohort_report
from run_repeat_stiffness_alert_audit import score_published_pairs
from stiffness_trend import summarize_readings


def stable_holdout(path):
    pairs = []
    seen_seeds = set()
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                seed = record["seed"]
                if seed in seen_seeds:
                    raise ValueError("duplicate simulation seed")
                seen_seeds.add(seed)
                if record["split"] == "test" and math.isclose(record["reference_change_kpa"], 0, abs_tol=1e-9):
                    before, after = record["visits"]
                    pairs.append((before["estimated_kpa"], after["estimated_kpa"]))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path.name} line {number}: {error}") from error
    if not pairs:
        raise ValueError("No stable held-out control pairs found.")
    return pairs


def validate_alert(path, limits_kpa):
    controls = stable_holdout(path)
    results = []
    for limit in limits_kpa:
        public_cases = score_published_pairs(limit)["cohorts_and_cases"]
        outcomes = [summarize_readings(pair, limit) for pair in controls]
        complete = [outcome for outcome in outcomes if outcome["status"] != "insufficient_readings"]
        results.append({
            "illustrative_limit_kpa": limit,
            "public_repeat_readings": [{key: case[key] for key in (
                "published_condition", "source", "source_location", "published_pairs", "generic_change_alerts"
            )} for case in public_cases],
            "stable_simulated_controls": {"pairs": len(controls), "complete_pairs": len(complete),
                                          "retake_pairs": len(controls) - len(complete),
                                          "false_change_alerts": sum(row["review_alert"] is not None for row in complete)},
        })
    return {
        "clinical_scope": "Counts describe changes in diagnosed patients after treatment or during follow-up. The public pairs do not form a matched clinical screening cohort.",
        "control_scope": "Held-out RF simulations with an unchanged physical stiffness reference. These controls do not measure human specificity or HOSA device repeatability.",
        "condition_specific_accuracy": "Unavailable for hepatitis, hepatic congestion, and bile duct obstruction on HOSA.",
        "repeatability_reference": {
            "source": "https://pubmed.ncbi.nlm.nih.gov/43013739/",
            "scope": "Clinical same-day repeatability varies with stiffness and setting. The study does not calibrate HOSA.",
        },
        "limit_sweep": results,
        "clinical_portal_threshold_reference": published_cohort_report(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stable_pairs", type=Path, help="Pair records from run_stiffness_change_study.py.")
    parser.add_argument("--limits-kpa", type=float, nargs="+", default=[1, 2, 4, 6])
    args = parser.parse_args()
    try:
        report = validate_alert(args.stable_pairs, args.limits_kpa)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
