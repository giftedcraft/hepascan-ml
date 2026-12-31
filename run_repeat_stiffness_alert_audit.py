"""Run the generic stiffness-change alert on published clinical repeat readings."""

import argparse
import json

from stiffness_trend import summarize_readings


# Millonig et al., Table 1. All 15 published FibroScan pairs, in table order.
BILIARY_DRAINAGE = ((15.6, 6.0), (10.0, 5.4), (14.3, 10.4), (12.1, 7.6), (10.1, 7.9),
                   (10.8, 3.8), (36.3, 17.3), (15.9, 7.1), (7.1, 4.3), (10.2, 6.1),
                   (21.6, 19.1), (6.9, 6.4), (5.7, 5.3), (7.8, 8.3), (75.0, 75.0))


def score_published_pairs(repeatability_kpa):
    groups = (
        ("Bile duct obstruction", "https://doi.org/10.1002/hep.22577", "Table 1, before and after drainage",
         BILIARY_DRAINAGE),
        ("Autoimmune hepatitis", "https://scielo.pt/scielo.php?pid=S2341-45452023000800023&script=sci_arttext",
         "Single case, one month and one year after biochemical remission", ((20.2, 15.1),)),
        ("Cardiac-related liver congestion", "https://doi.org/10.1186/s13019-026-04361-w",
         "Single case, before surgery for constrictive pericarditis and at follow-up", ((19.7, 5.7),)),
    )
    results = []
    for condition, source, location, pairs in groups:
        readings = [summarize_readings(pair, repeatability_kpa) for pair in pairs]
        flagged = sum((row["review_alert"] or {}).get("code") == "stiffness_change_for_review" for row in readings)
        results.append({"published_condition": condition, "source": source, "source_location": location,
                        "published_pairs": len(pairs), "generic_change_alerts": flagged,
                        "stiffness_pairs_kpa": pairs,
                        "change_flags": [row["status"] for row in readings]})
    return {"scope": "Descriptive check of change alerts on published pairs. No disease-specific accuracy or screening estimate.",
            "illustrative_change_limit_kpa": repeatability_kpa, "cohorts_and_cases": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeatability-kpa", type=float, default=2,
                        help="Illustrative difference limit, not a HOSA or clinical calibration.")
    args = parser.parse_args()
    try:
        report = score_published_pairs(args.repeatability_kpa)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
