"""Challenge stiffness-only pattern matching on independent published repeat readings."""

from itertools import combinations
import json
from math import dist

from liver_condition_scenarios import LIVER_SCENARIOS


# Arena et al., Table 2, visits I and III, original table order.
VIRAL_HEPATITIS = ((10.1, 4.8), (8.8, 4.9), (9.8, 5.4), (12.6, 6.5), (8.8, 5.5), (7.2, 4.2),
                   (10.4, 6.9), (15.3, 6.8), (8.8, 5.4), (8.5, 6.1), (10.2, 6.5), (14.0, 6.4),
                   (15.3, 6.0), (11.4, 6.1), (31.0, 10.0), (21.3, 6.5), (14.4, 6.5), (9.9, 6.2))
# Trifan et al., Table 1, before and after stone removal, original table order.
BILE_DUCT_STONES = ((7.1, 5.5), (6.2, 4.4), (9.1, 5.8), (18.1, 7.2), (11.2, 5.9), (8.1, 4.9),
                    (7.7, 5.1), (6.9, 5.3), (7.4, 6.7), (6.3, 4.6), (6.4, 3.9), (12.4, 8.1))


def public_condition_challenge():
    reference_presets = {"hepatitis": "hepatitis-b-flare", "bile_duct_obstruction": "bile-duct-obstruction",
                         "hepatic_congestion": "hepatic-congestion"}
    anchors = {label: LIVER_SCENARIOS[name].stiffness_kpa for label, name in reference_presets.items()}
    # Use only the fixed profiles already in the repository. None of their sources appear below.
    cohorts = (
        ("hepatitis", "Acute viral hepatitis A, B, or C", "https://doi.org/10.1002/hep.22007",
         "Table 2, first and last reported visits", VIRAL_HEPATITIS),
        ("bile_duct_obstruction", "Bile duct stones", "https://pmc.ncbi.nlm.nih.gov/articles/PMC3212780/",
         "Table 1, before and after stone removal", BILE_DUCT_STONES),
        ("hepatic_congestion", "Constrictive pericarditis with right-sided heart failure",
         "https://doi.org/10.1186/s13019-026-04361-w", "Before surgery and at 19-month follow-up", ((19.7, 5.7),)),
        ("hepatic_congestion", "Hepatic venous outflow obstruction (Budd–Chiari syndrome)",
         "https://www.jstage.jst.go.jp/article/kanzo/59/10/59_563/_article/-char/en",
         "Before angioplasty and at four-month follow-up", ((66.4, 10.4),)),
    )
    projections = {
        "baseline_only": lambda pair: pair[:1],
        "change_only": lambda pair: (pair[1] - pair[0],),
        "both_readings": lambda pair: pair,
    }
    matrices = {method: {label: dict.fromkeys(anchors, 0) for label in anchors} for method in projections}
    records = []
    for label, diagnosis, source, location, pairs in cohorts:
        for index, pair in enumerate(pairs, 1):
            predictions = {}
            for method, project in projections.items():
                predicted = min(anchors, key=lambda name: dist(project(pair), project(anchors[name])))
                matrices[method][label][predicted] += 1
                predictions[method] = predicted
            records.append({"group": label, "published_diagnosis": diagnosis, "source": source,
                            "location": location, "published_row_or_case": index,
                            "stiffness_kpa": pair, "predictions": predictions})
    closest_a, closest_b = min(
        ((a, b) for a, b in combinations(records, 2) if a["group"] != b["group"]),
        key=lambda pair: dist(pair[0]["stiffness_kpa"], pair[1]["stiffness_kpa"]),
    )
    return {
        "scope": "Exploratory comparison on published patients with known conditions before and after treatment or recovery. No screening cohort or common acquisition protocol.",
        "method": "Assign the closest of the three published preset profiles using Euclidean distance. Only stiffness enters the rule.",
        "reference_profiles": {label: {"preset": name, "stiffness_kpa": anchors[label],
                                       "source": LIVER_SCENARIOS[name].source, "statistic": LIVER_SCENARIOS[name].statistic}
                               for label, name in reference_presets.items()},
        "test_cases": len(records),
        "correct_by_method": {method: sum(matrix[label][label] for label in anchors) for method, matrix in matrices.items()},
        "confusion_matrices_actual_then_predicted": matrices,
        "closest_pair_from_different_groups": [closest_a, closest_b],
        "records": records,
    }


if __name__ == "__main__":
    print(json.dumps(public_condition_challenge(), indent=2, allow_nan=False))
