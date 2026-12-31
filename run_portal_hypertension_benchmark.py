"""Evaluate a published stiffness-only rule against catheter HVPG in two cohorts."""

import json
import math
from statistics import NormalDist


RESEARCH_THRESHOLD_KPA = 25
BAVENO_VIII = "https://www.journal-of-hepatology.eu/article/S0168-8278%2826%2902778-9/fulltext"


def research_flag(stiffness_kpa):
    """Apply the published threshold to a clinical elastography reading for research."""
    if not math.isfinite(stiffness_kpa) or stiffness_kpa <= 0:
        raise ValueError("Supply a finite positive clinical liver stiffness reading in kPa.")
    flagged = stiffness_kpa >= RESEARCH_THRESHOLD_KPA
    advanced_liver_disease = "below_suggestive_range"
    if stiffness_kpa > 15:
        advanced_liver_disease = "highly_suggestive"
    elif stiffness_kpa >= 10:
        advanced_liver_disease = "suggestive"
    return {
        "clinical_stiffness_kpa": stiffness_kpa,
        "threshold_kpa": RESEARCH_THRESHOLD_KPA,
        "flagged": flagged,
        "research_result": ("Possible portal hypertension" if flagged else
                            "Below the research threshold. Portal hypertension remains possible."),
        "advanced_liver_disease": {
            "pattern": advanced_liver_disease,
            "scope": "Clinical VCTE stiffness pattern for compensated advanced chronic liver disease in adults with known chronic liver disease.",
            "source": BAVENO_VIII,
        },
        "portal_flag_scope": "The threshold applies in selected compensated advanced chronic liver disease populations. Stiffness alone cannot establish eligibility.",
        "scope": "Published clinical elastography research rule. Validation on HOSA is pending.",
    }


def clinical_readings_report(readings_kpa):
    """Summarize agreement among clinical readings from the same person."""
    readings = [research_flag(value) for value in readings_kpa]
    if len(readings) == 1:
        return readings[0]
    above = sum(reading["flagged"] for reading in readings)
    agreement = "mixed"
    if above == len(readings):
        agreement = "all_at_or_above_threshold"
    elif above == 0:
        agreement = "all_below_threshold"
    return {
        "threshold_kpa": RESEARCH_THRESHOLD_KPA,
        "threshold_agreement": agreement,
        "readings": readings,
        "scope": "Per-reading research flags. Agreement has no validated clinical performance estimate.",
    }


def wilson_interval(events, total):
    z = NormalDist().inv_cdf(0.975)
    proportion = events / total
    denominator = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    half_width = z * math.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / denominator
    return [max(0.0, center - half_width), min(1.0, center + half_width)]


def score_cohort(*, source, cohort, patients, confirmed, flagged, true_positive):
    # Reconstruct only the published 2×2 table, without generating patient records.
    true_negative = patients - confirmed - (flagged - true_positive)
    false_positive = flagged - true_positive
    false_negative = confirmed - true_positive
    return {
        "source": source,
        "cohort": cohort,
        "patients": patients,
        "readings_at_or_above_threshold": flagged,
        "reference_confirmed_cases": confirmed,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "sensitivity": true_positive / confirmed,
        "specificity": true_negative / (patients - confirmed),
        "positive_predictive_value": true_positive / flagged,
        "negative_predictive_value": true_negative / (patients - flagged),
        "wilson_95_percent_intervals": {
            "sensitivity": wilson_interval(true_positive, confirmed),
            "specificity": wilson_interval(true_negative, patients - confirmed),
            "positive_predictive_value": wilson_interval(true_positive, flagged),
            "negative_predictive_value": wilson_interval(true_negative, patients - flagged),
        },
    }


def published_cohort_report():
    studies = [
        # Table 2 and accompanying text: 25/40 confirmed cases detected, 4/29 flags false.
        score_cohort(source="https://pmc.ncbi.nlm.nih.gov/articles/PMC8569849/",
                     cohort="Suspected compensated advanced chronic liver disease",
                     patients=76, confirmed=40, flagged=29, true_positive=25),
        # Tables 1–2 and section 3.5: 76 confirmed, 63 flagged, 74.6% PPV (47/63).
        score_cohort(source="https://pmc.ncbi.nlm.nih.gov/articles/PMC13696973/",
                     cohort="Compensated advanced chronic liver disease with hepatocellular carcinoma",
                     patients=164, confirmed=76, flagged=63, true_positive=47),
    ]
    return {
        "analysis": "Reanalysis of publicly reported cohort counts measured with clinical elastography",
        "flag_stiffness_at_or_above_kpa": RESEARCH_THRESHOLD_KPA,
        "reference_hvpg_at_or_above_mmhg": 10,
        "scope": "Cohort results apply to the single-reading rule on clinical elastography.",
        "cohorts": studies,
    }


def published_demo():
    report = published_cohort_report()
    # The case report gives an exact FibroScan reading. Only the cohorts are used to score the rule.
    report["published_case_example"] = research_flag(28) | {
        "source": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12968692/",
        "reference_available": "The report describes endoscopic signs. Catheter pressure was unavailable.",
    }
    return report


def main():
    print(json.dumps(published_cohort_report(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
