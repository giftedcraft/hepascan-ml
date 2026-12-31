"""Check published clinical stiffness readings for ambiguous interpretations."""

import json


def public_clinical_audit():
    # Fung et al., Table 4. Fibrosis was staged by biopsy during the hepatitis B flare.
    biopsy_pairs = ((14.3, 1), (6.9, 2), (8.8, 1), (20.4, 3), (34.3, 1))
    # Millonig et al., Table 1, patient 3. The table reports no signs of cirrhosis,
    # which cannot be used as a biopsy result or to exclude lesser fibrosis.
    obstruction = {"before_kpa": 14.3, "after_kpa": 10.4, "follow_up_days": 12,
                   "source": "https://onlinelibrary.wiley.com/doi/full/10.1002/hep.22577",
                   "source_location": "Table 1, published case 3",
                   "fibrosis_reference": "No signs of cirrhosis reported. Biopsy stage unavailable."}
    stage_1 = [stiffness for stiffness, stage in biopsy_pairs if stage == 1]
    highest_stage = max(stage for _, stage in biopsy_pairs)
    highest_stage_kpa = next(stiffness for stiffness, stage in biopsy_pairs if stage == highest_stage)
    return {
        "scope": "Descriptive check of published clinical readings. No diagnostic classifier evaluation.",
        "biopsied_hepatitis_b_flare": {
            "source": "https://pmc.ncbi.nlm.nih.gov/articles/PMC2978896/pdf/#page=5",
            "source_location": "Table 4",
            "pairs": [{"stiffness_kpa": stiffness, "modified_ishak_fibrosis_stage": stage}
                      for stiffness, stage in biopsy_pairs],
            "stage_1_range_kpa": [min(stage_1), max(stage_1)],
            "highest_stage_observed": highest_stage,
            "highest_stage_reading_kpa": highest_stage_kpa,
            "stage_1_readings_above_highest_stage_reading": sum(value > highest_stage_kpa for value in stage_1),
        },
        "bile_duct_obstruction_case": obstruction,
        "same_published_kpa_in_both_clinical_contexts": obstruction["before_kpa"] in stage_1,
        "clinical_model_comparison": "Unavailable. The reports contain clinical kPa values rather than compatible raw RF, and do not form an independently staged comparison cohort for all conditions.",
    }


if __name__ == "__main__":
    print(json.dumps(public_clinical_audit(), indent=2, allow_nan=False))
