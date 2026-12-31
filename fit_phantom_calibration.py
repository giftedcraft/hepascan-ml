"""Fit a device speed calibration from repeated known-stiffness phantom measurements."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


def fit_affine(points):
    raw, reference = np.asarray(points, dtype=float).T
    design = np.column_stack((raw, np.ones_like(raw)))
    if len(raw) < 2 or np.ptp(raw) <= 1e-8:
        raise ValueError("Calibration requires at least two distinct measured phantom speeds.")
    scale, offset = np.linalg.lstsq(design, reference, rcond=None)[0]
    if not np.isfinite(scale) or not np.isfinite(offset) or scale <= 0:
        raise ValueError("Measured phantom speeds do not support a positive monotonic calibration.")
    return float(scale), float(offset)


def fit_calibration(records):
    """Use one median per phantom, then hold out entire reference levels."""
    measurements = defaultdict(list)
    reference_by_phantom = {}
    retakes = 0
    for row in records:
        phantom = row["phantom_id"].strip()
        speed_reference = (row.get("reference_speed_m_s") or "").strip()
        if speed_reference:
            known_speed = float(speed_reference)
        else:
            known_kpa = float(row["reference_kpa"])
            if not np.isfinite(known_kpa) or known_kpa <= 0:
                raise ValueError("Reference stiffness must be positive and finite.")
            known_speed = np.sqrt(known_kpa / 3)
        if not phantom or not np.isfinite(known_speed) or known_speed <= 0:
            raise ValueError("Each row needs a phantom ID and positive finite reference speed.")
        if reference_by_phantom.setdefault(phantom, known_speed) != known_speed:
            raise ValueError(f"Phantom {phantom!r} has inconsistent reference values.")
        speed_text = row["raw_shear_speed_m_s"].strip()
        if not speed_text:
            retakes += 1
            continue
        measured = float(speed_text)
        if not np.isfinite(measured) or measured <= 0:
            raise ValueError("Raw speeds must be positive and finite. Use a blank field for a retake.")
        measurements[phantom].append(measured)

    levels = defaultdict(list)
    for phantom, raw in measurements.items():
        levels[reference_by_phantom[phantom]].append(float(np.median(raw)))
    if len(levels) < 3:
        raise ValueError("Need accepted measurements at three or more independent reference stiffness levels.")
    points = np.array([(np.median(raw), speed) for speed, raw in sorted(levels.items())])
    scale, offset = fit_affine(points)
    corrected = points[:, 0] * scale + offset
    if np.any(corrected <= 0):
        raise ValueError("Fitted calibration would give a nonpositive speed at a measured reference level.")

    validation = []
    for index, (raw, reference) in enumerate(points):
        fold_scale, fold_offset = fit_affine(np.delete(points, index, axis=0))
        estimate = raw * fold_scale + fold_offset
        validation.append({
            "reference_speed_m_s": float(reference), "apparent_reference_kpa": float(3 * reference**2),
            "raw_speed_m_s": float(raw),
            "estimated_speed_m_s": float(estimate), "raw_error_m_s": float(abs(raw - reference)),
            "calibrated_error_m_s": float(abs(estimate - reference)) if estimate > 0 else None,
        })
    calibrated_errors = [row["calibrated_error_m_s"] for row in validation if row["calibrated_error_m_s"] is not None]
    return {
        "speed_scale": scale, "speed_offset_m_s": offset,
        "observed_raw_speed_range_m_s": [float(points[:, 0].min()), float(points[:, 0].max())],
        "phantoms_with_accepted_readings": len(measurements), "reference_levels": len(levels), "retake_rows": retakes,
        "validation": validation,
        "holdout_raw_mae_m_s": float(np.mean([row["raw_error_m_s"] for row in validation])),
        "holdout_calibrated_mae_m_s": float(np.mean(calibrated_errors)) if calibrated_errors else None,
        "holdout_nonpositive_predictions": len(validation) - len(calibrated_errors),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path,
                        help="CSV columns: phantom_id, raw_shear_speed_m_s, and reference_speed_m_s or reference_kpa.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        with args.measurements.open(newline="", encoding="utf-8-sig") as source:
            result = fit_calibration(csv.DictReader(source))
        encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(encoded, end="")
        else:
            args.output.write_text(encoded, encoding="utf-8")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
