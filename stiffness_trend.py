"""Summarize serial HOSA measurements against an independently measured repeatability limit."""

import json
import math


COMPARABLE_FIELDS = ("method", "drive_hz", "probe_center_hz", "sound_speed_m_s",
                     "speed_scale", "speed_offset_m_s", "depth_weights_sha256", "excluded_depths_mm")


def read_stiffness(path, *, with_settings=False):
    with path.open(encoding="utf-8-sig") as stream:
        report = json.load(stream)
    settings = {}
    result = report
    if isinstance(report, dict) and "result" in report:
        result = report["result"]
        settings = {field: report[field] for field in COMPARABLE_FIELDS if field in report}
    if not isinstance(result, dict) or result.get("status") not in {"estimated", "retake"}:
        raise ValueError(f"{path.name} must contain a HOSA measurement result.")
    if result["status"] == "retake":
        return (None, {}) if with_settings else None
    stiffness = result.get("stiffness_kpa")
    if type(stiffness) not in (int, float) or not math.isfinite(stiffness) or stiffness <= 0:
        raise ValueError(f"{path.name} must contain a finite positive stiffness_kpa.")
    return (stiffness, settings) if with_settings else stiffness


def summarize_trend(paths, repeatability_kpa):
    if len(paths) < 2 or len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Supply at least two distinct visit files in chronological order.")
    readings, settings = zip(*(read_stiffness(path, with_settings=True) for path in paths))
    known = {}
    for path, visit_settings in zip(paths, settings):
        for field, value in visit_settings.items():
            if known.setdefault(field, value) != value:
                raise ValueError(f"{path.name} has different {field}. Compare readings from the same measurement setup.")
    accepted_settings = [setup for value, setup in zip(readings, settings) if value is not None]
    shared_fields = sorted(set.intersection(*(set(setup) for setup in accepted_settings))) if accepted_settings else []
    return summarize_readings(readings, repeatability_kpa) | {"matched_measurement_fields": shared_fields}


def summarize_readings(readings, repeatability_kpa):
    """Describe changes between accepted kPa readings from the same person."""
    if len(readings) < 2:
        raise ValueError("Supply at least two visits in chronological order.")
    if not math.isfinite(repeatability_kpa) or repeatability_kpa <= 0:
        raise ValueError("The paired repeatability limit must be finite and positive.")
    if any(value is not None and (not math.isfinite(value) or value <= 0) for value in readings):
        raise ValueError("Accepted stiffness readings must be finite and positive.")
    baseline = readings[0]
    changes = [None if value is None or baseline is None else value - baseline for value in readings]
    exceeds_limit = [change is not None and abs(change) > repeatability_kpa and
                     not math.isclose(abs(change), repeatability_kpa, rel_tol=0, abs_tol=1e-9) for change in changes]
    latest = changes[-1]
    status = "within_repeatability_limit"
    if latest is None:
        status = "insufficient_readings"
    elif exceeds_limit[-1]:
        status = "increase_beyond_repeatability" if latest > 0 else "decrease_beyond_repeatability"
    elif any(exceeds_limit[1:-1]):
        status = "returned_within_repeatability_limit"
    assessable = len(changes) >= 3 and all(change is not None for change in changes[-2:])
    repeated_increase = assessable and all(exceeds_limit[-2:]) and all(change > 0 for change in changes[-2:])
    alert = None
    if status == "insufficient_readings":
        alert = {"code": "repeat_scan_needed", "message": "A usable baseline and latest scan are needed to check for a change."}
    elif status != "within_repeatability_limit":
        pattern = "A stiffness change exceeded the repeatability limit."
        if repeated_increase:
            pattern = "Liver stiffness stayed above your baseline on two follow-up scans."
        elif status == "returned_within_repeatability_limit":
            pattern = "Liver stiffness changed and later returned near the first reading."
        alert = {
            "code": "stiffness_change_for_review",
            "message": f"{pattern} The cause is unclear from stiffness alone. Review the readings with a clinician.",
            "clinical_context": "Liver inflammation (including hepatitis), congestion, and bile duct obstruction can all affect stiffness.",
        }
    return {"status": status, "stiffness_kpa_by_visit": readings,
            "change_from_first_visit_kpa": changes,
            "repeated_increase_from_baseline": repeated_increase,
            "repeated_increase_assessable": assessable,
            "review_alert": alert,
            "paired_repeatability_limit_kpa": repeatability_kpa}
