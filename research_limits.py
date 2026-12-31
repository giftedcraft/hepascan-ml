"""Demonstrate what the simulated acquisition can identify from one beam."""

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_simulation import load_records


def doppler_trace(time_s, axial_speed_m_s, carrier_hz, sound_speed_m_s):
    """Ideal complex return from a moving scatterer in one range gate."""
    shift_hz = 2 * carrier_hz * axial_speed_m_s / sound_speed_m_s
    return np.exp(2j * np.pi * shift_hz * time_s)


def run_counterexamples(carrier_hz=5e6, prf=3000, duration_s=0.08, sound_speed_m_s=1540):
    """Produce equivalent ideal echoes from physically different inputs."""
    if not np.all(np.isfinite([carrier_hz, prf, duration_s, sound_speed_m_s])):
        raise ValueError("All acquisition settings must be finite.")
    if min(carrier_hz, prf, duration_s, sound_speed_m_s) <= 0 or prf * duration_s < 8:
        raise ValueError("Use positive acquisition settings and at least eight pulses.")
    time_s = np.arange(int(prf * duration_s)) / prf
    speed_a = 0.12
    angle_b = np.deg2rad(60)
    speed_b = speed_a / np.cos(angle_b)
    echo_a = doppler_trace(time_s, speed_a, carrier_hz, sound_speed_m_s)
    tilted_echo = doppler_trace(time_s, speed_b * np.cos(angle_b), carrier_hz, sound_speed_m_s)
    alias_period_m_s = sound_speed_m_s * prf / (2 * carrier_hz)
    aliased_echo = doppler_trace(time_s, speed_a - alias_period_m_s, carrier_hz, sound_speed_m_s)
    return {
        "carrier_hz": carrier_hz, "prf_hz": prf, "capture_duration_s": duration_s,
        "matched_stiffness_example": {
            "assumption": "An illustrative additive stiffness model. The two contributions are unlabeled in RF.",
            "case_a_kpa": {"baseline": 12, "reversible_component": 0, "total": 12},
            "case_b_kpa": {"baseline": 8, "reversible_component": 4, "total": 12},
            "both_apparent_shear_speeds_m_s": 2.0,
        },
        "flow_and_angle": {
            "example_a": {"speed_m_s": speed_a, "angle_deg": 0},
            "example_b": {"speed_m_s": float(speed_b), "angle_deg": 60},
            "maximum_complex_iq_difference": float(np.max(np.abs(echo_a - tilted_echo))),
        },
        "doppler_aliasing": {
            "unambiguous_axial_speed_limit_m_s": alias_period_m_s / 2,
            "axial_speed_examples_m_s": [speed_a, speed_a - alias_period_m_s],
            "maximum_complex_iq_difference": float(np.max(np.abs(echo_a - aliased_echo))),
        },
        "cardiac_cycles_at_60_bpm_in_one_capture": duration_s,
        "cardiac_cycles_at_100_bpm_in_one_capture": duration_s * 100 / 60,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, help="Optionally summarize cardiac-cycle coverage of simulated scans.")
    args = parser.parse_args()
    results = run_counterexamples()
    if args.records:
        cycles = []
        for row in load_records(args.records):
            conditions = row.get("conditions", {})
            frequency = conditions.get("physics", {}).get("cardiac_hz")
            duration = conditions.get("duration_s")
            if frequency is not None and duration is not None:
                cycles.append(frequency * duration)
        if cycles:
            results["logged_cardiac_cycles"] = {
                "scans": len(cycles), "min": float(min(cycles)), "median": float(np.median(cycles)),
                "max": float(max(cycles)), "scans_covering_a_complete_cycle": sum(value >= 1 for value in cycles),
            }
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
