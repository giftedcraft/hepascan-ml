"""Regression checks for simulated phase speed and paired research metrics."""

from dataclasses import replace
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from analyze_simulation import analyze, compare_scenarios, evaluate_uncertainty, sweep_hybrid_agreement
from fit_phantom_calibration import fit_calibration
from hosa_ml import StiffnessResult, configure_vcte_probe, confirm_hybrid, main as hosa_main, make_liver_profile
from hosa_ml import load_depth_weights, predict_stiffness, rf_motion_and_quality
from learn_reliability import discrimination, score, train_reliability
from liver_condition_scenarios import liver_visit_settings
from liver_simulation import sample_scan_physics, shear_motion
from research_limits import run_counterexamples
from rf_forward import BandlimitedEcho
from run_portal_hypertension_benchmark import published_cohort_report
from run_repeat_stiffness_alert_audit import score_published_pairs
from run_vessel_wavefield import measure_delay, shear_field
from spectral_estimator import fit_spectral
from stiffness_trend import summarize_readings, summarize_trend


class StiffnessReportTests(unittest.TestCase):
    def test_stiffness_alert_uses_repeatability_and_never_ranks_causes(self):
        self.assertIsNone(summarize_readings([8, 10], 2)["review_alert"])
        self.assertIsNone(summarize_readings([8.1, 10.1], 2)["review_alert"])
        up = summarize_readings([8, 11, 12], 2)["review_alert"]
        self.assertEqual(up["code"], "stiffness_change_for_review")
        self.assertIn("cause is unclear", up["message"])
        self.assertEqual(summarize_readings([8, None], 2)["review_alert"]["code"], "repeat_scan_needed")
        returned = summarize_readings([8, 12, 8], 2)
        self.assertEqual(returned["status"], "returned_within_repeatability_limit")
        self.assertEqual(returned["review_alert"]["code"], "stiffness_change_for_review")

    def test_trend_rejects_incompatible_known_settings_and_accepts_old_reports(self):
        with TemporaryDirectory() as folder:
            before = Path(folder) / "before.json"
            after = Path(folder) / "after.json"
            result = {"status": "estimated", "stiffness_kpa": 8}
            before.write_text(json.dumps({"method": "spectral", "drive_hz": 50, "result": result}), encoding="utf-8")
            after.write_text(json.dumps({"method": "spectral", "drive_hz": 60, "result": result}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different drive_hz"):
                summarize_trend([before, after], 2)
            after.write_text(json.dumps(result), encoding="utf-8")
            report = summarize_trend([before, after], 2)
        self.assertEqual(report["status"], "within_repeatability_limit")
        self.assertEqual(report["matched_measurement_fields"], [])

    def test_public_repeat_audit_counts_known_cases_independently_of_alert(self):
        obstruction, hepatitis, congestion = score_published_pairs(2)["cohorts_and_cases"]
        self.assertEqual((obstruction["published_pairs"], obstruction["generic_change_alerts"]), (15, 11))
        self.assertEqual((hepatitis["generic_change_alerts"], congestion["generic_change_alerts"]), (1, 1))

    def test_liver_research_reports_baveno_boundaries_and_preserves_portal_threshold(self):
        argv = ["hosa_ml.py", "liver-research", "--clinical-kpa", "9.99", "10", "15", "15.01", "25"]
        with patch("sys.argv", argv), redirect_stdout(StringIO()) as stdout:
            hosa_main()
        readings = json.loads(stdout.getvalue())["readings"]
        self.assertEqual([row["advanced_liver_disease"]["pattern"] for row in readings], [
            "below_suggestive_range", "suggestive", "suggestive", "highly_suggestive", "highly_suggestive",
        ])
        self.assertEqual([row["flagged"] for row in readings], [False, False, False, False, True])

    def test_measure_cli_rejects_an_incomplete_capture_archive(self):
        with TemporaryDirectory() as folder:
            capture = Path(folder) / "broken.npz"
            capture.write_bytes(b"not a NumPy archive")
            argv = ["hosa_ml.py", "measure", str(capture)]
            with patch("sys.argv", argv), redirect_stderr(StringIO()) as stderr:
                with self.assertRaises(SystemExit) as error:
                    hosa_main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("readable NPZ archive", stderr.getvalue())

    def test_missing_samples_return_a_retake_before_measurement(self):
        rf = np.zeros((28, 14))
        rf[0, 0] = np.nan
        result = predict_stiffness(rf, 60e6, 3000, method="spectral")
        self.assertEqual(result.status, "retake")
        self.assertIsNone(result.stiffness_kpa)

    def test_depth_weights_reject_malformed_shapes_and_zero_scales(self):
        valid = {"version": 1, "frequency_hz": 50, "mean": [0, 0, 0],
                 "scale": [1, 1, 1], "coefficients": [1, 0, 0]}
        with patch("hosa_ml.joblib.load", return_value=valid | {"coefficients": [1]}):
            with self.assertRaisesRegex(ValueError, "Invalid coefficients"):
                load_depth_weights("unused.joblib")
        with patch("hosa_ml.joblib.load", return_value=valid | {"scale": [1, 0, 1]}):
            with self.assertRaisesRegex(ValueError, "scales must be positive"):
                load_depth_weights("unused.joblib")

    def test_condition_preset_uses_published_visits(self):
        before, first = liver_visit_settings("bile-duct-obstruction", "before")
        after, second = liver_visit_settings("bile-duct-obstruction", "after")
        self.assertEqual((before, after), (15.6, 6.0))
        self.assertEqual((first["source"], first["statistic"]), (second["source"], "published single case"))

    def test_fat_override_preserves_other_simulator_draws(self):
        low = sample_scan_physics(np.random.default_rng(2026), fat_acoustic_effect=0)
        high = sample_scan_physics(np.random.default_rng(2026), fat_acoustic_effect=1)
        self.assertLess(high.sound_speeds_m_s[-1], low.sound_speeds_m_s[-1])
        self.assertGreater(high.acoustic_loss_db_cm_mhz[-1], low.acoustic_loss_db_cm_mhz[-1])
        self.assertEqual(replace(high, sound_speeds_m_s=low.sound_speeds_m_s,
                                 acoustic_loss_db_cm_mhz=low.acoustic_loss_db_cm_mhz), low)

    def test_portal_command_reports_disagreement_at_the_exact_threshold(self):
        argv = ["hosa_ml.py", "portal-research", "--clinical-kpa", "24.9", "--clinical-kpa", "25"]
        with patch("sys.argv", argv), redirect_stdout(StringIO()) as stdout:
            hosa_main()
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["threshold_agreement"], "mixed")
        self.assertEqual([item["flagged"] for item in report["readings"]], [False, True])
        self.assertNotIn("flagged", report)

    def test_clinical_count_and_uncertainty_match_fixed_rule(self):
        first, second = published_cohort_report()["cohorts"]
        self.assertEqual((first["true_positive"], first["false_negative"]), (25, 15))
        self.assertEqual((second["true_positive"], second["false_negative"]), (47, 29))
        low, high = first["wilson_95_percent_intervals"]["sensitivity"]
        self.assertAlmostEqual(low, 0.4703, places=3)
        self.assertAlmostEqual(high, 0.7578, places=3)

    def test_retake_cannot_be_interpreted_as_no_sustained_increase(self):
        with TemporaryDirectory() as folder:
            paths = [Path(folder) / f"visit-{i}.json" for i in range(3)]
            for path, result in zip(paths, ({"status": "estimated", "stiffness_kpa": 8},
                                            {"status": "retake"},
                                            {"status": "estimated", "stiffness_kpa": 14})):
                path.write_text(json.dumps(result), encoding="utf-8")
            trend = summarize_trend(paths, repeatability_kpa=2)
        self.assertEqual(trend["status"], "increase_beyond_repeatability")
        self.assertFalse(trend["repeated_increase_assessable"])
        self.assertFalse(trend["repeated_increase_from_baseline"])


class SpectralEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.prf = 3000
        self.depth = np.linspace(0.025, 0.065, 110)
        self.time = np.arange(240) / self.prf
        self.quality = np.tile([0, 1], (len(self.depth), 1))
        self.usable = np.ones(len(self.depth), dtype=bool)

    def transient(self, speed):
        time_since_arrival = self.time[None, :] - 0.012 - (self.depth - 0.025)[:, None] / speed
        phase = 2 * np.pi * 50 * time_since_arrival
        return np.where((time_since_arrival >= 0) & (time_since_arrival <= 0.020),
                        np.sin(phase) * 0.5 * (1 - np.cos(phase)), 0)

    def fit(self, traces):
        return fit_spectral(traces, self.depth, self.prf, self.quality, self.usable, 50)

    def test_recovers_known_outward_speed(self):
        for speed in (1.2, 2.0, 3.4):
            with self.subTest(speed=speed):
                self.assertAlmostEqual(self.fit(self.transient(speed)).speed_m_s, speed, delta=0.02)

    def test_rejects_inward_common_mode_and_empty_traces(self):
        for speed in (-2, 100):
            self.assertIsNone(self.fit(self.transient(speed)).speed_m_s)
        self.assertIsNone(self.fit(np.zeros((len(self.depth), len(self.time)))).speed_m_s)

    def test_rejects_wide_gap_between_short_segments(self):
        self.usable[(self.depth > 0.036) & (self.depth < 0.054)] = False
        result = self.fit(self.transient(2))
        self.assertIsNone(result.speed_m_s)
        self.assertIsNotNone(result.reason)

    def test_depth_and_frequency_subsets_confirm_a_fast_wave(self):
        self.depth = np.linspace(0.025, 0.045, 110)
        for speed in (3.4, 4.5):
            with self.subTest(speed=speed):
                traces = self.transient(speed)
                self.assertIsNone(self.fit(traces).speed_m_s)
                confirmed = fit_spectral(traces, self.depth, self.prf, self.quality, self.usable, 50,
                                         confirm_ambiguous=True)
                self.assertAlmostEqual(confirmed.speed_m_s, speed, delta=0.023)

    def test_both_material_laws_share_the_50_hz_reference(self):
        rng = np.random.default_rng(20)
        p = replace(sample_scan_physics(rng), liver_density_kg_m3=1000)
        profile = make_liver_profile(12, rng, "homogeneous", p.capsule_m, 0.085)
        points = np.column_stack((np.zeros(len(self.depth)), np.zeros(len(self.depth)), self.depth))
        kwargs = (p, profile, points, self.time, 50, (0.025, 0.065), 1540)
        kw, kw_speed = shear_motion(*kwargs, rheology="kelvin-voigt")
        sp, sp_speed = shear_motion(*kwargs, rheology="springpot")
        self.assertAlmostEqual(kw_speed, 2.0)
        self.assertAlmostEqual(sp_speed, kw_speed)
        self.assertGreater(np.max(np.abs(kw - sp)), 1e-7)

    def test_same_material_disperses_when_drive_frequency_changes(self):
        rng = np.random.default_rng(21)
        physics = replace(sample_scan_physics(rng), liver_density_kg_m3=1000, shear_loss_tangent=0.5)
        profile = make_liver_profile(12, rng, "homogeneous", physics.capsule_m, 0.085)
        points = np.column_stack((np.zeros(len(self.depth)), np.zeros(len(self.depth)), self.depth))
        for law in ("kelvin-voigt", "springpot"):
            speeds = [
                shear_motion(physics, profile, points, self.time, drive, (0.025, 0.065), 1540, rheology=law)[1]
                for drive in (35, 50, 75)
            ]
            self.assertLess(speeds[0], 2)
            self.assertAlmostEqual(speeds[1], 2)
            self.assertGreater(speeds[2], 2)

    def test_ideal_echo_peak_has_the_expected_round_trip_delay(self):
        param = configure_vcte_probe()
        param.attenuation = 0.5
        backend = BandlimitedEcho(param)
        for depth in (0.025, 0.04, 0.065):
            line = backend.line(np.zeros(1), np.zeros(1), np.array([depth]), np.ones(1))
            delay = 2 * depth * param.fs / param.c
            self.assertAlmostEqual(np.argmax(line), delay, delta=1)

    def test_excluded_bright_echo_does_not_set_reference_for_usable_depths(self):
        fs, prf, fc = 60e6, 3000, 5e6
        depths = np.arange(5600) * 1540 / (2 * fs)
        gain = np.where(depths < 0.040, 1000.0, 1.0)
        phase = 2 * np.pi * fc * np.arange(len(depths)) / fs
        rf = gain[:, None] * np.cos(phase[:, None] + 0.1 * np.sin(np.arange(80)[None, :] / 10))
        _, depth, _, original = rf_motion_and_quality(rf, fs, prf, fc, 1540)
        _, _, _, excluded = rf_motion_and_quality(rf, fs, prf, fc, 1540, exclude_depth_mm=((0, 44),))
        deeper = (depth > 0.048) & (depth < 0.060)
        self.assertFalse(original[deeper].any())
        self.assertTrue(excluded[deeper].all())

    def test_cli_accepts_repeated_exclusions_and_writes_quality_report(self):
        with TemporaryDirectory() as temp:
            capture = Path(temp) / "capture.npz"
            output = Path(temp) / "quality.json"
            np.savez(capture, rf_matrix=np.zeros((1600, 80)), fs=16e6, prf=3000, fc=5e6)
            cli = ["hosa_ml.py", "measure", str(capture), "--method", "spectral",
                   "--exclude-depth-mm", "25", "34", "--exclude-depth-mm", "60", "65",
                   "--quality-report", str(output)]
            with patch("sys.argv", cli), redirect_stdout(StringIO()) as std:
                hosa_main()
            self.assertEqual(json.loads(std.getvalue())["status"], "retake")
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertFalse(any(report["eligible_after_depth_exclusions"]))

    def test_two_pulse_tracking_preserves_the_motion_pattern(self):
        fs, prf, fc = 60e6, 3000, 5e6
        phase = 2 * np.pi * fc * np.arange(5600) / fs
        drive = 0.35 * np.sin(2 * np.pi * 50 * np.arange(180) / prf)
        rf = np.cos(phase[:, None] + drive)
        adjacent, _, _, _ = rf_motion_and_quality(rf, fs, prf, fc, 1540)
        two_pulse, _, _, usable = rf_motion_and_quality(rf, fs, prf, fc, 1540, tracking_lag=2)
        self.assertTrue(np.all(usable))
        self.assertEqual(two_pulse.shape[1], adjacent.shape[1] - 1)
        self.assertGreater(np.corrcoef(adjacent[20, :-1], two_pulse[20])[0, 1], 0.99)

    def test_hybrid_withholds_disagreeing_marginal_measurements(self):
        candidate = StiffnessResult("estimated", 12, 2, 2, spectral_consensus_used=True)
        agreeing = StiffnessResult("estimated", 12.2, 2.02, 2.02)
        disagreeing = StiffnessResult("estimated", 20, 2.58, 2.58)
        self.assertEqual(confirm_hybrid(candidate, agreeing), candidate)
        outcome = confirm_hybrid(candidate, disagreeing)
        self.assertEqual(outcome.status, "retake")
        self.assertIsNone(outcome.stiffness_kpa)

    def test_homogeneous_wavefield_has_the_prescribed_speed(self):
        time, depths, _, traces = shear_field(0, spacing_m=0.001)
        delay = measure_delay(traces[0, 1], traces[2, 1], time)
        self.assertAlmostEqual((depths[2] - depths[0]) / delay, 2.0, delta=0.05)


class ResearchMetricsTests(unittest.TestCase):
    def test_retakes_count_against_all_scan_success_and_pairing_is_preserved(self):
        records = [
            {"reference_kpa": 12, "errors_kpa": {"waveform-ml": 1, "spectral": 3},
             "outcomes": {"waveform-ml": {"stiffness_kpa": 13}, "spectral": {"stiffness_kpa": 15}}},
            {"reference_kpa": 12, "errors_kpa": {"waveform-ml": None, "spectral": 1},
             "outcomes": {"waveform-ml": {"stiffness_kpa": None}, "spectral": {"stiffness_kpa": 13}}},
            {"reference_kpa": 12, "errors_kpa": {"waveform-ml": None, "spectral": None}},
        ]
        encoded = json.dumps(analyze(records, bootstrap_samples=20), allow_nan=False)
        report = json.loads(encoded)["groups"]["all"]["spectral"]
        self.assertEqual(report["within_tolerance"], 1)
        self.assertEqual(report["accepted_outside_tolerance"], 1)
        self.assertEqual(report["retakes"], 1)
        self.assertEqual(report["paired_comparison"]["new_successes"], 1)
        self.assertEqual(report["paired_comparison"]["lost_successes"], 1)
        self.assertEqual(report["paired_comparison"]["paired_mae_change_kpa"], 2)

    def test_uncertainty_calibrates_on_other_clusters(self):
        records = [
            {"cluster": i, "reference_kpa": 12, "outcomes": {"spectral": {"stiffness_kpa": 10}}}
            for i in range(20) for _ in range(3)
        ]
        result = evaluate_uncertainty(records, "spectral", 0.9, seed=8)
        self.assertEqual(result["calibration_clusters"], 10)
        self.assertEqual(result["test_clusters"], 10)
        self.assertEqual(result["test_accepted_scans"], 30)
        self.assertAlmostEqual(result["relative_half_width"], 0.2)
        self.assertEqual(result["test_clusters_entirely_covered"], 10)
        self.assertIn("reason", evaluate_uncertainty(records, "spectral", 0.95, seed=8))

    def test_scenario_comparison_matches_the_same_target_and_material(self):
        rows = [
            {"seed": 1, "group": "clean", "conditions": {"shear_rheology": "springpot"},
             "errors_kpa": {"spectral": 1.0}},
            {"seed": 1, "group": "shadow", "conditions": {"shear_rheology": "springpot"},
             "errors_kpa": {"spectral": None}},
            {"seed": 2, "group": "shadow", "conditions": {"shear_rheology": "springpot"},
             "errors_kpa": {"spectral": 1.0}},
        ]
        result = compare_scenarios(rows, "clean", 2, 20)["settings"]["shadow"]["spectral"]
        self.assertEqual(result["paired_captures"], 1)
        self.assertEqual(result["lost_successes"], 1)
        self.assertEqual(result["success_rate_change"], -1)

    def test_hybrid_sweep_counts_only_returned_readings(self):
        records = [{
            "reference_kpa": 12, "outcomes": {
                "spectral": {"stiffness_kpa": None},
                "spectral-consensus": {"stiffness_kpa": 12, "raw_shear_speed_m_s": 2},
                "waveform-ml": {"stiffness_kpa": 14, "raw_shear_speed_m_s": 2.14},
            },
        }]
        points = {point["speed_agreement_percent"]: point for point in sweep_hybrid_agreement(records, 2)}
        self.assertEqual(points[5]["retakes"], 1)
        self.assertEqual(points[10]["within_tolerance"], 1)

    def test_single_beam_has_flow_and_angle_aliases(self):
        results = run_counterexamples()
        self.assertLess(results["doppler_aliasing"]["maximum_complex_iq_difference"], 1e-10)
        self.assertLess(results["flow_and_angle"]["maximum_complex_iq_difference"], 1e-10)
        self.assertAlmostEqual(results["doppler_aliasing"]["unambiguous_axial_speed_limit_m_s"], 0.231)

    def test_calibration_recovers_known_scale_and_offset_on_held_out_levels(self):
        rows = []
        for level, truth in enumerate((1.2, 1.8, 2.5, 3.1)):
            for perturbation in (-0.02, 0.0, 0.02):
                rows.append({
                    "phantom_id": str(level), "reference_kpa": str(3 * truth**2),
                    "raw_shear_speed_m_s": str((truth - 0.12) / 1.08 + perturbation),
                })
        rows.append({"phantom_id": "0", "reference_kpa": str(3 * 1.2**2), "raw_shear_speed_m_s": ""})
        calibration = fit_calibration(rows)
        self.assertAlmostEqual(calibration["speed_scale"], 1.08)
        self.assertAlmostEqual(calibration["speed_offset_m_s"], 0.12)
        self.assertAlmostEqual(calibration["holdout_calibrated_mae_m_s"], 0)
        self.assertEqual(calibration["retake_rows"], 1)

    def test_reliability_scores_order_a_known_synthetic_signal(self):
        values = np.linspace(-2, 2, 30)[:, None]
        hits = values[:, 0] > 0
        model = train_reliability(values, hits)
        predicted = score(model, values)
        self.assertTrue(np.all(np.diff(predicted) > 0))
        self.assertAlmostEqual(discrimination(predicted, hits), 1)
        self.assertIsNone(discrimination(predicted, np.ones(len(predicted), dtype=bool)))


if __name__ == "__main__":
    unittest.main()
