"""Run and log a time-limited comparison on synthetic ultrasound captures."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
from time import monotonic

import joblib
import numpy as np

import hosa_ml as hosa


def write_summary(output, results, status):
    groups = {"all": results}
    for row in results:
        groups.setdefault(row["group"], []).append(row)
        artifacts = "+".join(row["conditions"]["artifacts"]) or "clean"
        groups.setdefault(f'{row["group"]}/{artifacts}', []).append(row)
    summary = {"status": status, "held_out_scans": len(results), "groups": {}}
    for name, rows in groups.items():
        summary["groups"][name] = {}
        for method in ("robust", "current_ml", "candidate_ml"):
            accepted = [row["errors_kpa"][method] for row in rows if row["errors_kpa"][method] is not None]
            summary["groups"][name][method] = {
                "total": len(rows),
                "within_2_kpa": sum(error <= 2 for error in accepted),
                "retakes": len(rows) - len(accepted),
                "accepted_outside_2_kpa": sum(error > 2 for error in accepted),
                "accepted_mae_kpa": float(np.mean(accepted)) if accepted else None,
            }
    pending = output / "summary.tmp"
    pending.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(output / "summary.json")


def benchmark(args):
    if not np.isfinite(args.hours) or args.hours <= 0 or args.train_scans < 12 or args.scatterers < 1:
        raise ValueError("Use a positive run duration, at least 12 training scans, and a positive scatterer count.")
    if args.held_out is not None and args.held_out < 1:
        raise ValueError("Use a positive number of held-out scans.")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "held_out.jsonl").open("x", encoding="utf-8") as records:
        config = vars(args) | {"started_utc": datetime.now(timezone.utc).isoformat()}
        config["versions"] = {package: version(package) for package in ("numpy", "pymust", "scipy", "pydicom", "joblib")}
        (args.output / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8")
        deadline = monotonic() + args.hours * 3600
        fs, prf, fc, c = hosa.RF_SAMPLE_RATE_HZ, hosa.SIMULATED_EFFECTIVE_PRF_HZ, hosa.PROBE_CENTER_HZ, 1540.0
        anatomy = hosa.load_ircad_anatomy(args.ircad_case) if args.ircad_case else None
        existing = hosa.load_depth_weights(args.model)
        training = []
        write_summary(args.output, [], "training")
        for rows, speed, _ in hosa.simulate_training_scans(
            args.train_scans, args.seed, args.scatterers, fs=fs, prf=prf, fc=fc, c=c, tissue_model="mixed",
        ):
            training.append((rows, speed))
            if len(training) % 6 == 0 or len(training) == args.train_scans:
                print(f"Training simulations {len(training)}/{args.train_scans}", flush=True)
            if monotonic() >= deadline and len(training) < args.train_scans:
                write_summary(args.output, [], "time_limit_during_training")
                return
        model = hosa.train_depth_weights(training)
        model["simulation_settings"] = {
            "simulation_model": "physiological", "samples": len(training), "scatterers": args.scatterers,
            "seed": args.seed, "fs": fs, "prf": prf, "fc": fc, "c": c,
        }
        joblib.dump(model, args.output / "candidate_depth_weights.joblib")
        results = []
        write_summary(args.output, results, "evaluating")
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, 771]))
        scenarios = (
            ("clean", ()), ("large-vessel", ()), ("attenuation", ()), ("shadow", ()),
            ("poor-contact", ()), ("motion", ()), ("clipping", ()), ("reverberation", ()),
            ("dropout", ()), ("large-vessel", ("attenuation",)), ("motion", ("poor-contact",)),
            ("shadow", ("reverberation",)),
        )
        while monotonic() < deadline and (args.held_out is None or len(results) < args.held_out):
            index = len(results)
            artifact, extra = scenarios[index % len(scenarios)]
            cycle = index // len(scenarios)
            if cycle % 4 == 3:
                group = "legacy"
            elif anatomy is not None and cycle % 4 == 1 and artifact != "large-vessel":
                group = "ircad"
            else:
                group = "procedural"
            simulation_model = "legacy" if group == "legacy" else "physiological"
            stiffness = float(np.exp(rng.uniform(np.log(3.5), np.log(38))))
            seed = int(rng.integers(2**32))
            details = {}
            rf, reference_speed, _, _ = hosa.simulate_vcte_scan(
                stiffness, seed=seed, n_scatterers=args.scatterers, artifact=artifact, extra_artifacts=extra,
                fs=fs, prf=prf, fc=fc, c=c, tissue_model="heterogeneous", snr_db=rng.uniform(15, 38),
                anatomy=anatomy if group == "ircad" else None, simulation_model=simulation_model, metadata=details,
            )
            motion, depth, quality, usable = hosa.rf_motion_and_quality(rf, fs, prf, fc, c)
            rows = hosa.prepare_phase_rows(motion, depth, prf, rf_quality=quality, usable=usable)
            reference_kpa = float(hosa.speed_to_kpa(reference_speed))
            measurement_modes = {
                "robust": ("waveform", None), "current_ml": ("waveform-ml", existing),
                "candidate_ml": ("waveform-ml", model),
            }
            row = {
                "group": group, "seed": seed, "nominal_kpa": stiffness, "reference_kpa": reference_kpa,
                "conditions": details, "errors_kpa": {}, "outcomes": {},
            }
            for name, (method, weights) in measurement_modes.items():
                result = hosa.estimate_from_rows(rows, method, weights)
                row["outcomes"][name] = {"stiffness_kpa": result.stiffness_kpa, "reason": result.reason}
                row["errors_kpa"][name] = None if result.stiffness_kpa is None else abs(result.stiffness_kpa - reference_kpa)
            records.write(json.dumps(row, allow_nan=False) + "\n")
            records.flush()
            results.append(row)
            write_summary(args.output, results, "evaluating")
            print(f"Held-out scan {len(results)} saved ({group}, {artifact})", flush=True)
        write_summary(args.output, results, "finished")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hours", type=float, default=3)
    parser.add_argument("--train-scans", type=int, default=72)
    parser.add_argument("--held-out", type=int, help="Optional cap on the number of evaluation scans.")
    parser.add_argument("--scatterers", type=int, default=400)
    parser.add_argument("--seed", type=int, default=43102)
    parser.add_argument("--model", type=Path, default=hosa.MODEL_PATH)
    parser.add_argument("--ircad-case", type=Path)
    benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
