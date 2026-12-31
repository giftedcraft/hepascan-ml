"""Report paired accuracy, retakes, and confidence intervals from benchmark JSONL."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def load_records(path):
    # A running benchmark may be partway through appending its last record.
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            if not line.endswith("\n"):
                break
            try:
                row = json.loads(line)
                if (not np.isfinite(row["reference_kpa"]) or row["reference_kpa"] <= 0
                        or not row["errors_kpa"]):
                    raise ValueError("Missing scores or nonpositive reference stiffness.")
                for method, error in row["errors_kpa"].items():
                    if error is not None and (not np.isfinite(error) or error < 0):
                        raise ValueError(f"Invalid error for {method}.")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid benchmark record on line {number}: {error}") from error
            yield row


def rate_interval(success, total):
    """Wilson interval, suitable for low and high proportions."""
    p = success / total
    z = 1.95996398454
    divisor = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / divisor
    margin = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / divisor
    return [float(max(0, center - margin)), float(min(1, center + margin))]


def paired_interval(differences, clusters, rng, replicates):
    grouped = defaultdict(list)
    for difference, cluster in zip(differences, clusters):
        grouped[cluster].append(difference)
    if len(grouped) < 2:
        return None
    totals = np.array([sum(values) for values in grouped.values()])
    counts = np.array([len(values) for values in grouped.values()])
    sampled = rng.integers(len(grouped), size=(replicates, len(grouped)))
    means = totals[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return [float(bound) for bound in np.quantile(means, [0.025, 0.975])]


def evaluate_uncertainty(records, method, level, seed):
    """Calibrate a relative error band on whole simulation clusters."""
    if not 0 < level < 1:
        raise ValueError("Interval level must be between zero and one.")
    groups = defaultdict(list)
    for index, row in enumerate(records):
        group = groups[row.get("cluster", index)]
        estimate = row.get("outcomes", {}).get(method, {}).get("stiffness_kpa")
        if estimate is not None and np.isfinite(estimate) and estimate > 0:
            relative_error = abs(estimate - row["reference_kpa"]) / estimate
            group.append((relative_error, estimate))
    cluster_ids = list(groups)
    shuffled = np.random.default_rng(seed).permutation(len(cluster_ids))
    half = len(cluster_ids) // 2
    calibration = [groups[cluster_ids[i]] for i in shuffled[:half] if groups[cluster_ids[i]]]
    test = [groups[cluster_ids[i]] for i in shuffled[half:] if groups[cluster_ids[i]]]
    rank = int(np.ceil((len(calibration) + 1) * level))
    result = {
        "level": level, "calibration_clusters": len(calibration), "test_clusters": len(test),
        "test_accepted_scans": sum(map(len, test)),
    }
    if rank > len(calibration) or not test:
        result["reason"] = "Too few independent calibration clusters for a finite interval at this level."
        return result
    worst_errors = sorted(max(error for error, _ in group) for group in calibration)
    relative_margin = worst_errors[rank - 1]
    test_scans = [observation for group in test for observation in group]
    result.update({
        "relative_half_width": relative_margin,
        "test_scans_covered": sum(error <= relative_margin for error, _ in test_scans),
        "test_clusters_entirely_covered": sum(all(error <= relative_margin for error, _ in group) for group in test),
        "median_interval_width_kpa": float(np.median([
            estimate * (1 + relative_margin - max(0, 1 - relative_margin)) for _, estimate in test_scans
        ])),
    })
    return result


def analyze(records, tolerance=2.0, bootstrap_samples=2000, seed=431):
    if not np.isfinite(tolerance) or tolerance <= 0 or bootstrap_samples < 1:
        raise ValueError("Tolerance and bootstrap count must be positive.")
    if not records:
        raise ValueError("The file has no complete evaluation records yet.")
    methods = tuple(records[0]["errors_kpa"])
    if any(set(row["errors_kpa"]) != set(methods) for row in records):
        raise ValueError("All rows must have results from the same methods.")
    reference_method = next((name for name in ("waveform-ml", "current_ml", "robust") if name in methods), methods[0])
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for index, row in enumerate(records):
        group = row.get("group", "unspecified")
        conditions = row.get("conditions", {})
        index_row = (index, row)
        groups["all"].append(index_row)
        groups[f"scenario/{group}"].append(index_row)
        lower_kpa = int(row["reference_kpa"] // 10) * 10
        groups[f"stiffness/{lower_kpa:02d}-to-below-{lower_kpa + 10:02d}-kPa"].append(index_row)
        if conditions.get("shear_rheology"):
            groups[f'rheology/{conditions["shear_rheology"]}'].append(index_row)
        if conditions.get("artifacts"):
            for artifact in conditions["artifacts"]:
                groups[f"artifact/{artifact}"].append(index_row)
        physics = conditions.get("physics", {})
        if {"skin_m", "fat_m", "muscle_m"} <= physics.keys():
            capsule_mm = 1000 * sum(physics[name] for name in ("skin_m", "fat_m", "muscle_m"))
            if capsule_mm < 25:
                band = "below-25-mm"
            elif capsule_mm < 35:
                band = "25-to-below-35-mm"
            else:
                band = "35-mm-or-more"
            groups[f"capsule-depth/{band}"].append(index_row)

    report = {
        "tolerance_kpa": tolerance, "reference_method": reference_method, "scans": len(records),
        "bootstrap_samples": bootstrap_samples, "groups": {},
    }
    for name, entries in sorted(groups.items()):
        clusters = [row.get("cluster", i) for i, row in entries]
        baseline = np.array([row["errors_kpa"][reference_method] for _, row in entries], dtype=float)
        baseline_ok = baseline <= tolerance
        output = {}
        for method in methods:
            errors = np.array([row["errors_kpa"][method] for _, row in entries], dtype=float)
            hits = errors <= tolerance
            accepted = np.isfinite(errors)
            jointly_accepted = np.isfinite(baseline) & accepted
            total, hit_count, accept_count = len(entries), int(hits.sum()), int(accepted.sum())
            stats = {
                "total": total, "accepted": accept_count, "retakes": total - accept_count,
                "within_tolerance": hit_count, "accepted_outside_tolerance": accept_count - hit_count,
                "all_scan_success_rate": hit_count / total,
                "all_scan_success_rate_95ci": paired_interval(hits, clusters, rng, bootstrap_samples)
                if len(set(clusters)) < total else rate_interval(hit_count, total),
                "accepted_mae_kpa": float(errors[accepted].mean()) if accept_count else None,
            }
            speed_errors, relative_speed_errors = [], []
            for _, row in entries:
                measured_kpa = row.get("outcomes", {}).get(method, {}).get("stiffness_kpa")
                if measured_kpa is None or not np.isfinite(measured_kpa) or measured_kpa <= 0:
                    continue
                reference_speed = np.sqrt(row["reference_kpa"] / 3)
                measured_speed = np.sqrt(measured_kpa / 3)
                speed_errors.append(measured_speed - reference_speed)
                relative_speed_errors.append(100 * (measured_speed / reference_speed - 1))
            if speed_errors:
                stats["accepted_speed_mae_m_s"] = float(np.mean(np.abs(speed_errors)))
                stats["accepted_speed_bias_percent"] = float(np.mean(relative_speed_errors))
                stats["all_scan_within_10_percent_speed"] = int(np.count_nonzero(np.abs(relative_speed_errors) <= 10))
            retake_reasons = defaultdict(int)
            for _, row in entries:
                result = row.get("outcomes", {}).get(method, {})
                if result.get("reason"):
                    retake_reasons[result["reason"]] += 1
            if retake_reasons:
                stats["retake_reasons"] = dict(retake_reasons)
            if method != reference_method:
                diff = hits.astype(int) - baseline_ok.astype(int)
                stats["paired_comparison"] = {
                    "new_successes": int(np.count_nonzero(diff == 1)),
                    "lost_successes": int(np.count_nonzero(diff == -1)),
                    "success_rate_change": float(diff.mean()),
                    "success_rate_change_95ci": paired_interval(diff, clusters, rng, bootstrap_samples),
                    "jointly_accepted": int(jointly_accepted.sum()),
                    "paired_mae_change_kpa": float((errors[jointly_accepted] - baseline[jointly_accepted]).mean())
                    if jointly_accepted.any() else None,
                }
            output[method] = stats
        report["groups"][name] = output
    return report


def compare_acquisitions(records, baseline, tolerance, bootstrap_samples, seed=661):
    """Compare shorter and slower acquisitions with the same underlying RF."""
    groups = defaultdict(dict)
    for row in records:
        if "cluster" not in row:
            raise ValueError("Acquisition comparisons require a shared capture identifier.")
        group = groups[row["group"]]
        if row["cluster"] in group:
            raise ValueError("Each setting can have only one measurement for a given capture.")
        group[row["cluster"]] = row
    controls = groups.get(baseline)
    if not controls:
        raise ValueError(f"The acquisition baseline {baseline!r} is absent.")
    methods = tuple(next(iter(controls.values()))["errors_kpa"])
    rng = np.random.default_rng(seed)
    result = {"baseline": baseline, "settings": {}}
    for settings, named in groups.items():
        shared = sorted(controls.keys() & named.keys())
        if settings == baseline or not shared:
            continue
        compared = {}
        for method in methods:
            recorded = np.array([named[key]["errors_kpa"][method] for key in shared], dtype=float)
            control = np.array([controls[key]["errors_kpa"][method] for key in shared], dtype=float)
            differences = (recorded <= tolerance).astype(int) - (control <= tolerance).astype(int)
            compared[method] = {
                "paired_captures": len(shared),
                "new_successes": int(np.count_nonzero(differences > 0)),
                "lost_successes": int(np.count_nonzero(differences < 0)),
                "success_rate_change": float(differences.mean()),
                "success_rate_change_95ci": paired_interval(
                    differences, [controls[key].get("resample_cluster", key) for key in shared], rng, bootstrap_samples,
                ),
            }
        result["settings"][settings] = compared
    return result


def compare_rf_backends(primary, alternate, tolerance, bootstrap_samples):
    paired_rows = []
    for backend, rows in (("primary", primary), ("alternate", alternate)):
        for row in rows:
            case_id = (row["seed"], row["group"], row["conditions"]["shear_rheology"])
            paired_rows.append(row | {"group": backend, "cluster": case_id, "resample_cluster": row["seed"]})
    reference = {row["cluster"]: row["reference_kpa"] for row in paired_rows if row["group"] == "primary"}
    for row in paired_rows:
        if row["group"] == "alternate" and row["cluster"] in reference:
            if not np.isclose(reference[row["cluster"]], row["reference_kpa"], rtol=1e-10, atol=1e-10):
                raise ValueError("Paired acoustic backend records must share the same simulated reference.")
    return compare_acquisitions(paired_rows, "primary", tolerance, bootstrap_samples)


def compare_scenarios(records, baseline, tolerance, bootstrap_samples):
    """Pair nuisance conditions by simulated target and material law."""
    matched = []
    for row in records:
        target_seed = row["seed"]
        if "shear_rheology" not in row["conditions"]:
            raise ValueError("Scenario comparisons require a material law for each capture.")
        same_target = (target_seed, row["conditions"]["shear_rheology"])
        matched.append(row | {"cluster": same_target, "resample_cluster": target_seed})
    return compare_acquisitions(matched, baseline, tolerance, bootstrap_samples)


def sweep_hybrid_agreement(records, tolerance):
    """Describe the coverage trade-off as the speed agreement limit changes."""
    points = []
    for gap_fraction in (0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30):
        correct = inaccurate = retakes = 0
        for row in records:
            methods = row["outcomes"]
            strict = methods["spectral"]
            candidate = methods["spectral-consensus"]
            waveform = methods["waveform-ml"]
            result = strict["stiffness_kpa"]
            if result is None and candidate["raw_shear_speed_m_s"] and waveform["raw_shear_speed_m_s"]:
                ratio = candidate["raw_shear_speed_m_s"] / waveform["raw_shear_speed_m_s"]
                if 1 / (1 + gap_fraction) <= ratio <= 1 + gap_fraction:
                    result = candidate["stiffness_kpa"]
            if result is None:
                retakes += 1
            elif abs(result - row["reference_kpa"]) <= tolerance:
                correct += 1
            else:
                inaccurate += 1
        points.append({
            "speed_agreement_percent": 100 * gap_fraction, "attempts": len(records),
            "within_tolerance": correct, "outside_tolerance": inaccurate, "retakes": retakes,
        })
    return points


def plot_outcomes(report, path):
    """Plot all-scan outcomes so accepted error cannot hide retakes."""
    import matplotlib.pyplot as plt

    all_scans = report["groups"]["all"]
    labels = list(all_scans)
    total = report["scans"]
    fig, ax = plt.subplots(figsize=(9, 1.15 * len(labels) + 1.7), layout="constrained")
    positions = np.arange(len(labels))
    starts = np.zeros(len(labels))
    for field, color, label in (
        ("within_tolerance", "#08685D", f'Within {report["tolerance_kpa"]:g} kPa'),
        ("accepted_outside_tolerance", "#AC4B28", "Accepted outside tolerance"),
        ("retakes", "#DCE2EB", "Retake"),
    ):
        counts = np.array([all_scans[name][field] for name in labels])
        percentages = 100 * counts / total
        ax.barh(positions, percentages, left=starts, height=0.56, color=color, label=label)
        for index, (left, width, count) in enumerate(zip(starts, percentages, counts)):
            if width >= 7:
                ax.text(left + width / 2, index, str(count), va="center", ha="center",
                        color="#243040" if field == "retakes" else "white", fontsize=10)
        starts += percentages
    ax.set_title(f"Outcome on {total} held-out synthetic scans", loc="left", fontweight="bold")
    ax.set_xlabel("Share of all attempted scans (%)")
    ax.set_yticks(positions, labels)
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3, frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_acquisitions(report, path):
    import matplotlib.pyplot as plt

    by_rate = defaultdict(list)
    for name, values in report["groups"].items():
        rate, sep, duration = name.removeprefix("scenario/").partition("-Hz_")
        if name.startswith("scenario/") and sep and duration.endswith("-ms"):
            by_rate[int(rate)].append((int(duration.removesuffix("-ms")), values))
    if not by_rate:
        raise ValueError("The acquisition plot requires duration and rate groups.")
    fig, axes = plt.subplots(2, len(by_rate), squeeze=False, sharex="col", sharey=True,
                             figsize=(4 * len(by_rate) + 1, 6), layout="constrained")
    for col, (rate, runs) in enumerate(sorted(by_rate.items())):
        runs.sort(key=lambda run: run[0])
        durations = [duration for duration, _ in runs]
        axes[0, col].set_title(f"{rate:,} lines/s", loc="left")
        for method in runs[0][1]:
            for row, outcome in enumerate(("within_tolerance", "retakes")):
                percentages = [100 * group[method][outcome] / group[method]["total"] for _, group in runs]
                axes[row, col].plot(durations, percentages, marker="o", label=method)
                axes[row, col].set_ylim(0, 100)
                axes[row, col].grid(axis="y", alpha=0.2)
        axes[1, col].set_xticks(durations)
        axes[1, col].set_xlabel("Capture duration (ms)")
    axes[0, 0].set_ylabel(f'Within {report["tolerance_kpa"]:g} kPa (%)')
    axes[1, 0].set_ylabel("Retakes (%)")
    axes[0, -1].legend(frameon=False, fontsize=9)
    fig.suptitle("Matched simulated RF acquisition settings", fontweight="bold")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--tolerance-kpa", type=float, default=2)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--interval-level", type=float, help="Also evaluate uncertainty on separate clusters.")
    parser.add_argument("--acquisition-baseline", help="Pair capture settings against this group, e.g. 3000-Hz_80-ms.")
    parser.add_argument("--compare-rf", type=Path, help="Pair the same scenarios with a different acoustic RF forward model.")
    parser.add_argument("--scenario-baseline", help="Compare scenarios within each simulated target and material law.")
    parser.add_argument("--hybrid-sweep", action="store_true", help="Describe the speed-agreement threshold trade-off.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figure", type=Path, help="Optional outcome chart, e.g. outcomes.png.")
    parser.add_argument("--acquisition-figure", type=Path, help="Optional acquisition settings comparison chart.")
    args = parser.parse_args()
    try:
        records = list(load_records(args.records))
        report = analyze(records, args.tolerance_kpa, args.bootstrap)
        if args.interval_level is not None:
            report["held_out_uncertainty"] = {
                method: evaluate_uncertainty(records, method, args.interval_level, seed=8102)
                for method in report["groups"]["all"]
            }
        if args.acquisition_baseline:
            report["paired_acquisition"] = compare_acquisitions(
                records, args.acquisition_baseline, args.tolerance_kpa, args.bootstrap,
            )
        if args.compare_rf:
            report["paired_rf_backends"] = compare_rf_backends(
                records, list(load_records(args.compare_rf)), args.tolerance_kpa, args.bootstrap,
            )
        if args.scenario_baseline:
            report["paired_scenarios"] = compare_scenarios(
                records, args.scenario_baseline, args.tolerance_kpa, args.bootstrap,
            )
        if args.hybrid_sweep:
            report["exploratory_hybrid_thresholds"] = sweep_hybrid_agreement(records, args.tolerance_kpa)
        if args.figure:
            plot_outcomes(report, args.figure)
        if args.acquisition_figure:
            plot_acquisitions(report, args.acquisition_figure)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        args.output.write_text(encoded, encoding="utf-8")


if __name__ == "__main__":
    main()
