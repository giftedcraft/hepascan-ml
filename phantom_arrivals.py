"""Fit one gelatin impulse from independently picked wave arrivals."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean


def fit_path(distances_m, arrivals_s):
    mean_distance = fmean(distances_m)
    mean_time = fmean(arrivals_s)
    centred = [distance - mean_distance for distance in distances_m]
    slowness = sum(dx * (time - mean_time) for dx, time in zip(centred, arrivals_s))
    slowness /= sum(dx * dx for dx in centred)
    intercept = mean_time - slowness * mean_distance
    residual_ms = [
        1000 * (time - intercept - slowness * distance)
        for distance, time in zip(distances_m, arrivals_s)
    ]
    return {
        "speed_m_s": 1 / slowness if slowness > 0 else None,
        "fitted_time_origin_ms": 1000 * intercept,
        "residual_ms": residual_ms,
        "rmse_ms": math.sqrt(fmean(error**2 for error in residual_ms)),
    }


def estimate(depth_mm, arrival_ms, spacing_mm, density_kg_m3=1000.0):
    """Use a straight ray from the piston centre on the phantom surface."""
    if not math.isfinite(spacing_mm) or spacing_mm < 0:
        raise ValueError("Spacing must be finite and nonnegative.")
    if not math.isfinite(density_kg_m3) or density_kg_m3 <= 0:
        raise ValueError("Density must be finite and positive.")
    if len(depth_mm) != len(arrival_ms) or len(depth_mm) < 3:
        raise ValueError("Supply matched depths and arrivals for at least three windows.")
    pairs = sorted(zip(depth_mm, arrival_ms))
    depths, times = map(list, zip(*pairs))
    if len(set(depths)) != len(depths) or any(not math.isfinite(z) or z <= 0 for z in depths):
        raise ValueError("Depths must be finite, positive and unique.")
    if not all(map(math.isfinite, times)):
        raise ValueError("Arrival times must be finite.")
    depth_m = [z / 1000 for z in depths]
    time_s = [time / 1000 for time in times]
    paths = [math.hypot(z, spacing_mm) for z in depths]
    diagonal = fit_path([path / 1000 for path in paths], time_s)
    axial = fit_path(depth_m, time_s)
    speed = diagonal["speed_m_s"]
    stiffness = None if speed is None else 3 * density_kg_m3 * speed**2 / 1000
    return {
        "status": "fit" if speed is not None else "retake",
        "reason": None if speed is not None else "No positive travel-time slope.",
        "spacing_mm": spacing_mm,
        "density_kg_m3": density_kg_m3,
        "depth_mm": depths,
        "arrival_ms": times,
        "path_mm": paths,
        "diagonal_fit": diagonal,
        "depth_only_comparison": axial,
        "apparent_stiffness_kpa": stiffness,
    }


def add_arguments(parser):
    parser.add_argument("arrivals", type=Path, help="CSV with depth_mm and arrival_ms for one shot.")
    parser.add_argument("--spacing-mm", type=float, required=True, help="Measured centre distance in mm.")
    parser.add_argument("--density", type=float, default=1000.0, help="Gelatin density in kg/m^3.")


def run(args, parser):
    try:
        with args.arrivals.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        result = estimate(
            [float(row["depth_mm"]) for row in rows],
            [float(row["arrival_ms"]) for row in rows],
            args.spacing_mm,
            args.density,
        )
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "fit" else 2


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_arguments(cli)
    raise SystemExit(run(cli.parse_args(), cli))
