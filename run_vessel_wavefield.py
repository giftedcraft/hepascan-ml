"""Measure wave distortion around a soft inclusion in a 2D shear model."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import correlate, correlation_lags

from spectral_estimator import fit_spectral


def shear_field(diameter_m, *, offset_m=0.0, spacing_m=0.0005, speed_m_s=2.0, receiver_depths_m=None):
    """Integrate an anti-plane shear wave with a soft circular inclusion.

    The scalar model evolves transverse displacement perpendicular to the
    computational plane. The inclusion is soft elastic material, a simple
    shear-scattering proxy for a vessel. It does not model blood pressure,
    a moving wall, or compression waves.
    """
    if (not np.all(np.isfinite([diameter_m, offset_m, spacing_m, speed_m_s]))
            or diameter_m < 0 or diameter_m > 0.025 or abs(offset_m) > 0.028
            or not 0.0002 <= spacing_m <= 0.001 or speed_m_s <= 0):
        raise ValueError("Use a valid inclusion size, offset, grid spacing, and reference speed.")
    x = np.arange(-0.050, 0.050 + 0.5 * spacing_m, spacing_m)
    z = np.arange(0, 0.085 + 0.5 * spacing_m, spacing_m)
    dt = 0.45 * spacing_m / (np.sqrt(2) * speed_m_s)
    duration_s = 0.070
    time = np.arange(int(np.ceil(duration_s / dt))) * dt
    xgrid, zgrid = np.meshgrid(x, z)
    inclusion = (xgrid - offset_m)**2 + (zgrid - 0.036)**2 < (diameter_m / 2)**2
    # mu/rho has speed-squared units because density is uniform in this test.
    modulus = np.where(inclusion, (0.10 * speed_m_s)**2, speed_m_s**2)
    faces_x = 2 * modulus[:, :-1] * modulus[:, 1:] / (modulus[:, :-1] + modulus[:, 1:])
    faces_z = 2 * modulus[:-1] * modulus[1:] / (modulus[:-1] + modulus[1:])
    side_sponge = np.clip((np.abs(xgrid) - 0.038) / 0.012, 0, 1)
    end_sponge = np.clip((zgrid - 0.073) / 0.012, 0, 1)
    damp = 0.5 * dt * 1600 * np.maximum(side_sponge, end_sponge)**2
    receivers = np.array([0.024, 0.035, 0.044, 0.055, 0.064]) if receiver_depths_m is None else receiver_depths_m
    receiver_rows = np.array([np.argmin(np.abs(z - location)) for location in receivers])
    lateral_rows = np.array([np.argmin(np.abs(x - location)) for location in (-0.012, 0, 0.012)])
    traces = np.zeros((len(receivers), len(lateral_rows), len(time)))
    previous = np.zeros_like(modulus)
    current = np.zeros_like(modulus)
    following = np.zeros_like(modulus)
    scale = (dt / spacing_m)**2
    launch = 20e-6 * np.sin(2 * np.pi * 50 * time) * np.sin(np.pi * np.minimum(time / 0.020, 1))**2

    for index, amplitude in enumerate(launch):
        current[0] = amplitude
        traces[:, :, index] = current[receiver_rows[:, None], lateral_rows]
        flux_x = faces_x * np.diff(current, axis=1)
        flux_z = faces_z * np.diff(current, axis=0)
        spatial = np.diff(flux_x[1:-1], axis=1) + np.diff(flux_z[:, 1:-1], axis=0)
        damping = damp[1:-1, 1:-1]
        following[1:-1, 1:-1] = (2 * current[1:-1, 1:-1] - (1 - damping) * previous[1:-1, 1:-1]
                                  + scale * spatial) / (1 + damping)
        previous, current, following = current, following, previous
    return time, z[receiver_rows], x[lateral_rows], traces


def measure_delay(early, late, time_s):
    correlation = correlate(late, early, mode="full")
    lags = correlation_lags(len(late), len(early), mode="full")
    return float(lags[np.argmax(correlation)] * (time_s[1] - time_s[0]))


def plot_receiver_traces(output):
    import matplotlib.pyplot as plt

    with np.load(output / "receiver_traces.npz", allow_pickle=False) as capture:
        time_ms = 1000 * capture["time_s"]
        uniform, inclusion = capture["uniform"], capture["centered_16mm"]
        depths_mm, offsets_mm = 1000 * capture["depth_m"], 1000 * capture["lateral_m"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True, layout="constrained")
    receiver = -2
    for ax, lateral in zip(axes, (1, 2)):
        ax.plot(time_ms, 1e6 * uniform[receiver, lateral], color="#425A70", label="Uniform material")
        ax.plot(time_ms, 1e6 * inclusion[receiver, lateral], color="#09675D", label="16 mm soft inclusion")
        ax.set_title(f"Receiver offset {offsets_mm[lateral]:.0f} mm", loc="left")
        ax.set_xlabel("Time (ms)")
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Transverse displacement (μm)")
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle(f"Simulated receiver traces at {depths_mm[receiver]:.0f} mm depth", fontweight="bold")
    fig.savefig(output / "receiver_traces.png", dpi=180)
    plt.close(fig)


def recover_background_speed(time_s, depth_m, lateral_m, traces, diameter_mm, offset_mm):
    """Use ideal mechanical traces to compare fixed and vessel-excluded inputs."""
    prf = 1 / (time_s[1] - time_s[0])
    quality = np.tile([0.0, 1.0], (len(depth_m), 1))
    estimates = []
    for column, lateral in enumerate(lateral_m):
        motion = prf * np.diff(traces[:, column], axis=1)
        fixed = np.ones_like(depth_m, dtype=bool)
        inside = (depth_m - 0.036)**2 + (lateral - offset_mm / 1000)**2 < (diameter_mm / 2000)**2
        for mode, mask in (("fixed", fixed), ("known-inclusion-excluded", ~inside)):
            fit = fit_spectral(motion, depth_m, prf, quality, mask, 50, confirm_ambiguous=True)
            estimates.append({"method": mode, "lateral_mm": float(lateral * 1000),
                              "speed_m_s": fit.speed_m_s, "reason": fit.reason})
    return estimates


def mesh_check():
    """Repeat a uniform and a soft-inclusion case at three spatial resolutions."""
    receiver_depths = np.arange(0.024, 0.0655, 0.001)
    rows = []
    for spacing in (0.001, 0.0005, 0.00025):
        time, depths, lateral, uniform = shear_field(0, spacing_m=spacing, receiver_depths_m=receiver_depths)
        _, _, _, inclusion = shear_field(0.016, spacing_m=spacing, receiver_depths_m=receiver_depths)
        first, second = [int(np.argmin(abs(depths - point))) for point in (0.024, 0.044)]
        delay = measure_delay(uniform[first, 1], uniform[second, 1], time)
        receiver = int(np.argmin(abs(depths - 0.055)))
        ratio = np.sum(inclusion[receiver, 1]**2) / np.sum(uniform[receiver, 1]**2)
        rows.append({
            "spacing_mm": 1000 * spacing, "uniform_speed_m_s": float((depths[second] - depths[first]) / delay),
            "center_squared_displacement_ratio_at_55_mm": float(ratio),
            "soft_inclusion_phase_recovery": recover_background_speed(time, depths, lateral, inclusion, 16, 0),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase-recovery", action="store_true", help="Also test speed recovery from ideal displacement traces.")
    parser.add_argument("--mesh-check", action="store_true", help="Repeat the central case at three grid spacings.")
    args = parser.parse_args()
    time, depths, lateral, baseline = shear_field(0)
    delay = measure_delay(baseline[0, 1], baseline[2, 1], time)
    baseline_speed = float((depths[2] - depths[0]) / delay)
    if abs(baseline_speed - 2.0) > 0.08:
        parser.error("The homogeneous reference failed the expected 2 m/s propagation check.")
    records = []
    example = None
    for diameter_mm in (0, 8, 12, 16):
        for offset_mm in (0, 6, 12):
            receiver_depths = np.arange(0.024, 0.0655, 0.0005) if args.phase_recovery else None
            _, case_depths, _, full_motion = shear_field(
                diameter_mm / 1000, offset_m=offset_mm / 1000, receiver_depths_m=receiver_depths,
            )
            matches = [np.argmin(np.abs(case_depths - depth)) for depth in depths]
            motion = full_motion[matches]
            displacement_ratio = np.sum(motion[-2]**2, axis=1) / np.sum(baseline[-2]**2, axis=1)
            if diameter_mm == 16 and offset_mm == 0:
                example = motion
            result = {
                "diameter_mm": diameter_mm, "offset_mm": offset_mm,
                "receiver_depth_mm": float(depths[-2] * 1000),
                "receiver_offsets_mm": (1000 * lateral).tolist(),
                "squared_displacement_ratio": displacement_ratio.tolist(),
            }
            if args.phase_recovery:
                result["background_target_m_s"] = 2.0
                result["phase_fits"] = recover_background_speed(
                    time, case_depths, lateral, full_motion, diameter_mm, offset_mm,
                )
            records.append(result)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "receiver_traces.npz", time_s=time, depth_m=depths, lateral_m=lateral,
                        uniform=baseline, centered_16mm=example)
    summary = {"uniform_speed_m_s": baseline_speed, "results": records}
    if args.mesh_check:
        summary["mesh_check"] = mesh_check()
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_receiver_traces(args.output)
    print(f"Homogeneous check: {baseline_speed:.3f} m/s. Completed {len(records)} inclusion conditions.")


if __name__ == "__main__":
    main()
