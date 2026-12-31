import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from io import BytesIO
from pathlib import Path
from pickle import UnpicklingError
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile, is_zipfile

import joblib
import numpy as np
import pymust
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import uniform_filter1d
from scipy.optimize import least_squares, minimize_scalar
from scipy.signal import butter, filtfilt, hilbert
from scipy.special import expit

from liver_condition_scenarios import LIVER_SCENARIOS, liver_visit_settings
from liver_simulation import sample_scan_physics, shear_motion
from portal_simulation import PORTAL_SCENARIOS, portal_visit_settings
from rf_forward import BandlimitedEcho
from spectral_estimator import fit_spectral
from stiffness_trend import summarize_trend

SHEAR_FREQUENCY_HZ = 50.0
PROBE_CENTER_HZ = 5e6  # Nominal 5P6 center frequency
PROBE_APERTURE_M = 6e-3  # Approximate the straight 5P6 element
RF_SAMPLE_RATE_HZ = 60e6  # pic0rick capture header
SIMULATED_EFFECTIVE_PRF_HZ = 3000.0  # Bench timing target, not a measured burst rate
OMEGA = 2 * np.pi * SHEAR_FREQUENCY_HZ
DENSITY_KG_M3 = 1000.0
MODEL_PATH = Path(__file__).with_name("hosa_depth_weights.joblib")
SCAN_METHODS = ("baseline", "robust", "ml", "waveform", "waveform-ml")
SPECTRAL_METHODS = ("spectral", "spectral-point", "spectral-consensus", "spectral-multilag")
MEASUREMENT_METHODS = (*SCAN_METHODS, *SPECTRAL_METHODS, "hybrid")
TISSUE_MODELS = ("homogeneous", "heterogeneous")
SIMULATION_MODELS = ("physiological", "legacy")
SHEAR_RHEOLOGIES = ("kelvin-voigt", "springpot")
RF_BACKENDS = ("pymust", "bandlimited")
SCAN_ARTIFACTS = (
    "clean", "large-vessel", "shadow", "attenuation", "poor-contact",
    "motion", "clipping", "reverberation", "dropout",
)
SIMULATION_ARTIFACTS = (*SCAN_ARTIFACTS, "probe-vibration")
ROI_START_M = 0.025
ROI_END_M = 0.065


def speed_to_kpa(speed):
    return 3 * DENSITY_KG_M3 * speed**2 / 1000


@dataclass
class LiverProfile:
    depth_m: np.ndarray
    stiffness_kpa: np.ndarray
    travel_s: np.ndarray
    speckle_scale: np.ndarray

    @property
    def effective_speed(self):
        return float(np.ptp(self.depth_m) / self.travel_s[-1])


def make_liver_profile(stiffness_kpa, rng, tissue_model, start_m=ROI_START_M, end_m=ROI_END_M):
    """Construct a depth-varying parenchyma profile and integrate slowness."""
    depth = np.linspace(start_m, end_m, 401)
    stiffness = np.full_like(depth, stiffness_kpa)
    speckle = np.ones_like(depth)
    if tissue_model == "heterogeneous":
        knots = np.linspace(start_m, end_m, 7)
        variation = np.interp(depth, knots, rng.normal(0, 0.18, knots.size))
        center = rng.uniform(start_m + 0.175 * (end_m - start_m), start_m + 0.875 * (end_m - start_m))
        width = rng.uniform(0.002, 0.006)
        patch = rng.choice((-1, 1)) * rng.uniform(0.15, 0.45)
        variation += patch * np.exp(-0.5 * ((depth - center) / width)**2)
        stiffness *= np.clip(np.exp(variation), 0.55, 1.75)
        speckle = np.exp(np.interp(depth, knots, rng.uniform(-0.6, 0.6, knots.size)))
    local_speed = np.sqrt(stiffness * 1000 / (3 * DENSITY_KG_M3))
    travel = cumulative_trapezoid(1 / local_speed, depth, initial=0)
    return LiverProfile(depth, stiffness, travel, speckle)


def add_vessels(positions, reflectivity, rng, *, large_crossing=False, liver_start_m=ROI_START_M,
                physiological=False):
    """Add weak lumen echoes, wall scatterers, and lumen motion for oblique vessels."""
    flow = np.zeros_like(positions)
    motion_scale = np.ones(len(positions))
    wall_positions, wall_reflectivity = [], []
    center_start = max(0.032, liver_start_m + 0.006)
    center_end = max(0.058, center_start + 0.008)
    for index in range(int(rng.integers(1, 3))):
        center = np.array([0, rng.uniform(-0.002, 0.002), rng.uniform(center_start, center_end)])
        axis = np.array([1.0, rng.uniform(-0.3, 0.3), rng.uniform(-0.8, 0.8)])
        radius = rng.uniform(0.0008, 0.0025)
        if large_crossing and index == 0:
            large_start = max(0.039, liver_start_m + 0.009)
            center = np.array([0, rng.uniform(-0.001, 0.001), rng.uniform(large_start, max(0.051, large_start + 0.006))])
            radius = rng.uniform(0.004, 0.008)
        axis /= np.linalg.norm(axis)
        normal = np.cross(axis, [0, 0, 1])
        normal /= np.linalg.norm(normal)
        second_normal = np.cross(axis, normal)
        relative = positions - center
        axial = relative @ axis
        radial = relative - axial[:, None] * axis
        lumen = (np.linalg.norm(radial, axis=1) < radius) & (flow[:, 0] == 0)
        reflectivity[lumen] *= 0.12
        motion_scale[lumen] = 0.25
        flow_range = (0.025, 0.16) if physiological else (0.005, 0.025)
        flow[lumen] = rng.uniform(*flow_range) * rng.choice((-1, 1)) * axis

        # Points on the cylinder surface represent its tissue-fluid interface.
        angle = rng.uniform(0, 2 * np.pi, 48)
        along = rng.uniform(-0.004, 0.004, angle.size)
        walls = center + along[:, None] * axis + radius * (
            np.cos(angle)[:, None] * normal + np.sin(angle)[:, None] * second_normal
        )
        wall_positions.append(walls)
        wall_reflectivity.append(rng.normal(0, 1.2, angle.size))
    walls = np.vstack(wall_positions)
    return (
        np.vstack((positions, walls)), np.concatenate((reflectivity, *wall_reflectivity)),
        np.vstack((flow, np.zeros_like(walls))), np.concatenate((motion_scale, np.ones(len(walls)))),
    )


@dataclass
class LiverAnatomy:
    liver: np.ndarray
    vessels: np.ndarray
    spacing_mm: np.ndarray


def read_mask_series(archive, members, dcmread):
    """Read one binary DICOM stack in physical slice order."""
    slices = [dcmread(BytesIO(archive.read(name))) for name in members]
    orientation = np.asarray(slices[0].ImageOrientationPatient, dtype=float)
    normal = np.cross(orientation[:3], orientation[3:])
    slices.sort(key=lambda ds: np.dot(ds.ImagePositionPatient, normal))
    origins = np.asarray([ds.ImagePositionPatient for ds in slices], dtype=float)
    steps = np.diff(origins, axis=0) @ normal
    if len(steps) == 0 or steps[0] <= 0 or not np.allclose(steps, steps[0], atol=0.01):
        raise ValueError("IRCAD masks need at least two evenly spaced slices.")
    spacing = np.asarray(slices[0].PixelSpacing, dtype=float)
    expected_origins = origins[0] + np.arange(len(slices))[:, None] * steps[0] * normal
    if (np.any(spacing <= 0) or not np.allclose(origins, expected_origins, atol=0.02)
            or any(not np.allclose(ds.ImageOrientationPatient, orientation)
                   or not np.allclose(ds.PixelSpacing, spacing) for ds in slices)):
        raise ValueError("IRCAD mask slices must share one aligned, regular voxel grid.")
    stack = np.stack([ds.pixel_array != 0 for ds in slices])
    # Probe coordinates use column, slice, and row as lateral, elevation, and depth.
    return stack.transpose(2, 0, 1), np.array([spacing[1], steps[0], spacing[0]]), origins, orientation


def load_ircad_anatomy(case_zip):
    """Import liver and vessel geometry from a 3D-IRCADb-01 case or masks ZIP."""
    try:
        from pydicom import dcmread
    except ImportError as error:
        raise ValueError("Install pydicom to import IRCAD data: python -m pip install pydicom") from error

    with ZipFile(case_zip) as case:
        mask_zips = [name for name in case.namelist() if Path(name).name.lower() == "masks_dicom.zip"]
        if len(mask_zips) > 1:
            raise ValueError("Expected one IRCAD case with a single nested MASKS_DICOM.zip.")
        if not mask_zips:
            return read_ircad_mask_archive(case, dcmread)
        with ZipFile(BytesIO(case.read(mask_zips[0]))) as masks:
            return read_ircad_mask_archive(masks, dcmread)


def read_ircad_mask_archive(masks, dcmread):
    series = {}
    for name in masks.namelist():
        parts = Path(name).parts
        if name.endswith("/") or len(parts) < 2:
            continue
        series.setdefault(parts[-2].lower(), []).append(name)
    vessel_names = {"portalvein", "venoussystem", "hepaticvein"} & series.keys()
    if "liver" not in series or not vessel_names:
        raise ValueError("The IRCAD masks ZIP needs a liver mask and a portal or hepatic vessel mask.")
    liver, spacing, origins, orientation = read_mask_series(masks, series["liver"], dcmread)
    vessels = np.zeros_like(liver)
    for name in sorted(vessel_names):
        mask, mask_spacing, mask_origins, mask_orientation = read_mask_series(masks, series[name], dcmread)
        if (mask.shape != liver.shape or not np.allclose(mask_spacing, spacing)
                or not np.allclose(mask_origins, origins) or not np.allclose(mask_orientation, orientation)):
            raise ValueError(f"IRCAD mask {name} does not align with the liver mask.")
        vessels |= mask & liver
    if not np.any(vessels):
        raise ValueError("The selected IRCAD case has no labelled vessels inside the liver.")
    return LiverAnatomy(liver, vessels, spacing)


def sample_anatomy(anatomy, rng, count, start_m=ROI_START_M, end_m=ROI_END_M):
    """Choose a vessel-bearing intraliver beam and sample tissue along it."""
    spacing = anatomy.spacing_mm
    vessel_voxels = np.flatnonzero(anatomy.vessels)
    choices = rng.choice(vessel_voxels, size=min(150, vessel_voxels.size), replace=False)
    half_depth_mm = (end_m - start_m) * 500
    grid = np.stack(np.meshgrid([-4.0, 0, 4.0], [-4.0, 0, 4.0], np.linspace(-half_depth_mm, half_depth_mm, 21),
                                indexing="ij"), axis=-1).reshape(-1, 3)
    shape = np.array(anatomy.liver.shape)
    for flat_index in choices:
        center = np.array(np.unravel_index(flat_index, anatomy.liver.shape))
        check = center + np.rint(grid / spacing).astype(int)
        if np.any(check < 0) or np.any(check >= shape):
            continue
        if np.mean(anatomy.liver[tuple(check.T)]) < 0.95:
            continue
        if not 0.01 <= np.mean(anatomy.vessels[tuple(check.T)]) <= 0.45:
            continue
        points_mm = rng.uniform([-4, -4, -half_depth_mm], [4, 4, half_depth_mm], size=(count, 3))
        indices = center + np.rint(points_mm / spacing).astype(int)
        inside = anatomy.liver[tuple(indices.T)]
        points_mm = points_mm[inside]
        indices = indices[inside]
        lumen = anatomy.vessels[tuple(indices.T)]
        if not np.any(lumen) or len(indices) < 0.8 * count:
            continue
        wall = np.zeros(len(indices), dtype=bool)
        for offset in np.vstack((np.eye(3, dtype=int), -np.eye(3, dtype=int))):
            adjacent = np.clip(indices + offset, 0, shape - 1)
            wall |= anatomy.vessels[tuple(adjacent.T)]
        reflectivity = rng.normal(size=len(indices)) * np.where(lumen, 0.12, np.where(wall, 1.8, 1.0))
        motion = np.where(lumen, 0.25, 1.0)
        points_mm[:, 2] += (start_m + end_m) * 500
        return points_mm / 1000, reflectivity, motion
    raise ValueError("No suitable vessel-bearing scan window was found. Try a different seed or case.")

def configure_vcte_probe(fc=PROBE_CENTER_HZ, fs=RF_SAMPLE_RATE_HZ, c=1540.0):
    """Configure a single-element approximation of the straight 5P6 probe."""
    param = pymust.utils.Param()
    param.fc = fc             # Transducer center frequency (Hz)
    param.fs = fs             # RF sampling rate (Hz)
    param.c = c               # Longitudinal sound speed (m/s)
    param.Nelements = 1       # Single-element 1D transducer
    param.width = PROBE_APERTURE_M
    param.height = PROBE_APERTURE_M  # Finite rectangular approximation in PyMUST
    param.kerf = 0.0
    param.pitch = PROBE_APERTURE_M
    param.focus = np.inf     # Model the straight probe without an elevation lens
    param.bandwidth = 70.0    # Simulation assumption pending a measured probe response
    param.radius = np.inf     # Linear (non-convex) single-element probe
    param.TXnow = 1
    param.TXfreqsweep = None
    return param

def simulate_vcte_scan(stiffness_kpa, prf=SIMULATED_EFFECTIVE_PRF_HZ, duration_s=None, n_scatterers=4000,
                       seed=None, *, snr_db=25.0, weak_echo_band=False,
                       fs=RF_SAMPLE_RATE_HZ, fc=PROBE_CENTER_HZ, c=1540.0,
                       tissue_model="homogeneous", anatomy=None, artifact="clean", extra_artifacts=(),
                       simulation_model="legacy", shear_rheology="kelvin-voigt", rf_backend="pymust",
                       excitation_on=True, drive_hz=SHEAR_FREQUENCY_HZ, metadata=None,
                       lateral_probe_offset_m=0.0, fat_acoustic_effect=None):
    """
    Simulates a 1D VCTE acquisition (2D matrix: Fast-Time Depth x Slow-Time Pulse Index).
    stiffness_kpa: Nominal parenchyma stiffness in kPa.
    Returns the effective axial travel speed of the simulated parenchyma as its reference.
    """
    rng = np.random.default_rng(seed)
    param = configure_vcte_probe(fc, fs, c)

    if tissue_model not in TISSUE_MODELS or not np.isfinite(stiffness_kpa) or stiffness_kpa <= 0:
        raise ValueError("Use a supported tissue model and a positive nominal stiffness.")
    artifacts = set((artifact, *extra_artifacts)) - {"clean"}
    if not artifacts.issubset(SIMULATION_ARTIFACTS) or (anatomy is not None and "large-vessel" in artifacts):
        raise ValueError("Choose a supported artifact. Use procedural anatomy for a forced large-vessel crossing.")
    if simulation_model not in SIMULATION_MODELS:
        raise ValueError("Choose a supported simulation model.")
    if shear_rheology not in SHEAR_RHEOLOGIES or (simulation_model == "legacy" and shear_rheology != "kelvin-voigt"):
        raise ValueError("Choose a supported shear rheology for the selected simulation model.")
    if rf_backend not in RF_BACKENDS:
        raise ValueError("Choose a supported RF backend.")
    physiological = simulation_model == "physiological"
    if fat_acoustic_effect is not None and (not physiological or not 0 <= fat_acoustic_effect <= 1):
        raise ValueError("Use a fat acoustic effect between 0 and 1 with the physiological simulator.")
    physics = sample_scan_physics(rng, fat_acoustic_effect=fat_acoustic_effect) if physiological else None
    duration_s = duration_s if duration_s is not None else (0.08 if physiological else 0.06)
    if (not np.all(np.isfinite([duration_s, prf, fs, fc, c, snr_db, drive_hz, lateral_probe_offset_m])) or
            min(duration_s, fs, fc, c, drive_hz) <= 0 or prf <= 2 * drive_hz
            or prf * duration_s < 14 or n_scatterers < 1):
        raise ValueError("Provide valid sampling rates, duration, and scatterer count.")
    start_m, end_m = (physics.capsule_m, 0.073) if physiological else (ROI_START_M, ROI_END_M)
    profile = make_liver_profile(stiffness_kpa, rng, tissue_model, start_m, end_m)

    # 2. Generate 3D liver parenchyma scatterers (25 mm to 65 mm depth window)
    x0 = rng.uniform(-4e-3, 4e-3, n_scatterers)
    y0 = rng.uniform(-4e-3, 4e-3, n_scatterers)
    z0 = rng.uniform(start_m, end_m, n_scatterers)
    rc = rng.normal(0.0, 1.0, n_scatterers)  # Gaussian speckle reflection coefficients
    flow = None
    motion_scale = 1.0
    if anatomy is not None:
        positions, rc, motion_scale = sample_anatomy(anatomy, rng, n_scatterers, start_m, end_m)
        x0, y0, z0 = positions.T
        rc *= np.interp(z0, profile.depth_m, profile.speckle_scale)
    elif tissue_model == "heterogeneous" or "large-vessel" in artifacts:
        rc *= np.interp(z0, profile.depth_m, profile.speckle_scale)
        positions, rc, flow, motion_scale = add_vessels(
            np.column_stack((x0, y0, z0)), rc, rng, large_crossing="large-vessel" in artifacts,
            liver_start_m=start_m, physiological=physiological,
        )
        x0, y0, z0 = positions.T
    arrival_s = np.interp(z0, profile.depth_m, profile.travel_s)

    # 3. Slow-time axis on the planned effective grid (3 kHz -> 180 lines over 60 ms)
    n_pulses = int(prf * duration_s)
    t_slow = np.arange(n_pulses) / prf
    reference_speed = profile.effective_speed
    if physiological:
        # Echoes from the chest wall and capsule can enter the analysis region
        # in deeper acquisitions. These reflectors do not follow liver shear motion.
        count = max(16, n_scatterers // 4)
        wall_depth = rng.uniform(0.002, start_m, count)
        capsule_depth = start_m + rng.uniform(-0.0004, 0.0004, 16)
        superficial = np.r_[wall_depth, capsule_depth]
        x0 = np.r_[x0, rng.uniform(-0.004, 0.004, len(superficial))]
        y0 = np.r_[y0, rng.uniform(-0.004, 0.004, len(superficial))]
        z0 = np.r_[z0, superficial]
        rc = np.r_[rc, rng.normal(0, 0.30, count), rng.normal(0, 0.24, len(capsule_depth))]
        motion_scale = np.r_[np.broadcast_to(motion_scale, (len(z0) - len(superficial),)), np.zeros(len(superficial))]
        if flow is not None:
            flow = np.vstack((flow, np.zeros((len(superficial), 3))))
        wave, reference_speed = shear_motion(
            physics, profile, np.column_stack((x0, y0, z0)), t_slow, drive_hz,
            (ROI_START_M, ROI_END_M), c, rheology=shear_rheology,
        )
        bulk_breathing = physics.bulk_motion(t_slow)
        rc *= physics.echo_gain(z0, fc)

    # Randomize clinical variability (attenuation, shear freq, breathing drift)
    param.attenuation = 0.0 if physiological else rng.uniform(0.5, 0.85)
    bandlimited_echo = BandlimitedEcho(param) if rf_backend == "bandlimited" else None
    f_shear = drive_hz
    amp_peak = rng.uniform(20e-6, 40e-6)        # 20-40 micrometers peak displacement
    alpha_visc = rng.uniform(15.0, 35.0)        # Viscoelastic wave decay with depth
    f_breath = rng.uniform(0.2, 0.4)            # Slow respiratory drift
    if "motion" in artifacts:
        motion_amplitude = rng.uniform(60e-6, 400e-6)
        slip_time = rng.uniform(0.01, 0.04)
        bulk_motion = motion_amplitude * (
            np.sin(2 * np.pi * rng.uniform(17, 38) * t_slow)
            + 0.5 * np.tanh((t_slow - slip_time) / 0.001)
        )
    else:
        bulk_motion = np.zeros_like(t_slow)
    if "probe-vibration" in artifacts:
        vibration_time = t_slow - rng.uniform(0.003, 0.018)
        vibration_phase = 2 * np.pi * f_shear * vibration_time
        envelope = np.where(vibration_time >= 0, np.exp(-35 * np.maximum(vibration_time, 0)), 0)
        bulk_motion += rng.uniform(15e-6, 120e-6) * np.sin(vibration_phase) * envelope

    rf_lines = []

    for index, (t, perturbation) in enumerate(zip(t_slow, bulk_motion)):
        if physiological:
            u_shear, u_breath = wave[:, index], bulk_breathing[index]
        else:
            tau = t - arrival_s
            shear_phase = 2.0 * np.pi * f_shear * tau
            pulse_env = np.where((tau >= 0) & (tau <= 1 / f_shear), 0.5 * (1 - np.cos(shear_phase)), 0.0)
            u_shear = amp_peak * np.exp(-alpha_visc * (z0 - ROI_START_M)) * np.sin(shear_phase) * pulse_env
            u_breath = 150e-6 * np.sin(2 * np.pi * f_breath * t)

        # Update axial coordinates
        z_t = z0 + excitation_on * motion_scale * u_shear + u_breath + perturbation
        x_t, y_t = x0, y0
        if flow is not None:
            x_t, y_t = x0 + flow[:, 0] * t, y0 + flow[:, 1] * t
            z_t += flow[:, 2] * t
        if physiological:
            z_t = np.maximum(0.0005, physics.acoustic_depth(z_t, c))
        x_t = x_t - lateral_probe_offset_m

        # Simulate single-line RF echo via PyMUST
        if bandlimited_echo is None:
            rf, _ = pymust.simus(x_t, y_t, z_t, rc, np.array([[0.0]]), param)
        else:
            rf = bandlimited_echo.line(x_t, y_t, z_t, rc)
        rf_lines.append(np.nan_to_num(rf.squeeze(), nan=0.0, posinf=0.0, neginf=0.0))

    # Pad/trim to uniform fast-time length and stack into (Depth_Samples, Slow_Time_Pulses)
    max_len = max(len(line) for line in rf_lines)
    rf_matrix = np.zeros((max_len, n_pulses), dtype=np.float32)
    for idx, line in enumerate(rf_lines):
        rf_matrix[:len(line), idx] = line

    # Attenuate a band before adding noise to simulate weak or missing echoes.
    depth_m = np.arange(max_len) * param.c / (2 * param.fs)
    if physiological:
        liver_rows = (depth_m >= max(ROI_START_M, physics.acoustic_depth(start_m, c) + 0.004)) & (depth_m <= ROI_END_M)
        gain = physics.echo_gain(max(start_m + 0.008, 0.045), fc)
        reference_ratio = np.clip(0.04 / gain, 0.25, 5)
        noise_reference = np.std(rf_matrix[liver_rows]) * reference_ratio if liver_rows.any() else np.std(rf_matrix)
    else:
        noise_reference = np.std(rf_matrix)
    noise_std = noise_reference * (10 ** (-snr_db / 20.0))
    if weak_echo_band or "dropout" in artifacts:
        band_start = rng.uniform(0.025, 0.057)
        band_width = rng.uniform(0.003, 0.015)
        band = (depth_m >= band_start) & (depth_m <= band_start + band_width)
        rf_matrix[band] *= rng.uniform(0, 0.12)
    if "shadow" in artifacts:
        shadow_start = rng.uniform(0.030, 0.058)
        rf_matrix[depth_m >= shadow_start] *= rng.uniform(0.0, 0.025)
    if "attenuation" in artifacts:
        loss_db_cm = rng.uniform(4.0, 12.0)
        rf_matrix *= 10 ** (-loss_db_cm * np.maximum(depth_m - ROI_START_M, 0)[:, None] * 5)
    if "poor-contact" in artifacts:
        rf_matrix *= rng.uniform(0.015, 0.2)
        start = rng.integers(0, max(1, n_pulses // 2))
        rf_matrix[:, start:start + n_pulses // 3] *= rng.uniform(0.0, 0.1)
    if "reverberation" in artifacts:
        lag = max(1, round(rng.uniform(0.003, 0.012) * 2 * param.fs / param.c))
        if lag < max_len:
            rf_matrix[lag:] += rng.uniform(0.35, 0.9) * rf_matrix[:-lag]
    rf_matrix += rng.normal(0.0, noise_std, rf_matrix.shape).astype(np.float32)
    if "clipping" in artifacts:
        limit = np.quantile(np.abs(rf_matrix), rng.uniform(0.65, 0.93))
        np.clip(rf_matrix, -limit, limit, out=rf_matrix)

    if metadata is not None:
        metadata.update({"simulation_model": simulation_model, "duration_s": duration_s,
                         "artifacts": sorted(artifacts), "tissue_model": tissue_model, "snr_db": snr_db,
                         "excitation_on": excitation_on, "rf_backend": rf_backend, "drive_hz": drive_hz,
                         "lateral_probe_offset_m": lateral_probe_offset_m})
        if physiological:
            metadata["physics"] = asdict(physics)
            metadata["shear_rheology"] = shear_rheology
            if fat_acoustic_effect is not None:
                metadata["fat_acoustic_effect"] = fat_acoustic_effect
    return rf_matrix, reference_speed, param.fs, prf

def rf_to_displacement_map(rf_matrix, fs, prf, fc=PROBE_CENTER_HZ, c=1540.0):
    """Return the normalized axial velocity map used by existing callers."""
    velocity_map, _ = rf_to_motion(rf_matrix, fs, prf, fc, c)
    return velocity_map


def rf_to_motion(rf_matrix, fs, prf, fc=PROBE_CENTER_HZ, c=1540.0):
    motion, depth, _, _ = rf_motion_and_quality(rf_matrix, fs, prf, fc, c)
    return motion, depth


def rf_motion_and_quality(rf_matrix, fs, prf, fc, c, *, tracking_window_m=0, exclude_depth_mm=(), tracking_lag=1):
    maps, depth, quality, usable = rf_motion_maps(rf_matrix, fs, prf, fc, c, (tracking_window_m,),
                                                 exclude_depth_mm=exclude_depth_mm, tracking_lag=tracking_lag)
    return maps[tracking_window_m], depth, quality, usable


def rf_motion_maps(rf_matrix, fs, prf, fc, c, tracking_windows_m, *, exclude_depth_mm=(), tracking_lag=1):
    """
    Physics-preserving transform: converts raw RF A-lines into a 2D Space-Time
    tissue velocity/displacement map (Depth x Slow-Time) ready for ML.
    """
    rf_matrix = np.asarray(rf_matrix)
    if rf_matrix.ndim != 2 or rf_matrix.shape[0] < 28 or rf_matrix.shape[1] < 14:
        raise ValueError("Expected a fast-time by pulse RF matrix with at least 28 samples and 14 pulses.")
    if tracking_lag not in (1, 2) or rf_matrix.shape[1] - tracking_lag < 13:
        raise ValueError("The pulse separation requires at least 13 motion samples.")
    if not np.all(np.isfinite([fs, prf, fc, c])) or min(fs, fc, c) <= 0 or prf <= 2 * SHEAR_FREQUENCY_HZ:
        raise ValueError("Invalid RF sampling rate, pulse rate, center frequency, or sound speed.")
    # Keep the original fractional bandwidth centered on the configured probe.
    nyq = 0.5 * fs
    low_hz, high_hz = fc * np.array([2.0, 5.0]) / 3.5
    if high_hz >= nyq:
        raise ValueError(
            f"The {fc:g} Hz probe needs an RF sampling rate above {2 * high_hz:g} samples/s "
            f"for this filter. The capture reports {fs:g} samples/s."
        )
    b, a = butter(4, [low_hz / nyq, high_hz / nyq], btype='band')
    finite_rf = np.nan_to_num(rf_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    rf_filt = filtfilt(b, a, finite_rf, axis=0)

    # 2. Analytic signal (IQ) via Hilbert transform -> phase-shift velocity estimation
    iq = hilbert(rf_filt, axis=0)

    # Kasai 1D autocorrelation across consecutive pulses.
    adjacent_rf = iq[:, 1:] * np.conj(iq[:, :-1])
    tracking_rf = adjacent_rf if tracking_lag == 1 else iq[:, tracking_lag:] * np.conj(iq[:, :-tracking_lag])

    # 3. High-pass clutter filter (>15 Hz) along slow-time to remove breathing drift
    nyq_slow = 0.5 * prf
    b_hp, a_hp = butter(3, 15.0 / nyq_slow, btype='high')

    # 4. Crop to liver ROI (25 mm to 65 mm) and Z-score normalize
    depth_axis = (np.arange(rf_matrix.shape[0]) / fs) * (c / 2.0) * 1000.0  # in mm
    roi = np.flatnonzero((depth_axis >= ROI_START_M * 1000) & (depth_axis <= ROI_END_M * 1000))
    bins = roi[::10]
    roi_depth_m = depth_axis[bins] / 1000
    if roi_depth_m.size < 4:
        raise ValueError("RF acquisition does not cover enough of the 25–65 mm depth window.")
    maps = {}
    wrapped = np.zeros(len(bins), dtype=bool)
    for tracking_window_m in tracking_windows_m:
        if tracking_window_m:
            window_samples = max(1, round(tracking_window_m * 2 * fs / c))
            tracked = uniform_filter1d(tracking_rf, window_samples, axis=0)[bins]
        else:
            tracked = tracking_rf[bins]
        phase_shift = np.angle(tracked)
        if tracking_lag > 1:
            wrapped |= (np.abs(phase_shift) >= 0.75 * np.pi).mean(axis=1) > 0.05
        velocity_map = (c / (4 * np.pi * fc)) * prf / tracking_lag * phase_shift
        roi_map = filtfilt(b_hp, a_hp, velocity_map, axis=1)
        roi_map = (roi_map - np.mean(roi_map)) / (np.std(roi_map) + 1e-8)
        maps[tracking_window_m] = np.nan_to_num(roi_map, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Measure the RF before velocity normalization erases its amplitude.
    # Average over a short depth window so individual speckle minima do not dominate.
    window = max(3, round(0.00075 * 2 * fs / c))
    power = np.abs(iq[roi])**2
    echo_power = uniform_filter1d(np.median(power, axis=1), window)[::10]
    eligible = depth_mask(roi_depth_m, exclude_depth_mm)
    reference_power = echo_power[eligible] if np.any(eligible) else echo_power
    echo_reference = max(np.percentile(reference_power, 80), np.finfo(float).tiny)
    relative_echo_db = 10 * np.log10(np.maximum(echo_power / echo_reference, 1e-12))
    adjacent = adjacent_rf[roi]
    cross = uniform_filter1d(adjacent.mean(axis=1), window)[::10]
    pair_power = uniform_filter1d(np.abs(adjacent).mean(axis=1), window)[::10]
    pulse_coherence = np.clip(np.abs(cross) / np.maximum(pair_power, np.finfo(float).tiny), 0, 1)

    # ADC rails produce flat-topped peaks. Count repeated extrema, excluding
    # zeros so a missing echo is handled by the echo/coherence checks.
    raw_roi = finite_rf[roi]
    rails = ((raw_roi == finite_rf.max()) | (raw_roi == finite_rf.min())) & (raw_roi != 0)
    flat = np.zeros_like(rails)
    flat[1:] = rails[1:] & rails[:-1] & (raw_roi[1:] == raw_roi[:-1])
    flat[:-1] |= flat[1:]
    clipped_fraction = uniform_filter1d(flat.mean(axis=1), window)[::10]
    quality = np.column_stack((relative_echo_db, pulse_coherence))
    usable = (relative_echo_db >= -20) & (pulse_coherence >= 0.55) & (clipped_fraction <= 0.03) & ~wrapped
    return maps, roi_depth_m, quality, usable


def depth_mask(depth_m, excluded_intervals_mm):
    depth_mm = depth_m * 1000
    eligible = np.ones(len(depth_mm), dtype=bool)
    for start, end in excluded_intervals_mm:
        if not np.all(np.isfinite([start, end])) or not 0 <= start < end:
            raise ValueError("Each excluded depth range must have a nonnegative start below its end.")
        eligible &= (depth_mm < start) | (depth_mm > end)
    return eligible

@dataclass
class PhaseRows:
    depth_m: np.ndarray
    phase: np.ndarray
    amplitude: np.ndarray
    features: np.ndarray
    reference_phase: np.ndarray
    waveforms: np.ndarray
    prf: float


@dataclass
class StiffnessResult:
    status: str
    stiffness_kpa: float | None = None
    shear_speed_m_s: float | None = None
    raw_shear_speed_m_s: float | None = None
    phase_error_rad: float | None = None
    depth_span_mm: float | None = None
    reason: str | None = None
    waveform_coherence: float | None = None
    phase_speed_m_s: float | None = None
    spectral_coherence: float | None = None
    spectral_margin: float | None = None
    spectral_frequencies: int | None = None
    spectral_consensus_used: bool | None = None


def prepare_phase_rows(velocity_map, depth_m, prf, *, rf_quality=None, usable=None):
    """Fit a 50 Hz wave at each depth and measure phase and signal quality."""
    time = np.arange(velocity_map.shape[1]) / prf
    design = np.column_stack((np.cos(OMEGA * time), np.sin(OMEGA * time), np.ones_like(time)))
    coefficients = np.linalg.lstsq(design, velocity_map.T, rcond=None)[0]
    amplitude = np.hypot(coefficients[0], coefficients[1])
    phase = np.arctan2(coefficients[1], coefficients[0])
    residual_power = np.mean((velocity_map.T - design @ coefficients)**2, axis=0)
    power = np.var(velocity_map, axis=1)
    coherence = np.clip(1 - residual_power / np.maximum(power, 1e-12), 0, 1)
    viable = (amplitude > 1e-6) & (coherence >= 0.08)
    if usable is not None:
        viable &= usable
        tracked = np.flatnonzero(viable)
        if tracked.size >= 12:
            gaps = np.flatnonzero(np.diff(depth_m[tracked]) > 0.016) + 1
            if gaps.size:
                # Fit the longest supported depth segment without bridging a wide hole.
                segments = np.split(tracked, gaps)
                segment = max(segments, key=lambda indices: np.ptp(depth_m[indices]))
                viable[:] = False
                viable[segment] = True
    if np.count_nonzero(viable) < 12:
        return None

    depth, phase, amplitude, coherence = (v[viable] for v in (depth_m, phase, amplitude, coherence))
    if np.ptp(depth) < 0.015:
        return None

    # Fit phase on the circle first. A missing/noisy depth band can otherwise
    # introduce a 2π jump and shift every subsequent row during unwrapping.
    slopes = OMEGA / np.linspace(0.5, 6.0, 250)
    slopes = np.concatenate((-slopes, slopes))
    phase_rotation = np.exp(1j * (phase[None, :] - slopes[:, None] * depth))
    strength = phase_rotation @ coherence
    best = int(np.argmax(np.abs(strength)))
    reference_phase = slopes[best] * depth + np.angle(strength[best])
    deviation = np.abs(np.angle(np.exp(1j * (phase - reference_phase))))
    relative_amplitude = np.log(np.maximum(amplitude / np.median(amplitude), 1e-6))
    features = np.column_stack((coherence, relative_amplitude, deviation))
    if rf_quality is not None:
        features = np.column_stack((features, rf_quality[viable]))
    waveforms = velocity_map[viable].astype(np.float64)
    waveforms -= waveforms.mean(axis=1, keepdims=True)
    waveforms /= np.maximum(np.linalg.norm(waveforms, axis=1, keepdims=True), 1e-12)
    return PhaseRows(depth, phase, amplitude, features, reference_phase, waveforms, prf)


def weighted_line(depth, phase, weights):
    x = depth - np.average(depth, weights=weights)
    y = phase - np.average(phase, weights=weights)
    slope = np.sum(weights * x * y) / np.sum(weights * x**2)
    return slope, y - slope * x


def fit_phase(rows, method, model=None):
    if method == "baseline":
        keep = rows.amplitude >= np.percentile(rows.amplitude, 20)
        depth, phase = rows.depth_m[keep], np.unwrap(rows.phase)[keep]
        weights = np.ones_like(depth)
    else:
        depth = rows.depth_m
        phase = rows.reference_phase + np.angle(np.exp(1j * (rows.phase - rows.reference_phase)))
        weights = np.ones_like(depth)
        if method == "robust":
            for _ in range(5):
                _, residual = weighted_line(depth, phase, weights)
                weights = np.minimum(1.0, 0.4 / np.maximum(np.abs(residual), 1e-12))
        else:
            count = len(model["mean"])
            features = (rows.features[:, :count] - model["mean"]) / model["scale"]
            weights = 0.02 + 0.96 * expit(features @ model["coefficients"])
    slope, residual = weighted_line(depth, phase, weights)
    speed = OMEGA / abs(slope) if abs(slope) > 1e-8 else np.inf
    return speed, residual, depth, weights


def fit_waveform(rows, initial_weights):
    """Align full motion traces and refine the travel time per metre."""
    traces = rows.waveforms
    time_index = np.arange(traces.shape[1])
    distance = rows.depth_m - rows.depth_m[0]
    # Keep enough samples in common to contain a 50 Hz cycle.
    max_slowness = min(1 / 0.5, (len(time_index) - 1 - rows.prf / SHEAR_FREQUENCY_HZ)
                       / (rows.prf * distance[-1]))
    min_slowness = 1 / 6.0
    if max_slowness <= min_slowness:
        return None

    def align(slowness):
        index = time_index[None, :] + (rows.prf * slowness * distance)[:, None]
        before = np.minimum(index.astype(int), len(time_index) - 2)
        fraction = np.clip(index - before, 0, 1)
        lower = np.take_along_axis(traces, before, axis=1)
        upper = np.take_along_axis(traces, before + 1, axis=1)
        return np.where(index <= time_index[-1], lower + fraction * (upper - lower), 0)

    def score(slowness, weights):
        # Keep the pre-shift normalization so missing samples contribute
        # zero instead of amplifying the truncated traces.
        coherent_trace = np.average(align(slowness), axis=0, weights=weights)
        return float(np.dot(coherent_trace, coherent_trace))

    grid = np.linspace(min_slowness, max_slowness, 120)

    def search(weights):
        scores = np.array([score(value, weights) for value in grid])
        peak = int(np.argmax(scores))
        bounds = (grid[max(0, peak - 1)], grid[min(len(grid) - 1, peak + 1)])
        result = minimize_scalar(lambda value: -score(value, weights), bounds=bounds, method="bounded")
        return float(result.x), float(-result.fun)

    slowness, _ = search(initial_weights)
    aligned = align(slowness)
    # Compare each row to a template made from the other rows so it cannot
    # boost its own reliability score.
    template_sum = (initial_weights[:, None] * aligned).sum(axis=0)
    other_rows = template_sum - initial_weights[:, None] * aligned
    norm = np.linalg.norm(aligned, axis=1) * np.linalg.norm(other_rows, axis=1)
    agreement = (aligned * other_rows).sum(axis=1) / np.maximum(norm, 1e-12)
    weights = initial_weights * np.clip(agreement, 0.05, 1.0)
    slowness, coherence = search(weights)
    if slowness <= grid[1] or slowness >= grid[-2]:
        return None
    return 1 / slowness, coherence, weights


def estimate_from_rows(rows, method, model=None, *, speed_scale=1.0, speed_offset=0.0):
    """Apply the fit, provisional quality checks, and optional phantom calibration."""
    if rows is None:
        return StiffnessResult("retake", reason="Too little trackable echo across depth. Check contact and probe position, then retake.")
    phase_method = {"waveform": "robust", "waveform-ml": "ml"}.get(method, method)
    raw_speed, residual, depth, weights = fit_phase(rows, phase_method, model)
    error = float(np.sqrt(np.average(residual**2, weights=weights)))
    coherence, phase_speed = None, None
    if method in ("waveform", "waveform-ml"):
        fit = fit_waveform(rows, weights)
        if fit is None:
            return StiffnessResult("retake", reason="No supported waveform alignment within the speed search range.")
        phase_speed = float(raw_speed)
        raw_speed, coherence, weights = fit
        if coherence < 0.25 or abs(phase_speed - raw_speed) > 0.25 * raw_speed:
            return StiffnessResult(
                "retake", phase_error_rad=error, waveform_coherence=coherence,
                phase_speed_m_s=phase_speed if np.isfinite(phase_speed) else None,
                reason="Weak waveform agreement or disagreement with the phase-speed check.",
            )
    effective_rows = np.sum(weights)**2 / np.sum(weights**2)
    # Quantiles by weight detect cases where nearly all leverage is concentrated
    # in a short band even though the scan nominally covers a wider interval.
    positions = (np.cumsum(weights) - 0.5 * weights) / np.sum(weights)
    span_mm = float(np.diff(np.interp([0.1, 0.9], positions, depth))[0] * 1000)
    speed = raw_speed * speed_scale + speed_offset
    if effective_rows < 12 or span_mm < 12 or error > 0.8 or not 0.5 <= speed <= 6.0:
        return StiffnessResult(
            "retake", phase_error_rad=error, depth_span_mm=span_mm,
            reason="Insufficient depth coverage or an inconsistent phase fit.",
            waveform_coherence=coherence, phase_speed_m_s=phase_speed,
        )
    return StiffnessResult(
        "estimated", float(speed_to_kpa(speed)), float(speed), float(raw_speed), error, span_mm,
        waveform_coherence=coherence, phase_speed_m_s=phase_speed,
    )


def train_depth_weights(scans):
    """Learn row weights by minimizing scan-level error against known simulated speed."""
    usable = [(rows, speed) for rows, speed in scans if rows is not None]
    if len(usable) < 8:
        raise ValueError(f"Only {len(usable)} of {len(scans)} training scans passed the depth checks. "
                         "Training needs at least eight. Try increasing --samples.")
    features = np.vstack([rows.features for rows, _ in usable])
    model = {
        "mean": features.mean(axis=0),
        "scale": np.maximum(features.std(axis=0), 1e-6),
        "frequency_hz": SHEAR_FREQUENCY_HZ,
        "version": 2 if features.shape[1] == 5 else 1,
    }

    def loss(coefficients):
        model["coefficients"] = coefficients
        errors = []
        for rows, true_speed in usable:
            speed, _, _, _ = fit_phase(rows, "ml", model)
            # Bound the optimization residual for near-zero slopes. Inference
            # independently rejects speeds outside the supported search range.
            errors.append(np.log(np.clip(speed, 0.1, 20) / true_speed))
        return np.r_[errors, 0.12 * coefficients]

    lower = np.full(features.shape[1], -np.inf)
    if model["version"] == 2:
        # Stronger echoes and more coherent pulses cannot directly lower a row's weight.
        lower[3:] = 0.0
    initial = np.maximum(np.zeros(features.shape[1]), lower + 0.1)
    fit = least_squares(loss, initial, bounds=(lower, np.inf),
                        loss="soft_l1", f_scale=0.1)
    if not fit.success:
        raise RuntimeError(f"Depth-weight training failed: {fit.message}")
    model["coefficients"] = fit.x
    return model


def simulate_training_scans(samples, seed, scatterers, *, fs, prf, fc, c, tissue_model,
                            simulation_model="physiological", rf_backend="pymust"):
    rng = np.random.default_rng(seed)
    artifacts = []
    while len(artifacts) < samples:
        artifacts.extend(rng.permutation(SCAN_ARTIFACTS))
    for index, artifact in enumerate(artifacts[:samples]):
        stiffness = rng.uniform(3.5, 25.0) if simulation_model == "legacy" else np.exp(rng.uniform(np.log(3), np.log(40)))
        scan_tissue = rng.choice(TISSUE_MODELS) if tissue_model == "mixed" else tissue_model
        extras = ()
        if simulation_model == "physiological" and artifact != "clean" and index % 3 == 2:
            extras = (rng.choice([other for other in SCAN_ARTIFACTS if other not in ("clean", artifact)]),)
        rf, true_speed, rf_fs, rf_prf = simulate_vcte_scan(
            stiffness, prf=prf, fs=fs, fc=fc, c=c,
            n_scatterers=scatterers, seed=int(rng.integers(2**32)),
            snr_db=rng.uniform(12, 38), tissue_model=scan_tissue, artifact=artifact,
            extra_artifacts=extras, simulation_model=simulation_model, rf_backend=rf_backend,
        )
        motion, depth, quality, usable = rf_motion_and_quality(rf, rf_fs, rf_prf, fc, c)
        case = "+".join((artifact, *extras))
        yield prepare_phase_rows(motion, depth, rf_prf, rf_quality=quality, usable=usable), true_speed, case


def train_and_evaluate_ml(samples=48, *, scatterers=400, model_path=MODEL_PATH, seed=2026,
                          tolerance_kpa=2.0, fs=RF_SAMPLE_RATE_HZ, prf=SIMULATED_EFFECTIVE_PRF_HZ,
                          fc=PROBE_CENTER_HZ, c=1540.0, tissue_model="mixed", simulation_model="physiological",
                          rf_backend="pymust"):
    """Benchmark each estimator on the same held-out RF simulations."""
    if samples < 12 or scatterers < 1 or not np.isfinite(tolerance_kpa) or tolerance_kpa <= 0:
        raise ValueError("Use at least 12 scans, positive scatterer count, and a positive error tolerance.")
    train_count = int(0.75 * samples)
    scans = []
    for count, split_seed in ((train_count, seed), (samples - train_count, seed + 1)):
        acquisitions = simulate_training_scans(
            count, split_seed, scatterers, fs=fs, prf=prf, fc=fc, c=c, tissue_model=tissue_model,
            simulation_model=simulation_model, rf_backend=rf_backend,
        )
        for scan in acquisitions:
            scans.append(scan)
            if len(scans) % 10 == 0 or len(scans) == samples:
                print(f"Simulated {len(scans)}/{samples} RF scans", flush=True)
    model = train_depth_weights([(rows, speed) for rows, speed, _ in scans[:train_count]])
    model["simulation_settings"] = {
        "fs": fs, "prf": prf, "fc": fc, "c": c, "tissue_model": tissue_model, "artifacts": SCAN_ARTIFACTS,
        "simulation_model": simulation_model, "rf_backend": rf_backend,
    }
    held_out = scans[train_count:]
    print(f"Held-out simulation results. Error tolerance: {tolerance_kpa:g} kPa.")
    for method in SCAN_METHODS:
        errors = []
        by_artifact = {}
        for rows, true_speed, artifact in held_out:
            result = estimate_from_rows(rows, method, model)
            error = None if result.stiffness_kpa is None else abs(result.stiffness_kpa - speed_to_kpa(true_speed))
            by_artifact.setdefault(artifact, []).append(error)
            if error is not None:
                errors.append(error)
        within = sum(error <= tolerance_kpa for error in errors)
        mae = f"{np.mean(errors):.2f} kPa" if errors else "unavailable"
        print(f"{method:8s}  within tolerance: {within}/{len(held_out)}  "
              f"retakes: {len(held_out) - len(errors)}  MAE of reported readings: {mae}")
        if method in ("waveform", "waveform-ml"):
            for artifact, outcomes in sorted(by_artifact.items()):
                valid = [value for value in outcomes if value is not None]
                within = sum(value <= tolerance_kpa for value in valid)
                print(f"  {artifact:14s}  within tolerance: {within}/{len(outcomes)}  "
                      f"retakes: {len(outcomes) - len(valid)}")
    path = Path(model_path)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as output:
        temporary_path = Path(output.name)
    try:
        joblib.dump(model, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Saved {model_path}")
    return model


def predict_stiffness(rf_matrix, fs, prf, model_bundle_path=MODEL_PATH, *,
                      method="waveform-ml", fc=PROBE_CENTER_HZ, c=1540.0, speed_scale=1.0, speed_offset=0.0,
                      exclude_depth_mm=(), pulse_time_s=None, quality_report=None, drive_hz=SHEAR_FREQUENCY_HZ):
    """Estimate stiffness from RF echoes, with optional calibration in m/s."""
    if method not in MEASUREMENT_METHODS:
        raise ValueError(f"Unknown estimation method: {method}")
    if not np.all(np.isfinite([speed_scale, speed_offset])) or speed_scale <= 0:
        raise ValueError("Speed calibration requires a positive scale and a finite offset.")
    if not np.isfinite(drive_hz) or drive_hz <= 15 or drive_hz >= prf / 2:
        raise ValueError("The drive frequency must exceed the motion filter cutoff and be below the line-rate Nyquist limit.")
    if method in (*SCAN_METHODS, "hybrid") and drive_hz != SHEAR_FREQUENCY_HZ:
        raise ValueError("For a drive frequency other than 50 Hz, choose a spectral method.")
    exclude_depth_mm = tuple(tuple(interval) for interval in exclude_depth_mm)
    if quality_report is not None:
        quality_report["method"] = method
        quality_report["capture_shape"] = list(np.shape(rf_matrix))
        quality_report["timestamps_checked"] = pulse_time_s is not None
        quality_report["drive_hz"] = drive_hz
        quality_report["speed_scale"] = speed_scale
        quality_report["speed_offset_m_s"] = speed_offset
        quality_report["excluded_depths_mm"] = sorted(exclude_depth_mm)
    rf_matrix = np.asarray(rf_matrix)
    if rf_matrix.ndim != 2 or rf_matrix.dtype.kind not in "iuf":
        raise ValueError("Expected a two-dimensional real numeric RF matrix.")
    if not np.all(np.isfinite(rf_matrix)):
        return StiffnessResult("retake", reason="RF capture contains missing or non-finite samples.")
    if pulse_time_s is not None:
        times = np.asarray(pulse_time_s, dtype=float)
        if np.ndim(rf_matrix) != 2 or times.shape != (np.shape(rf_matrix)[1],):
            raise ValueError("pulse_time_s must provide one timestamp per RF line.")
        if not np.all(np.isfinite(times)) or not np.isfinite(prf) or prf <= 0:
            raise ValueError("Pulse timestamps and the stated effective line rate must be finite and valid.")
        # The motion filters and phase fit require a regular slow-time grid.
        if np.any(np.abs(np.diff(times) * prf - 1) > 0.05):
            return StiffnessResult("retake", reason="Pulse spacing is uneven or disagrees with the stated line rate.")
    model = None
    if method in ("ml", "waveform-ml"):
        model = load_depth_weights(model_bundle_path, quality_report=quality_report)
    tracking_window_m = tracking_window_for(method)
    tracking_lag = 2 if method == "spectral-multilag" else 1
    windows = (0, tracking_window_m) if method == "hybrid" else (tracking_window_m,)
    maps, depth, quality, usable = rf_motion_maps(
        rf_matrix, fs, prf, fc, c, windows, exclude_depth_mm=exclude_depth_mm, tracking_lag=tracking_lag,
    )
    if quality_report is not None:
        quality_report.update({
            "rf_sample_rate_hz": fs, "line_rate_hz": prf, "probe_center_hz": fc, "sound_speed_m_s": c,
            "tracking_pulse_separation": tracking_lag,
            "depth_mm": (depth * 1000).tolist(),
            "relative_echo_db": quality[:, 0].tolist(),
            "pulse_coherence": quality[:, 1].tolist(),
            "passed_raw_quality_checks": usable.tolist(),
        })
    if exclude_depth_mm:
        usable &= depth_mask(depth, exclude_depth_mm)
    if quality_report is not None:
        quality_report["eligible_after_depth_exclusions"] = usable.tolist()
    estimate_method = "spectral-consensus" if method == "hybrid" else method
    result = estimate_from_motion(maps[tracking_window_m], depth, quality, usable, prf, estimate_method, model,
                                  speed_scale=speed_scale, speed_offset=speed_offset, drive_hz=drive_hz)
    if method == "hybrid" and result.status == "estimated" and result.spectral_consensus_used:
        waveform = estimate_from_motion(maps[0], depth, quality, usable, prf, "waveform-ml",
                                        load_depth_weights(model_bundle_path, quality_report=quality_report), speed_scale=speed_scale,
                                        speed_offset=speed_offset)
        return confirm_hybrid(result, waveform)
    return result


def load_depth_weights(path, *, quality_report=None):
    try:
        if quality_report is None:
            model = joblib.load(path)
        else:
            payload = Path(path).read_bytes()
            model = joblib.load(BytesIO(payload))
    except (EOFError, UnpicklingError) as error:
        raise ValueError("The depth-weight model file is incomplete or invalid.") from error
    if not isinstance(model, dict) or model.get("version") not in (1, 2) or model.get("frequency_hz") != SHEAR_FREQUENCY_HZ:
        raise ValueError("Train a compatible depth-weight model using the train command.")
    expected = 3 if model["version"] == 1 else 5
    for field in ("mean", "scale", "coefficients"):
        values = np.asarray(model.get(field))
        if values.shape != (expected,) or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError(f"Invalid {field} in the depth-weight model.")
        model[field] = values
    if (model["scale"] <= 0).any():
        raise ValueError("Depth-weight model scales must be positive.")
    if quality_report is not None:
        quality_report["depth_weights_sha256"] = hashlib.sha256(payload).hexdigest()
    return model


def tracking_window_for(method):
    return 0.00065 if method in ("spectral", "spectral-consensus", "spectral-multilag", "hybrid") else 0


def confirm_hybrid(candidate, waveform):
    """Use learned waveform weights as a second check for marginal spectral fits."""
    if waveform.raw_shear_speed_m_s is not None:
        ratio = candidate.raw_shear_speed_m_s / waveform.raw_shear_speed_m_s
        if 1 / 1.1 <= ratio <= 1.1:
            return candidate
    return replace(candidate, status="retake", stiffness_kpa=None, shear_speed_m_s=None, raw_shear_speed_m_s=None,
                   reason="Marginal spectral evidence did not agree with the learned waveform estimate.")


def estimate_from_motion(motion, depth, quality, usable, prf, method, model=None, *, speed_scale=1.0,
                         speed_offset=0.0, drive_hz=SHEAR_FREQUENCY_HZ):
    if method in SPECTRAL_METHODS:
        fit = fit_spectral(motion, depth, prf, quality, usable, drive_hz,
                           confirm_ambiguous=method in ("spectral-consensus", "spectral-multilag"))
        diagnostics = {
            "depth_span_mm": fit.span_mm, "spectral_coherence": fit.coherence,
            "spectral_margin": fit.margin, "spectral_frequencies": fit.frequencies,
            "spectral_consensus_used": fit.confirmed_by_subsets,
        }
        if fit.speed_m_s is None:
            return StiffnessResult("retake", reason=fit.reason, **diagnostics)
        speed = fit.speed_m_s * speed_scale + speed_offset
        if not 0.5 <= speed <= 6:
            return StiffnessResult("retake", reason="Calibrated speed falls outside the supported range.", **diagnostics)
        return StiffnessResult("estimated", float(speed_to_kpa(speed)), speed, fit.speed_m_s, **diagnostics)
    rows = prepare_phase_rows(motion, depth, prf, rf_quality=quality, usable=usable)
    return estimate_from_rows(rows, method, model, speed_scale=speed_scale, speed_offset=speed_offset)


def main():
    parser = argparse.ArgumentParser(description="Estimate 50 Hz shear-wave stiffness from RF echoes.")
    commands = parser.add_subparsers(dest="command")
    train = commands.add_parser("train", help="Train and compare fits on simulated RF acquisitions.")
    train.add_argument("--samples", type=int, default=48)
    train.add_argument("--scatterers", type=int, default=400)
    train.add_argument("--model", type=Path, default=MODEL_PATH)
    train.add_argument("--tolerance-kpa", type=float, default=2.0)
    train.add_argument("--fs", type=float, default=RF_SAMPLE_RATE_HZ, help="RF sampling rate in Hz.")
    train.add_argument("--prf", type=float, default=SIMULATED_EFFECTIVE_PRF_HZ, help="Effective line rate for simulation in Hz.")
    train.add_argument("--fc", type=float, default=PROBE_CENTER_HZ, help="Transducer center frequency in Hz.")
    train.add_argument("--sound-speed", type=float, default=1540.0, help="Longitudinal sound speed in m/s.")
    train.add_argument("--tissue-model", choices=("mixed", *TISSUE_MODELS), default="mixed")
    train.add_argument("--simulation-model", choices=SIMULATION_MODELS, default="physiological")
    train.add_argument("--rf-backend", choices=RF_BACKENDS, default="pymust")
    simulate = commands.add_parser("simulate", help="Save one synthetic raw RF capture and its reference.")
    simulate.add_argument("output", type=Path, help="Output NPZ file.")
    simulation_input = simulate.add_mutually_exclusive_group(required=True)
    simulation_input.add_argument("--stiffness-kpa", type=float, help="Nominal parenchyma stiffness.")
    simulation_input.add_argument("--portal-scenario", choices=tuple(PORTAL_SCENARIOS),
                                  help="Use published pre/post liver stiffness inputs for a research simulation.")
    simulation_input.add_argument("--liver-scenario", choices=tuple(LIVER_SCENARIOS),
                                  help="Use published stiffness from a liver condition or confounder.")
    simulate.add_argument("--portal-visit", choices=("before", "after"), help="Visit in the published scenario.")
    simulate.add_argument("--liver-visit", choices=("before", "after"), help="Visit in the liver condition scenario.")
    simulate.add_argument("--fat-acoustic-effect", type=float,
                          help="Set the liver attenuation and sound-speed stress factor from 0 to 1.")
    simulate.add_argument("--tissue-model", choices=TISSUE_MODELS, default="heterogeneous")
    simulate.add_argument("--scatterers", type=int, default=400)
    simulate.add_argument("--seed", type=int, default=2026)
    simulate.add_argument("--artifact", choices=SIMULATION_ARTIFACTS, default="clean")
    simulate.add_argument("--also-artifact", choices=SIMULATION_ARTIFACTS, action="append", default=[])
    simulate.add_argument("--simulation-model", choices=SIMULATION_MODELS, default="physiological")
    simulate.add_argument("--shear-rheology", choices=SHEAR_RHEOLOGIES, default="kelvin-voigt")
    simulate.add_argument("--rf-backend", choices=RF_BACKENDS, default="pymust")
    simulate.add_argument("--no-shear", action="store_true", help="Generate a negative-control capture without a shear wave.")
    simulate.add_argument("--duration-ms", type=float, help="Override the simulated capture duration.")
    simulate.add_argument("--drive-hz", type=float, default=SHEAR_FREQUENCY_HZ,
                          help="Mechanical excitation frequency. The material remains defined at 50 Hz.")
    simulate.add_argument("--ircad-case", type=Path, help="3D-IRCADb-01 case ZIP or its original MASKS_DICOM.zip.")
    measure = commands.add_parser("measure", help="Measure RF from a capture with known probe and timing settings.")
    measure.add_argument("scan", type=Path)
    measure.add_argument("--model", type=Path, default=MODEL_PATH)
    measure.add_argument("--method", choices=MEASUREMENT_METHODS, default="waveform-ml")
    measure.add_argument("--fc", type=float, help="Transducer center frequency in Hz. Overrides capture metadata.")
    measure.add_argument("--sound-speed", type=float, default=1540.0, help="Longitudinal sound speed in m/s.")
    measure.add_argument("--drive-hz", type=float, help="Mechanical excitation frequency. Overrides capture metadata.")
    measure.add_argument("--speed-scale", type=float, default=1.0, help="Phantom calibration multiplier.")
    measure.add_argument("--speed-offset", type=float, default=0.0, help="Phantom calibration offset in m/s.")
    measure.add_argument("--quality-report", type=Path, help="Write depth-by-depth quality features and gates to JSON.")
    measure.add_argument("--exclude-depth-mm", action="append", nargs=2, type=float, default=[],
                         metavar=("START", "END"), help="Skip a known vessel or artifact depth range. Repeatable.")
    trend = commands.add_parser("trend", help="Compare stiffness across visits in chronological order.")
    trend.add_argument("visits", nargs="+", type=Path, help="JSON results or quality reports from measure.")
    trend.add_argument("--repeatability-kpa", required=True, type=float,
                       help="Independently measured paired repeatability limit for this setup, in kPa.")
    portal = commands.add_parser("portal-research", aliases=["liver-research"],
                                 help="Show published clinical stiffness patterns for advanced liver disease and portal hypertension.")
    portal_input = portal.add_mutually_exclusive_group(required=True)
    portal_input.add_argument("--published-demo", action="store_true", help="Use public clinical reports.")
    portal_input.add_argument("--clinical-kpa", type=float, nargs="+", action="extend",
                              help="One or more kPa values from clinical transient elastography for one person.")
    from phantom_arrivals import add_arguments, run
    phantom_arrival_command = commands.add_parser(
        "phantom-arrivals", help="Fit an offset solenoid impulse from gelatin arrival times.",
    )
    add_arguments(phantom_arrival_command)
    args = parser.parse_args()
    if args.command == "phantom-arrivals":
        raise SystemExit(run(args, phantom_arrival_command))
    if args.command == "measure":
        quality_report = {} if args.quality_report else None
        if not is_zipfile(args.scan):
            measure.error("The capture must be a readable NPZ archive.")
        try:
            with np.load(args.scan, allow_pickle=False) as scan:
                required = {"rf_matrix", "fs", "prf"}
                if args.fc is None:
                    required.add("fc")
                missing = required.difference(scan.files)
                if missing:
                    measure.error(f"Missing capture fields: {', '.join(sorted(missing))}. For fc, you can also pass --fc.")
                fc = args.fc if args.fc is not None else float(scan["fc"].item())
                result = predict_stiffness(
                    scan["rf_matrix"], float(scan["fs"].item()), float(scan["prf"].item()),
                    args.model, method=args.method, fc=fc, c=args.sound_speed,
                    speed_scale=args.speed_scale, speed_offset=args.speed_offset,
                    exclude_depth_mm=args.exclude_depth_mm,
                    pulse_time_s=scan["pulse_time_s"] if "pulse_time_s" in scan.files else None,
                    quality_report=quality_report,
                    drive_hz=(args.drive_hz if args.drive_hz is not None else
                              float(scan["drive_hz"].item()) if "drive_hz" in scan.files else SHEAR_FREQUENCY_HZ),
                )
        except (BadZipFile, OSError, TypeError, ValueError) as error:
            measure.error(str(error))
        fields = asdict(result)
        if args.method in SCAN_METHODS:
            for name in ("spectral_coherence", "spectral_margin", "spectral_frequencies", "spectral_consensus_used"):
                fields.pop(name)
        if args.quality_report:
            quality_report["result"] = fields
            try:
                with args.quality_report.open("x", encoding="utf-8") as output:
                    json.dump(quality_report, output, indent=2, allow_nan=False)
                    output.write("\n")
            except OSError as error:
                measure.error(str(error))
        print(json.dumps(fields, indent=2, allow_nan=False))
    elif args.command == "trend":
        try:
            result = summarize_trend(args.visits, args.repeatability_kpa)
        except (OSError, ValueError) as error:
            trend.error(str(error))
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.command in ("portal-research", "liver-research"):
        from run_portal_hypertension_benchmark import clinical_readings_report, published_demo

        try:
            result = published_demo() if args.published_demo else clinical_readings_report(args.clinical_kpa)
        except ValueError as error:
            portal.error(str(error))
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.command == "train":
        try:
            train_and_evaluate_ml(args.samples, scatterers=args.scatterers,
                                  model_path=args.model, tolerance_kpa=args.tolerance_kpa,
                                  fs=args.fs, prf=args.prf, fc=args.fc, c=args.sound_speed,
                                  tissue_model=args.tissue_model, simulation_model=args.simulation_model,
                                  rf_backend=args.rf_backend)
        except (OSError, RuntimeError, ValueError) as error:
            train.error(str(error))
    elif args.command == "simulate":
        if bool(args.portal_scenario) != bool(args.portal_visit):
            simulate.error("Supply --portal-scenario and --portal-visit together.")
        if bool(args.liver_scenario) != bool(args.liver_visit):
            simulate.error("Supply --liver-scenario and --liver-visit together.")
        try:
            anatomy = load_ircad_anatomy(args.ircad_case) if args.ircad_case else None
            metadata = {}
            stiffness = args.stiffness_kpa
            if args.portal_scenario:
                stiffness, metadata["portal_scenario"] = portal_visit_settings(args.portal_scenario, args.portal_visit)
            elif args.liver_scenario:
                stiffness, metadata["liver_scenario"] = liver_visit_settings(args.liver_scenario, args.liver_visit)
            rf, speed, fs, prf = simulate_vcte_scan(
                stiffness, n_scatterers=args.scatterers, seed=args.seed,
                duration_s=None if args.duration_ms is None else args.duration_ms / 1000,
                tissue_model=args.tissue_model, anatomy=anatomy, artifact=args.artifact,
                extra_artifacts=args.also_artifact, simulation_model=args.simulation_model, metadata=metadata,
                shear_rheology=args.shear_rheology, rf_backend=args.rf_backend, excitation_on=not args.no_shear,
                drive_hz=args.drive_hz,
                fat_acoustic_effect=args.fat_acoustic_effect,
            )
        except (KeyError, OSError, ValueError) as error:
            simulate.error(str(error))
        np.savez_compressed(
            args.output, rf_matrix=rf, fs=fs, prf=prf, fc=PROBE_CENTER_HZ,
            tissue_model=args.tissue_model, nominal_kpa=stiffness,
            artifact=args.artifact,
            drive_hz=args.drive_hz,
            pulse_time_s=np.arange(rf.shape[1]) / prf,
            simulation_metadata=json.dumps(metadata, allow_nan=False),
            reference_speed_m_s=speed, reference_kpa=speed_to_kpa(speed),
            anatomy_source=f"3D-IRCADb-01 ({args.ircad_case.name})" if anatomy is not None else "procedural",
        )
        if args.no_shear:
            print("Saved a negative control without a shear wave. The reference describes the simulated material.")
        else:
            print(f"Effective axial reference: {speed:.3f} m/s ({speed_to_kpa(speed):.2f} kPa).")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
