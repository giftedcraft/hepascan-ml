import argparse
import json
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pymust
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares, minimize_scalar
from scipy.signal import butter, filtfilt, hilbert
from scipy.special import expit

SHEAR_FREQUENCY_HZ = 50.0
PROBE_CENTER_HZ = 5e6  # Nominal 5P6 center frequency
PROBE_APERTURE_M = 6e-3  # Approximate the straight 5P6 element
RF_SAMPLE_RATE_HZ = 60e6  # pic0rick capture header
SIMULATED_EFFECTIVE_PRF_HZ = 3000.0  # Bench timing target, not a measured burst rate
OMEGA = 2 * np.pi * SHEAR_FREQUENCY_HZ
DENSITY_KG_M3 = 1000.0
MODEL_PATH = Path(__file__).with_name("hosa_depth_weights.joblib")
SCAN_METHODS = ("baseline", "robust", "ml", "waveform", "waveform-ml")
TISSUE_MODELS = ("homogeneous", "heterogeneous")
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


def make_liver_profile(stiffness_kpa, rng, tissue_model):
    """Construct a depth-varying parenchyma profile and integrate slowness."""
    depth = np.linspace(ROI_START_M, ROI_END_M, 401)
    stiffness = np.full_like(depth, stiffness_kpa)
    speckle = np.ones_like(depth)
    if tissue_model == "heterogeneous":
        knots = np.linspace(ROI_START_M, ROI_END_M, 7)
        variation = np.interp(depth, knots, rng.normal(0, 0.18, knots.size))
        center = rng.uniform(0.032, 0.060)
        width = rng.uniform(0.002, 0.006)
        patch = rng.choice((-1, 1)) * rng.uniform(0.15, 0.45)
        variation += patch * np.exp(-0.5 * ((depth - center) / width)**2)
        stiffness *= np.clip(np.exp(variation), 0.55, 1.75)
        speckle = np.exp(np.interp(depth, knots, rng.uniform(-0.6, 0.6, knots.size)))
    local_speed = np.sqrt(stiffness * 1000 / (3 * DENSITY_KG_M3))
    travel = cumulative_trapezoid(1 / local_speed, depth, initial=0)
    return LiverProfile(depth, stiffness, travel, speckle)


def add_vessels(positions, reflectivity, rng):
    """Add weak lumen echoes, wall scatterers, and lumen motion for oblique vessels."""
    flow = np.zeros_like(positions)
    motion_scale = np.ones(len(positions))
    wall_positions, wall_reflectivity = [], []
    for _ in range(int(rng.integers(1, 3))):
        center = np.array([0, rng.uniform(-0.002, 0.002), rng.uniform(0.032, 0.058)])
        axis = np.array([1.0, rng.uniform(-0.3, 0.3), rng.uniform(-0.8, 0.8)])
        axis /= np.linalg.norm(axis)
        normal = np.cross(axis, [0, 0, 1])
        normal /= np.linalg.norm(normal)
        second_normal = np.cross(axis, normal)
        radius = rng.uniform(0.0008, 0.0025)
        relative = positions - center
        axial = relative @ axis
        radial = relative - axial[:, None] * axis
        lumen = (np.linalg.norm(radial, axis=1) < radius) & (flow[:, 0] == 0)
        reflectivity[lumen] *= 0.12
        motion_scale[lumen] = 0.25
        flow[lumen] = rng.uniform(0.005, 0.025) * rng.choice((-1, 1)) * axis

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
    """Import the liver and named vessels from an original 3D-IRCADb-01 case ZIP."""
    try:
        from pydicom import dcmread
    except ImportError as error:
        raise ValueError("Install pydicom to import IRCAD data: python -m pip install pydicom") from error

    with ZipFile(case_zip) as case:
        mask_zips = [name for name in case.namelist() if Path(name).name.lower() == "masks_dicom.zip"]
        if len(mask_zips) != 1:
            raise ValueError("Expected one case ZIP with a nested MASKS_DICOM.zip.")
        with ZipFile(BytesIO(case.read(mask_zips[0]))) as masks:
            series = {}
            for name in masks.namelist():
                parts = Path(name).parts
                if name.endswith("/") or len(parts) < 2:
                    continue
                series.setdefault(parts[-2].lower(), []).append(name)
            vessel_names = {"portalvein", "venoussystem", "hepaticvein"} & series.keys()
            if "liver" not in series or not vessel_names:
                raise ValueError("Case must contain a liver mask and a portal or hepatic vessel mask.")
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


def sample_anatomy(anatomy, rng, count):
    """Choose a vessel-bearing intraliver beam and sample tissue along it."""
    spacing = anatomy.spacing_mm
    vessel_voxels = np.flatnonzero(anatomy.vessels)
    choices = rng.choice(vessel_voxels, size=min(150, vessel_voxels.size), replace=False)
    grid = np.stack(np.meshgrid([-4.0, 0, 4.0], [-4.0, 0, 4.0], np.linspace(-20, 20, 21),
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
        points_mm = rng.uniform([-4, -4, -20], [4, 4, 20], size=(count, 3))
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
        points_mm[:, 2] += (ROI_START_M + ROI_END_M) * 500
        return points_mm / 1000, reflectivity, motion
    raise ValueError("No suitable vessel-bearing 40 mm scan window was found. Try a different seed or case.")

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

def simulate_vcte_scan(stiffness_kpa, prf=SIMULATED_EFFECTIVE_PRF_HZ, duration_s=0.06, n_scatterers=4000,
                       seed=None, *, snr_db=25.0, weak_echo_band=False,
                       fs=RF_SAMPLE_RATE_HZ, fc=PROBE_CENTER_HZ, c=1540.0,
                       tissue_model="homogeneous", anatomy=None):
    """
    Simulates a 1D VCTE acquisition (2D matrix: Fast-Time Depth x Slow-Time Pulse Index).
    stiffness_kpa: Nominal parenchyma stiffness in kPa.
    Returns the effective axial travel speed of the simulated parenchyma as its reference.
    """
    rng = np.random.default_rng(seed)
    param = configure_vcte_probe(fc, fs, c)

    if tissue_model not in TISSUE_MODELS or not np.isfinite(stiffness_kpa) or stiffness_kpa <= 0:
        raise ValueError("Use a supported tissue model and a positive nominal stiffness.")
    profile = make_liver_profile(stiffness_kpa, rng, tissue_model)

    # 2. Generate 3D liver parenchyma scatterers (25 mm to 65 mm depth window)
    x0 = rng.uniform(-4e-3, 4e-3, n_scatterers)
    y0 = rng.uniform(-4e-3, 4e-3, n_scatterers)
    z0 = rng.uniform(ROI_START_M, ROI_END_M, n_scatterers)
    rc = rng.normal(0.0, 1.0, n_scatterers)  # Gaussian speckle reflection coefficients
    flow = None
    motion_scale = 1.0
    if anatomy is not None:
        positions, rc, motion_scale = sample_anatomy(anatomy, rng, n_scatterers)
        x0, y0, z0 = positions.T
        rc *= np.interp(z0, profile.depth_m, profile.speckle_scale)
    elif tissue_model == "heterogeneous":
        rc *= np.interp(z0, profile.depth_m, profile.speckle_scale)
        positions, rc, flow, motion_scale = add_vessels(np.column_stack((x0, y0, z0)), rc, rng)
        x0, y0, z0 = positions.T
    arrival_s = np.interp(z0, profile.depth_m, profile.travel_s)

    # 3. Slow-time axis on the planned effective grid (3 kHz -> 180 lines over 60 ms)
    n_pulses = int(prf * duration_s)
    t_slow = np.arange(n_pulses) / prf

    # Randomize clinical variability (attenuation, shear freq, breathing drift)
    param.attenuation = rng.uniform(0.5, 0.85)  # dB/cm/MHz (healthy to fatty liver)
    f_shear = SHEAR_FREQUENCY_HZ             # Fixed-frequency mechanical vibrator
    amp_peak = rng.uniform(20e-6, 40e-6)        # 20-40 micrometers peak displacement
    alpha_visc = rng.uniform(15.0, 35.0)        # Viscoelastic wave decay with depth
    f_breath = rng.uniform(0.2, 0.4)            # Slow respiratory drift

    rf_lines = []

    for t in t_slow:
        # Time delay for shear wave to reach each scatterer's depth z0
        tau = t - arrival_s

        # Bench plan: one 20 ms cycle with a Hann envelope.
        shear_phase = 2.0 * np.pi * f_shear * tau
        pulse_env = np.where((tau >= 0) & (tau <= 1 / f_shear), 0.5 * (1 - np.cos(shear_phase)), 0.0)
        u_shear = amp_peak * np.exp(-alpha_visc * (z0 - ROI_START_M)) * np.sin(shear_phase) * pulse_env

        # Add slow bulk breathing motion
        u_breath = 150e-6 * np.sin(2 * np.pi * f_breath * t)

        # Update axial coordinates
        z_t = z0 + motion_scale * u_shear + u_breath
        x_t, y_t = x0, y0
        if flow is not None:
            x_t, y_t = x0 + flow[:, 0] * t, y0 + flow[:, 1] * t
            z_t += flow[:, 2] * t

        # Simulate single-line RF echo via PyMUST
        rf, _ = pymust.simus(x_t, y_t, z_t, rc, np.array([[0.0]]), param)
        rf_lines.append(np.nan_to_num(rf.squeeze(), nan=0.0, posinf=0.0, neginf=0.0))

    # Pad/trim to uniform fast-time length and stack into (Depth_Samples, Slow_Time_Pulses)
    max_len = max(len(line) for line in rf_lines)
    rf_matrix = np.zeros((max_len, n_pulses), dtype=np.float32)
    for idx, line in enumerate(rf_lines):
        rf_matrix[:len(line), idx] = line

    # Attenuate a band before adding noise to simulate weak or missing echoes.
    noise_std = np.std(rf_matrix) * (10 ** (-snr_db / 20.0))
    if weak_echo_band:
        depth_m = np.arange(max_len) / param.fs * param.c / 2
        band_start = rng.uniform(0.025, 0.057)
        band_width = rng.uniform(0.003, 0.015)
        band = (depth_m >= band_start) & (depth_m <= band_start + band_width)
        rf_matrix[band] *= rng.uniform(0, 0.12)
    rf_matrix += rng.normal(0.0, noise_std, rf_matrix.shape).astype(np.float32)

    return rf_matrix, profile.effective_speed, param.fs, prf

def rf_to_displacement_map(rf_matrix, fs, prf, fc=PROBE_CENTER_HZ, c=1540.0):
    """Return the normalized axial velocity map used by existing callers."""
    velocity_map, _ = rf_to_motion(rf_matrix, fs, prf, fc, c)
    return velocity_map


def rf_to_motion(rf_matrix, fs, prf, fc=PROBE_CENTER_HZ, c=1540.0):
    """
    Physics-preserving transform: converts raw RF A-lines into a 2D Space-Time
    tissue velocity/displacement map (Depth x Slow-Time) ready for ML.
    """
    rf_matrix = np.asarray(rf_matrix)
    if rf_matrix.ndim != 2 or rf_matrix.shape[0] < 28 or rf_matrix.shape[1] < 14:
        raise ValueError("Expected a fast-time by pulse RF matrix with at least 28 samples and 14 pulses.")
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

    # Kasai 1D autocorrelation across consecutive pulses (measures micrometer axial velocity)
    phase_diff = np.angle(iq[:, 1:] * np.conj(iq[:, :-1]))
    velocity_map = (c / (4 * np.pi * fc)) * prf * phase_diff

    # 3. High-pass clutter filter (>15 Hz) along slow-time to remove breathing drift
    nyq_slow = 0.5 * prf
    b_hp, a_hp = butter(3, 15.0 / nyq_slow, btype='high')
    velocity_clean = filtfilt(b_hp, a_hp, velocity_map, axis=1)

    # 4. Crop to liver ROI (25 mm to 65 mm) and Z-score normalize
    depth_axis = (np.arange(velocity_clean.shape[0]) / fs) * (c / 2.0) * 1000.0  # in mm
    roi_mask = (depth_axis >= ROI_START_M * 1000) & (depth_axis <= ROI_END_M * 1000)
    roi_map = velocity_clean[roi_mask, :]

    # Downsample fast-time slightly for compact ML input (e.g., ~200 depth bins)
    roi_map = roi_map[::10, :]
    roi_depth_m = depth_axis[roi_mask][::10] / 1000
    if roi_depth_m.size < 4:
        raise ValueError("RF acquisition does not cover enough of the 25–65 mm depth window.")
    roi_map = (roi_map - np.mean(roi_map)) / (np.std(roi_map) + 1e-8)
    roi_map = np.nan_to_num(roi_map, nan=0.0, posinf=0.0, neginf=0.0)

    return roi_map.astype(np.float32), roi_depth_m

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


def prepare_phase_rows(velocity_map, depth_m, prf):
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
            features = (rows.features - model["mean"]) / model["scale"]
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
        return StiffnessResult("retake", reason="Too little coherent signal across depth.")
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
        raise ValueError("At least eight training scans with usable depth data are needed.")
    features = np.vstack([rows.features for rows, _ in usable])
    model = {
        "mean": features.mean(axis=0),
        "scale": np.maximum(features.std(axis=0), 1e-6),
        "frequency_hz": SHEAR_FREQUENCY_HZ,
        "version": 1,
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

    fit = least_squares(loss, np.zeros(features.shape[1]), loss="soft_l1", f_scale=0.1)
    if not fit.success:
        raise RuntimeError(f"Depth-weight training failed: {fit.message}")
    model["coefficients"] = fit.x
    return model


def simulate_training_scans(samples, seed, scatterers, *, fs, prf, fc, c, tissue_model):
    rng = np.random.default_rng(seed)
    for index in range(samples):
        stiffness = rng.uniform(3.5, 25.0)
        scan_tissue = TISSUE_MODELS[index % len(TISSUE_MODELS)] if tissue_model == "mixed" else tissue_model
        rf, true_speed, rf_fs, rf_prf = simulate_vcte_scan(
            stiffness, prf=prf, fs=fs, fc=fc, c=c,
            n_scatterers=scatterers, seed=int(rng.integers(2**32)),
            snr_db=rng.uniform(8, 35), weak_echo_band=bool(rng.integers(2)),
            tissue_model=scan_tissue,
        )
        motion, depth = rf_to_motion(rf, rf_fs, rf_prf, fc, c)
        yield prepare_phase_rows(motion, depth, rf_prf), true_speed


def train_and_evaluate_ml(samples=48, *, scatterers=400, model_path=MODEL_PATH, seed=2026,
                          tolerance_kpa=2.0, fs=RF_SAMPLE_RATE_HZ, prf=SIMULATED_EFFECTIVE_PRF_HZ,
                          fc=PROBE_CENTER_HZ, c=1540.0, tissue_model="mixed"):
    """Benchmark each estimator on the same held-out RF simulations."""
    if samples < 12 or scatterers < 1 or not np.isfinite(tolerance_kpa) or tolerance_kpa <= 0:
        raise ValueError("Use at least 12 scans, positive scatterer count, and a positive error tolerance.")
    train_count = int(0.75 * samples)
    scans = []
    acquisitions = simulate_training_scans(
        samples, seed, scatterers, fs=fs, prf=prf, fc=fc, c=c, tissue_model=tissue_model,
    )
    for index, scan in enumerate(acquisitions, start=1):
        scans.append(scan)
        if index % 10 == 0 or index == samples:
            print(f"Simulated {index}/{samples} RF scans", flush=True)
    model = train_depth_weights(scans[:train_count])
    model["simulation_settings"] = {"fs": fs, "prf": prf, "fc": fc, "c": c, "tissue_model": tissue_model}
    held_out = scans[train_count:]
    print(f"Held-out simulation results. Error tolerance: {tolerance_kpa:g} kPa.")
    for method in SCAN_METHODS:
        errors = []
        for rows, true_speed in held_out:
            result = estimate_from_rows(rows, method, model)
            if result.stiffness_kpa is not None:
                errors.append(abs(result.stiffness_kpa - speed_to_kpa(true_speed)))
        within = sum(error <= tolerance_kpa for error in errors)
        mae = f"{np.mean(errors):.2f} kPa" if errors else "unavailable"
        print(f"{method:8s}  within tolerance: {within}/{len(held_out)}  "
              f"retakes: {len(held_out) - len(errors)}  MAE of reported readings: {mae}")
    joblib.dump(model, model_path)
    print(f"Saved {model_path}")
    return model


def predict_stiffness(rf_matrix, fs, prf, model_bundle_path=MODEL_PATH, *,
                      method="waveform-ml", fc=PROBE_CENTER_HZ, c=1540.0, speed_scale=1.0, speed_offset=0.0):
    """Estimate stiffness from RF echoes, with optional calibration in m/s."""
    if method not in SCAN_METHODS:
        raise ValueError(f"Unknown estimation method: {method}")
    if not np.all(np.isfinite([speed_scale, speed_offset])) or speed_scale <= 0:
        raise ValueError("Speed calibration requires a positive scale and a finite offset.")
    model = None
    if method in ("ml", "waveform-ml"):
        model = joblib.load(model_bundle_path)
        if model.get("version") != 1 or model.get("frequency_hz") != SHEAR_FREQUENCY_HZ:
            raise ValueError("Train a compatible depth-weight model using the train command.")
    motion, depth = rf_to_motion(rf_matrix, fs, prf, fc, c)
    rows = prepare_phase_rows(motion, depth, prf)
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
    simulate = commands.add_parser("simulate", help="Save one synthetic raw RF capture and its reference.")
    simulate.add_argument("output", type=Path, help="Output NPZ file.")
    simulate.add_argument("--stiffness-kpa", type=float, required=True, help="Nominal parenchyma stiffness.")
    simulate.add_argument("--tissue-model", choices=TISSUE_MODELS, default="heterogeneous")
    simulate.add_argument("--scatterers", type=int, default=400)
    simulate.add_argument("--seed", type=int, default=2026)
    simulate.add_argument("--ircad-case", type=Path, help="Original 3D-IRCADb-01 case ZIP with liver and vessel masks.")
    measure = commands.add_parser("measure", help="Measure RF from a capture with known probe and timing settings.")
    measure.add_argument("scan", type=Path)
    measure.add_argument("--model", type=Path, default=MODEL_PATH)
    measure.add_argument("--method", choices=SCAN_METHODS, default="waveform-ml")
    measure.add_argument("--fc", type=float, help="Transducer center frequency in Hz. Overrides capture metadata.")
    measure.add_argument("--sound-speed", type=float, default=1540.0, help="Longitudinal sound speed in m/s.")
    measure.add_argument("--speed-scale", type=float, default=1.0, help="Phantom calibration multiplier.")
    measure.add_argument("--speed-offset", type=float, default=0.0, help="Phantom calibration offset in m/s.")
    args = parser.parse_args()
    if args.command == "measure":
        with np.load(args.scan, allow_pickle=False) as scan:
            required = {"rf_matrix", "fs", "prf"}
            if args.fc is None:
                required.add("fc")
            missing = required.difference(scan.files)
            if missing:
                measure.error(f"Missing capture fields: {', '.join(sorted(missing))}. For fc, you can also pass --fc.")
            try:
                fc = args.fc if args.fc is not None else float(scan["fc"].item())
                result = predict_stiffness(
                    scan["rf_matrix"], float(scan["fs"].item()), float(scan["prf"].item()),
                    args.model, method=args.method, fc=fc, c=args.sound_speed,
                    speed_scale=args.speed_scale, speed_offset=args.speed_offset,
                )
            except ValueError as error:
                measure.error(str(error))
        print(json.dumps(asdict(result), indent=2, allow_nan=False))
    elif args.command == "train":
        train_and_evaluate_ml(args.samples, scatterers=args.scatterers,
                              model_path=args.model, tolerance_kpa=args.tolerance_kpa,
                              fs=args.fs, prf=args.prf, fc=args.fc, c=args.sound_speed,
                              tissue_model=args.tissue_model)
    elif args.command == "simulate":
        try:
            anatomy = load_ircad_anatomy(args.ircad_case) if args.ircad_case else None
            rf, speed, fs, prf = simulate_vcte_scan(
                args.stiffness_kpa, n_scatterers=args.scatterers, seed=args.seed,
                tissue_model=args.tissue_model, anatomy=anatomy,
            )
        except (KeyError, OSError, ValueError) as error:
            simulate.error(str(error))
        np.savez_compressed(
            args.output, rf_matrix=rf, fs=fs, prf=prf, fc=PROBE_CENTER_HZ,
            tissue_model=args.tissue_model, nominal_kpa=args.stiffness_kpa,
            reference_speed_m_s=speed, reference_kpa=speed_to_kpa(speed),
            anatomy_source=f"3D-IRCADb-01 ({args.ircad_case.name})" if anatomy is not None else "procedural",
        )
        print(f"Effective axial reference: {speed:.3f} m/s ({speed_to_kpa(speed):.2f} kPa).")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
