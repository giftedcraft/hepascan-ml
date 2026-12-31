"""Estimate the 50 Hz phase speed of an outward-propagating transient."""

from dataclasses import dataclass

import numpy as np
from scipy.signal.windows import tukey

from liver_simulation import kelvin_voigt_dispersion


@dataclass
class SpectralFit:
    speed_m_s: float | None
    coherence: float | None = None
    margin: float | None = None
    span_mm: float | None = None
    frequencies: int = 0
    reason: str | None = None
    confirmed_by_subsets: bool = False


def fit_spectral(velocity, depth_m, prf, rf_quality, usable, drive_hz, *, confirm_ambiguous=False):
    """Fit phase-versus-depth jointly across independent Fourier bins.

    Dispersion is a nuisance parameter. Only the speed at the drive frequency
    is returned. The propagation direction is fixed from shallow to deep.
    """
    depth = np.asarray(depth_m)[usable]
    traces = np.asarray(velocity)[usable]
    if len(depth) < 12 or np.ptp(depth) < 0.015:
        return SpectralFit(None, reason="Too little trackable depth for a spectral fit.")
    gaps = np.flatnonzero(np.diff(depth) > 0.016) + 1
    if gaps.size:
        run = max(np.split(np.arange(len(depth)), gaps), key=lambda indices: np.ptp(depth[indices]))
        depth, traces = depth[run], traces[run]
    else:
        run = slice(None)
    if len(depth) < 12 or np.ptp(depth) < 0.015:
        return SpectralFit(None, reason="A wide echo gap leaves too little uninterrupted depth.")

    freqs = np.fft.rfftfreq(traces.shape[1], 1 / prf)
    band = (freqs >= 0.55 * drive_hz) & (freqs <= 1.7 * drive_hz)
    if np.count_nonzero(band) < 2:
        return SpectralFit(None, reason="Capture is too short to resolve two frequencies in the drive band.")
    traces = traces - traces.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(traces * tukey(traces.shape[1], alpha=0.15), axis=1)
    magnitudes = np.abs(spectrum[:, band])
    power = np.sum(np.abs(spectrum)**2, axis=1)
    band_fraction = np.sum(magnitudes**2, axis=1) / np.maximum(power, 1e-12)
    relative_db, coherence = np.asarray(rf_quality)[usable][run].T
    echo_weight = np.sqrt(np.minimum(1, 10 ** (relative_db / 20))) * coherence**2
    row_weight = echo_weight * np.clip(band_fraction, 0, 1)
    row_weight[(band_fraction < 0.08) | (power <= 1e-12)] = 0
    if np.count_nonzero(row_weight) < 12:
        return SpectralFit(None, reason="Too little motion energy in the drive band.")

    cumulative = (np.cumsum(row_weight) - 0.5 * row_weight) / row_weight.sum()
    span_mm = float(1000 * np.diff(np.interp([0.1, 0.9], cumulative, depth))[0])
    effective_rows = row_weight.sum()**2 / np.sum(row_weight**2)
    if span_mm < 12 or effective_rows < 12:
        return SpectralFit(None, span_mm=span_mm, reason="Spectral evidence is concentrated at too few depths.")

    phases = spectrum[:, band] / np.maximum(magnitudes, 1e-12)
    # Avoid letting a few bright reflectors dominate an entire frequency bin.
    weights = np.minimum(magnitudes, np.maximum(np.quantile(magnitudes, 0.75, axis=0), 1e-12))
    weights *= row_weight[:, None]
    frequency_weight = weights.sum(axis=0)
    supported = frequency_weight >= 0.15 * frequency_weight.max()
    num_frequencies = int(np.count_nonzero(supported))
    if num_frequencies < 2:
        return SpectralFit(None, span_mm=span_mm, frequencies=num_frequencies,
                           reason="Only one frequency has enough motion signal.")
    phases, weights = phases[:, supported], weights[:, supported]
    frequency_weight = frequency_weight[supported]
    frequency_weight /= frequency_weight.sum()
    slownesses = np.linspace(1 / 6, 1 / 0.5, 251)
    loss_tangents = np.array([0.0, 0.2, 0.4, 0.6, 0.8])
    score = np.zeros((len(loss_tangents), len(slownesses)))
    frequencies = freqs[band][supported]
    for index, frequency in enumerate(frequencies):
        scale = kelvin_voigt_dispersion(frequency, drive_hz, loss_tangents).real
        phase_per_m = (2 * np.pi * frequency) * scale[:, None] * slownesses
        aligned = np.exp(1j * phase_per_m[..., None] * (depth - depth[0]))
        strength = np.abs(aligned @ (phases[:, index] * weights[:, index])) / weights[:, index].sum()
        score += frequency_weight[index] * strength
    profile = score.max(axis=0)
    peak = int(np.argmax(profile))
    slowness = slownesses[peak]
    away = np.abs(slownesses / slowness - 1) > 0.17
    margin = float(profile[peak] - profile[away].max())
    fit = SpectralFit(None, float(np.clip(profile[peak], 0, 1)), margin, span_mm, num_frequencies)
    clear = margin >= 0.008
    if confirm_ambiguous and not clear and fit.coherence >= 0.96 and margin >= 0.001:
        chosen_tangent = loss_tangents[np.argmax(score[:, peak])]
        clear = subsets_confirm(
            depth, frequencies, phases, weights, row_weight, drive_hz, chosen_tangent, slownesses, peak,
        )
        fit.confirmed_by_subsets = clear
    if peak == 0 or peak == len(profile) - 1 or fit.coherence < 0.68 or not clear:
        fit.reason = "Weak or ambiguous outward wave across the measured frequencies."
        return fit
    # Refine the maximum between grid points with a local quadratic.
    left, center, right = profile[peak - 1:peak + 2]
    curvature = left - 2 * center + right
    if curvature < 0:
        slowness += (slownesses[1] - slownesses[0]) * np.clip(0.5 * (left - right) / curvature, -0.5, 0.5)
    fit.speed_m_s = float(1 / slowness)
    return fit


def subsets_confirm(depth, frequencies, phases, weights, row_weight, drive_hz, tangent, slownesses, peak):
    """Check whether separate depth blocks and frequency bands agree.

    A narrow margin is expected when a fast wave produces a small phase shift
    over a short window. The subsets use the full search grid and the same
    selected dispersion, so a different plausible speed can still win.
    """
    even_blocks = np.floor((depth - depth[0]) / 0.002).astype(int) % 2 == 0
    depth_subsets = [part & (row_weight > 0) for part in (even_blocks, ~even_blocks)]
    if any(len(depth[part]) < 8 or np.ptp(depth[part]) < 0.012 for part in depth_subsets):
        return False
    freq_indices = np.arange(len(frequencies))
    bands = np.array_split(freq_indices, 2)
    scales = kelvin_voigt_dispersion(frequencies, drive_hz, tangent).real
    wave_number = (2 * np.pi * frequencies * scales)[:, None] * slownesses
    for rows, bins in (
        (depth_subsets[0], freq_indices), (depth_subsets[1], freq_indices),
        (row_weight > 0, bands[0]), (row_weight > 0, bands[1]),
    ):
        delays = wave_number[bins, :, None] * (depth[rows] - depth[0])
        sample = (phases[rows][:, bins] * weights[rows][:, bins]).T
        amplitude = np.abs(np.einsum("fsk,fk->fs", np.exp(1j * delays), sample))
        scale = np.sum(weights[rows][:, bins])
        if scale <= 0:
            return False
        curve = np.sum(amplitude, axis=0) / scale
        best = int(np.argmax(curve))
        if best in (0, len(curve) - 1) or curve[best] < 0.94:
            return False
        if abs(np.log(slownesses[best] / slownesses[peak])) > 0.07:
            return False
    return True
