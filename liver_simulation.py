"""Reduced-order mechanical and acoustic models for the VCTE simulator."""

from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.integrate import cumulative_trapezoid


@dataclass
class LiverScanPhysics:
    skin_m: float
    fat_m: float
    muscle_m: float
    sound_speeds_m_s: tuple
    acoustic_loss_db_cm_mhz: tuple
    liver_density_kg_m3: float
    shear_loss_tangent: float
    shear_angle_rad: float
    source_delay_s: float
    displacement_m: float
    breathing_hz: float
    breathing_m: float
    breathing_phase_rad: float
    cardiac_hz: float
    cardiac_m: float
    cardiac_phase_rad: float
    trigger_shift_s: float

    @property
    def capsule_m(self):
        return self.skin_m + self.fat_m + self.muscle_m

    def layer_distances(self, depth_m):
        thickness = np.array([self.skin_m, self.fat_m, self.muscle_m, np.inf])
        starts = np.r_[0, np.cumsum(thickness[:-1])]
        return np.clip(np.asarray(depth_m)[..., None] - starts, 0, thickness)

    def acoustic_depth(self, depth_m, assumed_speed):
        """Map physical depths to the depths inferred from round-trip echo times."""
        return assumed_speed * (self.layer_distances(depth_m) @ (1 / np.array(self.sound_speeds_m_s)))

    def echo_gain(self, depth_m, center_frequency_hz):
        """Apply two-way layer loss to echo amplitude at the probe center frequency."""
        distance_cm = 100 * self.layer_distances(depth_m)
        loss_db = 2 * (center_frequency_hz / 1e6) * (distance_cm @ self.acoustic_loss_db_cm_mhz)
        return 10 ** (-loss_db / 20)

    def bulk_motion(self, time_s):
        breathing = self.breathing_m * np.sin(2 * np.pi * self.breathing_hz * time_s + self.breathing_phase_rad)
        cardiac = self.cardiac_m * np.sin(2 * np.pi * self.cardiac_hz * time_s + self.cardiac_phase_rad)
        return breathing + cardiac - (breathing + cardiac)[0]


def sample_scan_physics(rng, *, fat_acoustic_effect=None):
    """Draw independent stress-test settings with correlated liver acoustic properties."""
    fat_effect = rng.uniform(0, 1)
    if fat_acoustic_effect is not None:
        fat_effect = fat_acoustic_effect
    return LiverScanPhysics(
        skin_m=rng.uniform(0.001, 0.003),
        fat_m=rng.uniform(0.003, 0.030),
        muscle_m=rng.uniform(0.005, 0.013),
        sound_speeds_m_s=(1610.0, rng.uniform(1440, 1480), rng.uniform(1545, 1600),
                          1570 - 65 * fat_effect + rng.normal(0, 8)),
        acoustic_loss_db_cm_mhz=(1.4, rng.uniform(0.40, 0.65), rng.uniform(0.75, 1.4),
                                 0.45 + 0.47 * fat_effect + rng.uniform(0, 0.12)),
        liver_density_kg_m3=rng.uniform(1010, 1080),
        shear_loss_tangent=rng.uniform(0.10, 0.65),
        shear_angle_rad=np.deg2rad(rng.uniform(-18, 18)),
        source_delay_s=rng.uniform(0.003, 0.012),
        displacement_m=rng.uniform(20e-6, 65e-6),
        breathing_hz=rng.uniform(0.18, 0.45),
        breathing_m=rng.uniform(25e-6, 450e-6),
        breathing_phase_rad=rng.uniform(0, 2 * np.pi),
        cardiac_hz=rng.uniform(0.75, 1.65),
        cardiac_m=rng.uniform(5e-6, 100e-6),
        cardiac_phase_rad=rng.uniform(0, 2 * np.pi),
        trigger_shift_s=rng.uniform(-0.001, 0.002),
    )


def kelvin_voigt_dispersion(frequency_hz, drive_hz, loss_tangent):
    """Complex wavenumber multiplier with unit real part at the drive frequency."""
    reference = (1 + 1j * loss_tangent)**-0.5
    return (1 + 1j * loss_tangent * frequency_hz / drive_hz)**-0.5 / reference.real


def springpot_dispersion(frequency_hz, reference_hz, loss_tangent):
    exponent = 2 * np.arctan(loss_tangent) / np.pi
    angle = np.pi * exponent / 4
    ratio = np.maximum(frequency_hz / reference_hz, np.finfo(float).eps)
    return ratio**(-exponent / 2) * (1 - 1j * np.tan(angle))


def shear_motion(physics, profile, scatterer_xyz, time_s, frequency_hz, roi_m, assumed_sound_speed,
                 rheology="kelvin-voigt", material_frequency_hz=50.0):
    """Propagate a transient in a depth-varying, lossy Kelvin–Voigt medium.

    The local complex wavenumber has both a phase delay and a loss term.
    Its real part at the material reference frequency is fixed by the sampled
    profile and density. The transmitted pulse can use another frequency.
    """
    depth_m = profile.depth_m
    step_s = time_s[1] - time_s[0]
    fft_size = next_fast_len(4 * len(time_s))
    frequencies = rfftfreq(fft_size, step_s)
    omega = 2 * np.pi * frequencies
    material = springpot_dispersion if rheology == "springpot" else kelvin_voigt_dispersion
    dispersion = material(frequencies, material_frequency_hz, physics.shear_loss_tangent)
    speed = np.sqrt((profile.stiffness_kpa * 1000 / 3) / physics.liver_density_kg_m3)
    physical_slowness_s = cumulative_trapezoid(1 / speed, depth_m, initial=0)

    # Evaluate phase travel at the physical depths seen inside the nominal RF
    # analysis window. Labels exclude overlying fat and muscle by construction.
    acoustic_depth = physics.acoustic_depth(depth_m, assumed_sound_speed)
    analysis_ends = np.interp(roi_m, acoustic_depth, depth_m)
    reference_slowness = material(frequency_hz, material_frequency_hz, physics.shear_loss_tangent).real
    travel = np.diff(np.interp(analysis_ends, depth_m, physical_slowness_s))[0] * reference_slowness
    reference_speed = np.diff(analysis_ends)[0] / travel

    source_time = np.arange(fft_size) * step_s - physics.source_delay_s - physics.trigger_shift_s
    phase = 2 * np.pi * frequency_hz * source_time
    source = np.where((source_time >= 0) & (source_time < 1 / frequency_hz),
                      np.sin(phase) * 0.5 * (1 - np.cos(phase)), 0)

    x, _, z = scatterer_xyz.T
    angle = physics.shear_angle_rad
    axial = z - depth_m[0]
    distance = np.maximum(0, axial * np.cos(angle) + x * np.sin(angle))
    slowness_s = np.interp(depth_m[0] + distance, depth_m, physical_slowness_s)
    transfer = np.exp(-1j * slowness_s[:, None] * (omega * dispersion))
    wave = irfft(transfer * rfft(source), n=fft_size, axis=1)[:, :len(time_s)]
    spreading = 1 / np.sqrt(1 + distance / 0.025)
    displacement = physics.displacement_m * np.cos(angle) * spreading
    return wave * np.where(axial >= 0, displacement, 0)[:, None], float(reference_speed)
