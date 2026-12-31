"""Simplified pulse-echo model for testing sensitivity to the acoustic simulator."""

import numpy as np


class BandlimitedEcho:
    """Sum delayed Gaussian-windowed echoes from discrete reflectors.

    Uses a far-field rectangular beam pattern and two-way geometric loss.
    This provides a deliberately different approximation from PyMUST.
    """

    def __init__(self, param):
        self.fc = param.fc
        self.fs = param.fs
        self.c = param.c
        self.width = param.width
        self.height = param.height
        self.attenuation = param.attenuation
        fraction = param.bandwidth / 100
        sigma_s = np.sqrt(2 * np.log(2)) / (np.pi * fraction * self.fc)
        half = max(2, int(np.ceil(4 * sigma_s * self.fs)))
        time = np.arange(-half, half + 1) / self.fs
        self.pulse = np.exp(-0.5 * (time / sigma_s)**2) * np.cos(2 * np.pi * self.fc * time)

    def line(self, x_m, y_m, z_m, reflectivity):
        distance = np.maximum(1e-6, np.sqrt(x_m**2 + y_m**2 + z_m**2))
        beam_scale = self.fc / (self.c * distance)
        directivity = (np.sinc(self.width * x_m * beam_scale) * np.sinc(self.height * y_m * beam_scale))**2
        loss_db = 2 * self.attenuation * 100 * distance * self.fc / 1e6
        strength = reflectivity * directivity * (0.04 / distance)**2 * 10**(-loss_db / 20)
        arrivals = 2 * distance * self.fs / self.c
        before = np.floor(arrivals).astype(int)
        fraction = arrivals - before
        size = int(np.max(before)) + len(self.pulse) + 2
        impulses = np.bincount(before, strength * (1 - fraction), minlength=size)
        impulses += np.bincount(before + 1, strength * fraction, minlength=size)
        return np.convolve(impulses, self.pulse, mode="same")
