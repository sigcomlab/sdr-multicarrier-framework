"""Simulated radio channels, used when no SDR is available."""

import numpy as np


def multipath_channel(x, fs, delays, gains, dopplers, cfo=0.0):
    """
    Applies a (doubly-selective) multipath channel to a signal.

    INPUTS:
    - x        : (array) transmitted samples
    - fs       : (scalar) sample rate [Hz]
    - delays   : (array) path delays [s], they can be fractions of a sample
    - gains    : (array) complex path gains
    - dopplers : (array) path Doppler shifts [Hz]
    - cfo      : (scalar) carrier frequency offset between the two radios [Hz]
    """
    guard = 10                                       # Samples kept for the pulse precursors
    n_out = len(x) + guard + int(np.ceil(np.max(delays) * fs)) + 10
    n = np.arange(n_out)
    f = np.fft.fftfreq(n_out, d=1 / fs)
    X = np.fft.fft(x, n=n_out)

    y = np.zeros(n_out, dtype=complex)
    for delay, gain, doppler in zip(delays, gains, dopplers):
        delayed = np.fft.ifft(X * np.exp(-2j * np.pi * f * (delay + guard / fs)))
        y += gain * delayed * np.exp(2j * np.pi * doppler * n / fs)
    y *= np.exp(2j * np.pi * cfo * n / fs)
    return y[guard:]


def random_channel(max_delay, max_doppler, rng, n_paths=4):
    """
    Draws a random channel: Rayleigh paths, exponential power profile, unit average power.
    It returns the delays [s], the complex gains and the Doppler shifts [Hz] of the paths.
    """
    delays = np.sort(rng.uniform(0, max_delay, n_paths))
    delays[0] = 0.0
    power = np.exp(-3 * delays / max_delay)
    power /= np.sum(power)
    gains = np.sqrt(power / 2) * (rng.standard_normal(n_paths) + 1j * rng.standard_normal(n_paths))
    dopplers = max_doppler * np.cos(rng.uniform(0, np.pi, n_paths))
    return delays, gains, dopplers


def simulate_link(burst, fs, channel, snr_db, cfo, max_doppler, rng):
    """
    Emulates what the receiver would capture while the burst is transmitted over and over.

    INPUTS:
    - burst       : (array) one period of the transmitted signal
    - fs          : (scalar) sample rate [Hz]
    - channel     : (str) "awgn", "static" or "mobile" (doubly-selective)
    - snr_db      : (scalar) signal-to-noise ratio [dB]
    - cfo         : (scalar) carrier frequency offset [Hz]
    - max_doppler : (scalar) maximum Doppler shift of the "mobile" channel [Hz]
    - rng         : (Generator) random number generator
    """
    if channel == "awgn":
        paths = ([0.0], [1.0], [0.0])
    elif channel == "static":
        paths = ([0.0, 1.5e-6], [1.0, 0.5j], [0.0, 0.0])
    else:
        paths = random_channel(2e-6, max_doppler, rng)

    y = multipath_channel(np.tile(burst, 3), fs, *paths, cfo=cfo)
    y = y[rng.integers(len(burst)):]                 # The capture starts at a random instant
    noise_power = np.mean(np.abs(y) ** 2) / 10 ** (snr_db / 10)
    noise = rng.standard_normal(len(y)) + 1j * rng.standard_normal(len(y))
    return y + np.sqrt(noise_power / 2) * noise
