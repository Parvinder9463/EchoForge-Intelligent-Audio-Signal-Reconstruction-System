import numpy as np
from scipy.interpolate import interp1d
from scipy.io import wavfile
import soundfile as sf
import matplotlib.pyplot as plt

# Load audio (supports mono + stereo)
def load_audio(path):
    rate, data = wavfile.read(path)
    return rate, data.astype(np.float32)

# Normalize safely
def normalize(data):
    max_val = np.max(np.abs(data))
    return data / max_val if max_val != 0 else data

# Degrade signal (works for mono + stereo)
def degrade_signal(data, step=10):
    corrupted = data.copy()

    if len(data.shape) == 1:  # mono
        corrupted[::step] = 0
    else:  # stereo
        corrupted[::step, :] = 0

    return corrupted

# 🔥 Reconstruct (handles mono + stereo)
def reconstruct_signal(data):
    x = np.arange(len(data))

    # MONO
    if len(data.shape) == 1:
        mask = data != 0
        interp_func = interp1d(x[mask], data[mask], kind='cubic', fill_value="extrapolate")
        return interp_func(x)

    # STEREO
    else:
        reconstructed = np.zeros_like(data)

        for ch in range(data.shape[1]):  # loop channels
            channel = data[:, ch]
            mask = channel != 0

            if np.sum(mask) < 2:
                reconstructed[:, ch] = channel
                continue

            interp_func = interp1d(
                x[mask],
                channel[mask],
                kind='cubic',
                fill_value="extrapolate"
            )

            reconstructed[:, ch] = interp_func(x)

        return reconstructed

# Save audio
def save_audio(path, rate, data):
    data = data / np.max(np.abs(data)) if np.max(np.abs(data)) != 0 else data

    if hasattr(path, "write"):
        sf.write(path, data, rate, format="WAV", subtype="PCM_16")
    else:
        data = np.int16(data * 32767)
        wavfile.write(path, rate, data)

# Plot waveform
def plot_waveform(data, title="Signal"):
    plt.figure(figsize=(10, 3))

    if len(data.shape) == 1:
        plt.plot(data[:2000])
    else:
        plt.plot(data[:2000, 0], label="Left")
        plt.plot(data[:2000, 1], label="Right")
        plt.legend()

    plt.title(title)
    plt.show()