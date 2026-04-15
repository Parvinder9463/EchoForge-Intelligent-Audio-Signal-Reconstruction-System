import io

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st

from utils import *

st.set_page_config(page_title="Audio Reconstruction", page_icon="🎧", layout="wide")

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top left, #172033 0%, #0f172a 42%, #08111d 100%);
            color: #e5eefc;
        }

        .hero {
            padding: 1.4rem 1.6rem;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 24px;
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.9), rgba(30, 41, 59, 0.7));
            box-shadow: 0 24px 70px rgba(0, 0, 0, 0.35);
        }

        .hero h1 {
            margin: 0;
            font-size: 2.2rem;
        }

        .hero p {
            margin: 0.35rem 0 0;
            color: #cbd5e1;
        }

        .hint {
            color: #94a3b8;
            font-size: 0.92rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


SUPPORTED_AUDIO_TYPES = ["wav", "flac", "ogg", "aiff", "aif", "aifc", "mp3", "m4a", "aac"]


def reconstruct_with_method(data, method):
    x = np.arange(len(data))

    if len(data.shape) == 1:
        mask = data != 0
        f = interp1d(x[mask], data[mask], kind=method, fill_value="extrapolate")
        return f(x)

    out = np.zeros_like(data)
    for ch in range(data.shape[1]):
        channel = data[:, ch]
        mask = channel != 0

        if np.sum(mask) < 2:
            out[:, ch] = channel
            continue

        f = interp1d(x[mask], channel[mask], kind=method, fill_value="extrapolate")
        out[:, ch] = f(x)

    return out


def audio_to_bytes(rate, data):
    buffer = io.BytesIO()
    save_audio(buffer, rate, data)
    buffer.seek(0)
    return buffer.getvalue()


def read_uploaded_audio(uploaded_file):
    audio_buffer = io.BytesIO(uploaded_file.getvalue())

    try:
        data, rate = sf.read(audio_buffer, always_2d=False)
    except Exception:
        audio_buffer.seek(0)

        try:
            import librosa

            data, rate = librosa.load(audio_buffer, sr=None, mono=False)
            if data.ndim == 2:
                data = data.T
        except Exception as error:
            raise ValueError(
                "This file could not be decoded. Try WAV, FLAC, OGG, or AIFF, or ensure your MP3/M4A file is readable in this environment."
            ) from error

    return data.astype(np.float32), rate


def plot_signal(signal, title):
    fig, ax = plt.subplots(figsize=(10, 3))
    preview = signal[:2000]

    if len(signal.shape) == 1:
        ax.plot(preview, color="#38bdf8", linewidth=1.1)
    else:
        ax.plot(preview[:, 0], label="Left", color="#f97316", linewidth=1.0)
        ax.plot(preview[:, 1], label="Right", color="#22c55e", linewidth=1.0)
        ax.legend(frameon=False, loc="upper right")

    ax.set_title(title)
    ax.set_xlabel("Samples")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.18)
    fig.tight_layout()
    return fig


st.markdown(
    """
    <div class="hero">
        <h1>🎧 Audio Signal Reconstruction</h1>
        <p>Upload common audio formats, simulate missing samples, then compare how well linear or cubic interpolation restores the signal.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader("Upload an audio file", type=SUPPORTED_AUDIO_TYPES)

if uploaded_file:
    if uploaded_file.type:
        st.caption(f"Detected upload type: {uploaded_file.type}")

    data, rate = read_uploaded_audio(uploaded_file)
    data = normalize(data)

    channels = 1 if len(data.shape) == 1 else data.shape[1]
    duration = len(data) / rate if rate else 0

    with st.sidebar:
        st.header("Controls")
        step = st.slider("Degradation level", 2, 20, 10)
        method = st.selectbox("Interpolation method", ["linear", "cubic"])
        st.caption("Higher degradation means fewer samples survive the corruption step.")
        if len(data.shape) == 1:
            st.caption("Mono audio detected.")
        else:
            st.caption(f"{data.shape[1]} channels detected.")

    corrupted = degrade_signal(data, step)
    reconstructed = reconstruct_with_method(corrupted, method)

    corrupted_mse = float(np.mean((data - corrupted) ** 2))
    reconstructed_mse = float(np.mean((data - reconstructed) ** 2))
    improvement = (
        max(0.0, (corrupted_mse - reconstructed_mse) / corrupted_mse * 100)
        if corrupted_mse > 0
        else 0.0
    )

    original_bytes = audio_to_bytes(rate, data)
    corrupted_bytes = audio_to_bytes(rate, corrupted)
    reconstructed_bytes = audio_to_bytes(rate, reconstructed)

    st.markdown("### Snapshot")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Sample rate", f"{rate} Hz")
    metric_cols[1].metric("Channels", str(channels))
    metric_cols[2].metric("Duration", f"{duration:.2f} s")
    metric_cols[3].metric("Error reduction", f"{improvement:.1f}%")

    info_cols = st.columns([1.25, 1.75])
    with info_cols[0]:
        st.subheader("Original audio")
        st.audio(original_bytes, format="audio/wav")
        st.download_button("Download original", original_bytes, file_name="original.wav", mime="audio/wav")

    with info_cols[1]:
        st.subheader("Signal summary")
        st.write(f"Sample rate: {rate} Hz")
        st.write(f"Channels: {channels}")
        st.write(f"Degradation step: {step}")
        st.write(f"Interpolation: {method}")
        st.caption("The waveform plots below are cropped to the first 2,000 samples so the comparison stays readable.")

    playback_cols = st.columns(2)
    with playback_cols[0]:
        st.subheader("Corrupted audio")
        st.audio(corrupted_bytes, format="audio/wav")
        st.download_button("Download corrupted", corrupted_bytes, file_name="corrupted.wav", mime="audio/wav")
        st.metric("MSE", f"{corrupted_mse:.6f}")

    with playback_cols[1]:
        st.subheader("Reconstructed audio")
        st.audio(reconstructed_bytes, format="audio/wav")
        st.download_button("Download reconstructed", reconstructed_bytes, file_name="reconstructed.wav", mime="audio/wav")
        st.metric("MSE", f"{reconstructed_mse:.6f}")

    st.markdown("### Waveform comparison")
    plot_cols = st.columns(3)
    with plot_cols[0]:
        st.pyplot(plot_signal(data, "Original"), clear_figure=True)
    with plot_cols[1]:
        st.pyplot(plot_signal(corrupted, "Corrupted"), clear_figure=True)
    with plot_cols[2]:
        st.pyplot(plot_signal(reconstructed, "Reconstructed"), clear_figure=True)

    # st.info("Tip: the waveform previews are intentionally lightweight now to keep the page responsive on larger files.")