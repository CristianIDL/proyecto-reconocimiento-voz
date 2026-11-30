"""Extracción de características: MFCC implementados paso a paso (NumPy/SciPy)."""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft
from scipy import signal

from . import config

PREEMPH = 0.97
WIN_LENGTH = 400   # 25 ms a 16 kHz
HOP_LENGTH = 160   # 10 ms a 16 kHz
N_FFT = 512
N_MELS = 26
N_MFCC = 13
FMIN = 0.0
FMAX = 4000.0      # FSDD es de 8 kHz: arriba de 4 kHz no hay información


def pre_emphasis(y: np.ndarray, coef: float = PREEMPH) -> np.ndarray:
    """Filtro de pre-énfasis: y[t] - coef * y[t-1]."""
    y = np.asarray(y, dtype=np.float64)
    if y.size == 0:
        return y
    return np.append(y[0], y[1:] - coef * y[:-1])


def frame_signal(y: np.ndarray, n_fft: int = N_FFT, hop: int = HOP_LENGTH) -> np.ndarray:
    """Divide la señal en cuadros de n_fft muestras (con relleno de ceros en los bordes)."""
    padded = np.pad(y, n_fft // 2)
    return np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop]


def power_spectrogram(y: np.ndarray) -> np.ndarray:
    """Espectro de potencia por cuadro, forma (n_cuadros, n_fft//2 + 1)."""
    window = signal.get_window("hamming", WIN_LENGTH, fftbins=True)
    pad = N_FFT - WIN_LENGTH
    window = np.pad(window, (pad // 2, pad - pad // 2))  # centrada dentro de la FFT
    frames = frame_signal(y) * window
    return np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2


def hz_to_mel(f: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def mel_to_hz(m: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(
    sr: int = config.TARGET_SR,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = FMIN,
    fmax: float = FMAX,
) -> np.ndarray:
    """Banco de filtros triangulares espaciados uniformemente en escala Mel."""
    fft_freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    hz_pts = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, fft_freqs.size))
    for i in range(n_mels):
        left, center, right = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up = (fft_freqs - left) / (center - left)
        down = (right - fft_freqs) / (right - center)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


def log_mel_spectrogram(y: np.ndarray) -> np.ndarray:
    """Pre-énfasis -> |FFT|^2 -> banco Mel -> log (dB). Forma (n_cuadros, n_mels)."""
    power = power_spectrogram(pre_emphasis(y))
    mel_energy = power @ mel_filterbank().T
    return 10.0 * np.log10(np.maximum(mel_energy, 1e-10))


def mfcc(y: np.ndarray, n_mfcc: int = N_MFCC) -> np.ndarray:
    """MFCC = DCT-II (ortonormal) del log-mel, primeros n_mfcc. Forma (n_cuadros, n_mfcc)."""
    return sfft.dct(log_mel_spectrogram(y), type=2, axis=1, norm="ortho")[:, :n_mfcc]


def deltas(feat: np.ndarray, width: int = 2) -> np.ndarray:
    """Coeficientes delta por regresión lineal sobre ±width cuadros."""
    T = len(feat)
    padded = np.pad(feat, ((width, width), (0, 0)), mode="edge")
    denom = 2 * sum(n * n for n in range(1, width + 1))
    d = np.zeros_like(feat)
    for n in range(1, width + 1):
        d += n * (padded[width + n: width + n + T] - padded[width - n: width - n + T])
    return d / denom


def extract_sequence(y: np.ndarray, cmn: bool = True, use_deltas: bool = True) -> np.ndarray:
    """Secuencia (T, D) de características por cuadro, para el GMM-HMM.

    cmn: sustracción de media cepstral por audio (reduce efecto del canal/micrófono).
    use_deltas: añade delta y delta-delta (D = 39 en lugar de 13).
    """
    m = mfcc(y)
    if cmn:
        m = m - m.mean(axis=0, keepdims=True)
    if use_deltas:
        d1 = deltas(m)
        m = np.hstack([m, d1, deltas(d1)])
    return m


def extract_vector(y: np.ndarray) -> np.ndarray:
    """Vector fijo (78,) por audio: media y desviación estándar de MFCC+deltas, para el MLP.

    Sin CMN: si se restara la media, la media del vector sería siempre 0
    y se perdería justo la información más útil.
    """
    seq = extract_sequence(y, cmn=False)
    return np.concatenate([seq.mean(axis=0), seq.std(axis=0)])


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    from .data_loader import split_samples
    from .preprocess import preprocess_file

    config.RESULTS_DIR.mkdir(exist_ok=True)
    sample = split_samples()["train"][0]
    y = preprocess_file(sample.path)

    seq = extract_sequence(y)
    vec = extract_vector(y)
    print(f"Audio: {sample.path.name} ({len(y) / config.TARGET_SR:.2f} s)")
    print(f"Secuencia HMM: {seq.shape}  |  Vector MLP: {vec.shape}")

    fig, axes = plt.subplots(2, 1, figsize=(9, 6))
    axes[0].imshow(log_mel_spectrogram(y).T, origin="lower", aspect="auto")
    axes[0].set_title("Espectrograma log-Mel (dB)")
    axes[0].set_ylabel("Filtro Mel")
    axes[1].imshow(mfcc(y).T, origin="lower", aspect="auto")
    axes[1].set_title("MFCC (13 coeficientes)")
    axes[1].set_xlabel("Cuadro (10 ms)")
    axes[1].set_ylabel("Coeficiente")
    fig.tight_layout()
    out = config.RESULTS_DIR / "features_demo.png"
    fig.savefig(out, dpi=150)
    print(f"Figura guardada en {out}")

