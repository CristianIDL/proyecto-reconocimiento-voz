"""Preprocesamiento de audio: mono/16 kHz, resta espectral, normalización y VAD."""
from __future__ import annotations

import logging
from pathlib import Path

import librosa
import numpy as np
from scipy import signal

from . import config

logger = logging.getLogger(__name__)

def load_audio(path: str | Path, sr: int = config.TARGET_SR) -> np.ndarray:
    """Carga un WAV, lo convierte a mono y lo remuestrea a `sr` Hz."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)

# Reducción de ruido por resta espectral con piso espectral.
def spectral_subtraction(
    y: np.ndarray,
    sr: int = config.TARGET_SR,
    n_fft: int = 512,
    hop: int = 128,
    alpha: float = 1.5,
    beta: float = 0.02,
    noise_percentile: float = 10.0,
) -> np.ndarray:
    """
    Args:
        alpha: factor de sobre-sustracción (>1 resta más ruido).
        beta: piso espectral (fracción mínima de potencia que se conserva).
        noise_percentile: % de cuadros de menor energía usados para
            estimar el ruido.
    """
    if len(y) < n_fft:
        return y  # señal demasiado corta para analizar

    _, _, Z = signal.stft(
        y, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop
    )
    power = np.abs(Z) ** 2  # (frecuencias, cuadros)

    # 1) Estimar ruido con los cuadros de menor energía
    frame_energy = power.sum(axis=0)
    n_noise = max(3, int(np.ceil(len(frame_energy) * noise_percentile / 100)))
    quiet = np.argsort(frame_energy)[:n_noise]
    noise_power = power[:, quiet].mean(axis=1, keepdims=True)

    # 2) Resta con piso espectral
    clean_power = np.maximum(power - alpha * noise_power, beta * power)

    # 3) Ganancia aplicada sobre la STFT original (se conserva la fase)
    gain = np.sqrt(clean_power / np.maximum(power, 1e-12))
    _, y_clean = signal.istft(
        Z * gain, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop
    )

    # La ISTFT puede devolver unas muestras de más: igualar longitud
    y_clean = y_clean[: len(y)]
    if len(y_clean) < len(y):
        y_clean = np.pad(y_clean, (0, len(y) - len(y_clean)))
    return y_clean.astype(np.float32)


def peak_normalize(y: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Normaliza la amplitud para que el valor absoluto máximo sea `peak`."""
    max_val = np.max(np.abs(y))
    if max_val < 1e-8:
        return y  # silencio total: no dividir entre cero
    return (y * (peak / max_val)).astype(np.float32)

def energy_vad(
    y: np.ndarray,
    sr: int = config.TARGET_SR,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    threshold_db: float = -30.0,
    margin_ms: float = 50.0,
) -> np.ndarray:
    """Recorta silencio inicial y final con un VAD basado en energía RMS.

    Un cuadro se considera voz si su RMS está a menos de `threshold_db`
    dB por debajo del cuadro más fuerte. Si no se detecta voz, se devuelve
    la señal original (y se registra una advertencia).
    """
    frame = int(sr * frame_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    if len(y) < frame:
        return y

    rms = librosa.feature.rms(
        y=y, frame_length=frame, hop_length=hop, center=False
    )[0]
    rms_db = 20 * np.log10(np.maximum(rms, 1e-10) / max(rms.max(), 1e-10))
    active = np.where(rms_db > threshold_db)[0]
    if active.size == 0:
        logger.warning("VAD no detectó voz; se conserva la señal completa")
        return y

    margin = int(sr * margin_ms / 1000)
    start = max(0, active[0] * hop - margin)
    end = min(len(y), active[-1] * hop + frame + margin)
    return y[start:end]


def preprocess(y: np.ndarray, sr: int = config.TARGET_SR) -> np.ndarray:
    """Pipeline completo: resta espectral -> normalización -> VAD."""
    y = spectral_subtraction(y, sr)
    y = peak_normalize(y)
    y = energy_vad(y, sr)
    return y

def preprocess_file(path: str | Path) -> np.ndarray:
    """Carga un archivo y le aplica todo el preprocesamiento."""
    return preprocess(load_audio(path))

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    from .data_loader import split_samples

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config.RESULTS_DIR.mkdir(exist_ok=True)

    train = split_samples()["train"]

    # 1) Estadísticas sobre todo el set de entrenamiento
    before, after = [], []
    for s in train:
        y = load_audio(s.path)
        before.append(len(y) / config.TARGET_SR)
        after.append(len(preprocess(y)) / config.TARGET_SR)
    print(f"Duración media antes : {np.mean(before):.3f} s")
    print(f"Duración media después: {np.mean(after):.3f} s")
    print(f"Mín/Máx después      : {min(after):.3f} s / {max(after):.3f} s")

    # 2) Figura de ejemplo para el informe
    sample = train[0]
    y = load_audio(sample.path)
    y_clean = spectral_subtraction(y)
    y_final = preprocess(y)

    fig, axes = plt.subplots(3, 1, figsize=(9, 7))
    for ax, sig, title in zip(
        axes,
        [y, y_clean, y_final],
        ["Original (16 kHz)", "Tras resta espectral", "Normalizada + VAD"],
    ):
        ax.plot(np.arange(len(sig)) / config.TARGET_SR, sig, lw=0.6)
        ax.set_title(title)
        ax.set_ylabel("Amplitud")
    axes[-1].set_xlabel("Tiempo (s)")
    fig.tight_layout()
    out = config.RESULTS_DIR / "preprocess_demo.png"
    fig.savefig(out, dpi=150)
    print(f"Figura guardada en {out}")