"""Valida los MFCC propios contra librosa."""
import librosa
import numpy as np
from scipy import fft as sfft

from src import config, features
from src.data_loader import split_samples
from src.preprocess import preprocess_file


def test_mel_filterbank_matches_librosa() -> float:
    mine = features.mel_filterbank()
    ref = librosa.filters.mel(
        sr=config.TARGET_SR, n_fft=features.N_FFT, n_mels=features.N_MELS,
        fmin=features.FMIN, fmax=features.FMAX, htk=True, norm=None,
    )
    err = float(np.max(np.abs(mine - ref)))
    assert np.allclose(mine, ref, atol=1e-6), f"Banco Mel difiere: {err}"
    return err


def test_mfcc_matches_librosa() -> float:
    y = preprocess_file(split_samples()["train"][0].path).astype(np.float64)
    mine = features.mfcc(y)

    S = librosa.feature.melspectrogram(
        y=features.pre_emphasis(y), sr=config.TARGET_SR,
        n_fft=features.N_FFT, hop_length=features.HOP_LENGTH,
        win_length=features.WIN_LENGTH, window="hamming",
        center=True, pad_mode="constant", power=2.0,
        n_mels=features.N_MELS, fmin=features.FMIN, fmax=features.FMAX,
        htk=True, norm=None,
    )
    db = librosa.power_to_db(S, ref=1.0, amin=1e-10, top_db=None)
    ref = sfft.dct(db, type=2, axis=0, norm="ortho")[: features.N_MFCC].T

    assert mine.shape == ref.shape, f"Formas distintas: {mine.shape} vs {ref.shape}"
    err = float(np.max(np.abs(mine - ref)))
    assert np.allclose(mine, ref, atol=1e-3), f"MFCC difieren: {err}"
    return err


if __name__ == "__main__":
    print(f"Banco Mel  -> error máx vs librosa: {test_mel_filterbank_matches_librosa():.2e}")
    print(f"MFCC       -> error máx vs librosa: {test_mfcc_matches_librosa():.2e}")
    print("OK: la implementación propia coincide con librosa.")