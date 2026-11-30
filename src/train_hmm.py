"""Modelo A: un GMM-HMM izquierda-a-derecha por palabra (hmmlearn)."""
from __future__ import annotations

import argparse
import logging
import pickle
import time

import numpy as np
from hmmlearn import hmm

from . import config
from .dataset import SplitData, load_split

logging.getLogger("hmmlearn").setLevel(logging.ERROR)  # silencia avisos de convergencia
logger = logging.getLogger(__name__)

MODEL_PATH = config.MODELS_DIR / "hmm_6_1.pkl"


def left_to_right(n_states: int, self_prob: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    """Inicio y transiciones de un HMM Bakis: cada estado se repite o avanza."""
    start = np.zeros(n_states)
    start[0] = 1.0
    trans = np.zeros((n_states, n_states))
    for i in range(n_states - 1):
        trans[i, i] = self_prob
        trans[i, i + 1] = 1.0 - self_prob
    trans[-1, -1] = 1.0
    return start, trans


def train_word_model(
    seqs: list[np.ndarray], n_states: int, n_mix: int, seed: int = config.SEED
) -> hmm.GMMHMM:
    """Entrena un GMM-HMM con Baum-Welch sobre las secuencias de una palabra."""
    model = hmm.GMMHMM(
        n_components=n_states,
        n_mix=n_mix,
        covariance_type="diag",
        n_iter=25,
        min_covar=1e-2,
        init_params="mcw",   # NO se reinicializan startprob ni transmat
        params="stmcw",      # pero sí se reestiman (los ceros se conservan)
        random_state=seed,
    )
    model.startprob_, model.transmat_ = left_to_right(n_states)
    model.fit(np.vstack(seqs), lengths=[len(s) for s in seqs])
    return model


def train_all(
    train: SplitData, n_states: int, n_mix: int
) -> dict[str, hmm.GMMHMM]:
    models = {}
    for label in config.LABELS:
        seqs = [s for s, l in zip(train.seqs, train.labels) if l == label]
        t0 = time.time()
        models[label] = train_word_model(seqs, n_states, n_mix)
        logger.info("Dígito %s: %d secuencias, %.1f s", label, len(seqs), time.time() - t0)
    return models


def predict_sequence(models: dict[str, hmm.GMMHMM], seq: np.ndarray) -> tuple[str, dict[str, float]]:
    """Devuelve la etiqueta de máxima verosimilitud y el log-score de cada modelo."""
    scores = {}
    for label, model in models.items():
        try:
            scores[label] = float(model.score(seq))
        except ValueError:
            scores[label] = -np.inf
    return max(scores, key=scores.get), scores


def predict_split(models: dict[str, hmm.GMMHMM], data: SplitData) -> np.ndarray:
    return np.array([predict_sequence(models, s)[0] for s in data.seqs])


def save_models(models: dict, n_states: int, n_mix: int) -> None:
    config.MODELS_DIR.mkdir(exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"models": models, "n_states": n_states, "n_mix": n_mix}, f)


def load_models() -> dict[str, hmm.GMMHMM]:
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)["models"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena el GMM-HMM por palabra")
    parser.add_argument("--states", type=int, default=5, help="estados por HMM")
    parser.add_argument("--mix", type=int, default=2, help="gaussianas por estado")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config.set_seed()

    train, val = load_split("train"), load_split("val")
    t0 = time.time()
    models = train_all(train, args.states, args.mix)
    print(f"Entrenamiento total: {time.time() - t0:.1f} s")

    val_pred = predict_split(models, val)
    val_acc = float(np.mean(val_pred == val.labels))
    print(f"Estados={args.states}, mezclas={args.mix} -> accuracy en validación: {val_acc:.3%}")

    save_models(models, args.states, args.mix)
    print(f"Modelos guardados en {MODEL_PATH}")