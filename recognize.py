"""Reconocimiento de un audio desconocido.

Uso:
    python recognize.py --audio ruta.wav
    python recognize.py --audio ruta.wav --model hmm
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from src import config, features
from src.preprocess import preprocess_file

logger = logging.getLogger(__name__)


def _softmax(scores: np.ndarray) -> np.ndarray:
    z = scores - scores.max()
    e = np.exp(z)
    return e / e.sum()


def recognize_hmm(y: np.ndarray) -> tuple[str, dict[str, float]]:
    from src.train_hmm import load_models, predict_sequence

    models = load_models()
    label, scores = predict_sequence(models, features.extract_sequence(y))
    vals = np.array([scores[l] for l in config.LABELS])
    if not np.isfinite(vals).any():
        return label, {l: 0.0 for l in config.LABELS}
    vals = np.where(np.isfinite(vals), vals, vals[np.isfinite(vals)].min() - 1e3)
    probs = _softmax(vals)
    return label, {l: float(p) for l, p in zip(config.LABELS, probs)}


def recognize_mlp(y: np.ndarray) -> tuple[str, dict[str, float]]:
    from src.train_nn import load_model, predict_vectors

    model, mean, std = load_model()
    labels, probs = predict_vectors(model, mean, std, features.extract_vector(y)[None, :])
    return str(labels[0]), {l: float(p) for l, p in zip(config.LABELS, probs[0])}


def main() -> int:
    parser = argparse.ArgumentParser(description="Reconoce un dígito (0-9) en un WAV")
    parser.add_argument("--audio", required=True, type=Path, help="ruta al archivo .wav")
    parser.add_argument("--model", choices=["hmm", "mlp", "both"], default="both")
    parser.add_argument("--top", type=int, default=3, help="alternativas a mostrar")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not args.audio.is_file():
        print(f"Error: no existe el archivo {args.audio}", file=sys.stderr)
        return 1
    try:
        y = preprocess_file(args.audio)
    except Exception as e:  # formato no soportado, archivo corrupto, etc.
        print(f"Error al leer el audio: {e}", file=sys.stderr)
        return 1
    if len(y) < 400:
        print("Error: el audio es demasiado corto.", file=sys.stderr)
        return 1

    runners = {"hmm": ("GMM-HMM", recognize_hmm), "mlp": ("MLP", recognize_mlp)}
    chosen = ["hmm", "mlp"] if args.model == "both" else [args.model]

    print(f"Audio: {args.audio.name} ({len(y) / config.TARGET_SR:.2f} s tras VAD)")
    for key in chosen:
        name, fn = runners[key]
        try:
            label, probs = fn(y)
        except FileNotFoundError as e:
            print(f"{name}: falta el modelo entrenado ({e.filename})", file=sys.stderr)
            continue
        top = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[: args.top]
        alts = ", ".join(f"{l} ({p:.1%})" for l, p in top)
        print(f"{name:8s} -> dígito {label}   [{alts}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())