"""Evaluación en test: accuracy, WER, matrices de confusión y tabla comparativa."""
from __future__ import annotations

import json
import logging

import matplotlib.pyplot as plt
import numpy as np

from . import config
from .dataset import load_split
from .train_hmm import load_models, predict_split
from .train_nn import load_model, predict_vectors

logger = logging.getLogger(__name__)


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Distancia de Levenshtein (sustituciones + borrados + inserciones)."""
    d = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=int)
    d[:, 0] = np.arange(len(ref) + 1)
    d[0, :] = np.arange(len(hyp) + 1)
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + cost)
    return int(d[-1, -1])


def wer(refs: np.ndarray, hyps: np.ndarray) -> float:
    """WER global: errores totales / palabras de referencia totales."""
    errors = sum(edit_distance([r], [h]) for r, h in zip(refs, hyps))
    return errors / len(refs)


def confusion_matrix(refs: np.ndarray, hyps: np.ndarray) -> np.ndarray:
    idx = {l: i for i, l in enumerate(config.LABELS)}
    cm = np.zeros((len(idx), len(idx)), dtype=int)
    for r, h in zip(refs, hyps):
        cm[idx[r], idx[h]] += 1
    return cm


def plot_confusion(cm: np.ndarray, title: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(config.LABELS)), config.LABELS)
    ax.set_yticks(range(len(config.LABELS)), config.LABELS)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title(title)
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / filename, dpi=150)
    plt.close(fig)


def top_confusions(cm: np.ndarray, k: int = 3) -> list[tuple[str, str, int]]:
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(off, axis=None)[::-1][:k]
    return [(config.LABELS[i // 10], config.LABELS[i % 10], int(off.flat[i])) for i in flat]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    test = load_split("test")

    preds = {}
    preds["GMM-HMM"] = predict_split(load_models(), test)
    mlp, mean, std = load_model()
    preds["MLP"], _ = predict_vectors(mlp, mean, std, test.vecs)

    rows = {}
    for name, hyp in preds.items():
        acc = float(np.mean(hyp == test.labels))
        w = wer(test.labels, hyp)
        cm = confusion_matrix(test.labels, hyp)
        plot_confusion(cm, f"{name} (test)", f"confusion_{name.lower().replace('-', '_')}.png")
        rows[name] = {"accuracy": acc, "wer": w, "top_confusions": top_confusions(cm)}

    print(f"\n{'Modelo':10s} {'Accuracy':>10s} {'WER':>8s}")
    for name, r in rows.items():
        print(f"{name:10s} {r['accuracy']:>10.2%} {r['wer']:>8.2%}")
    for name, r in rows.items():
        print(f"\nConfusiones principales {name} (real -> predicho, n):")
        for real, pred, n in r["top_confusions"]:
            print(f"  {real} -> {pred}: {n}")

    with open(config.RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"\nMétricas guardadas en {config.RESULTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()