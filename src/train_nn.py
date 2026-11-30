"""Modelo B: MLP en PyTorch sobre vectores fijos (media + std de MFCC)."""
from __future__ import annotations

import argparse
import copy
import logging
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from . import config
from .dataset import load_split

logger = logging.getLogger(__name__)

MODEL_PATH = config.MODELS_DIR / "mlp_256_dropout.pt"
LABEL_TO_IDX = {l: i for i, l in enumerate(config.LABELS)}


class MLP(nn.Module):
    """Perceptrón multicapa: in -> h -> h/2 -> n_clases."""

    def __init__(self, in_dim: int = 78, hidden: int = 128, n_classes: int = 10,
                 dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def encode(labels: np.ndarray) -> torch.Tensor:
    return torch.tensor([LABEL_TO_IDX[l] for l in labels], dtype=torch.long)


def predict_vectors(model: MLP, mean: torch.Tensor, std: torch.Tensor,
                    X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (etiquetas predichas como str, probabilidades softmax)."""
    model.eval()
    x = (torch.tensor(X, dtype=torch.float32) - mean) / std
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1).numpy()
    return np.array([config.LABELS[i] for i in probs.argmax(axis=1)]), probs


def save_model(model: MLP, mean: torch.Tensor, std: torch.Tensor,
               hidden: int, dropout: float) -> None:
    config.MODELS_DIR.mkdir(exist_ok=True)
    torch.save({"state": model.state_dict(), "mean": mean, "std": std,
                "hidden": hidden, "dropout": dropout}, MODEL_PATH)


def load_model() -> tuple[MLP, torch.Tensor, torch.Tensor]:
    ckpt = torch.load(MODEL_PATH, weights_only=True)
    model = MLP(hidden=ckpt["hidden"], dropout=ckpt["dropout"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, ckpt["mean"], ckpt["std"]


def plot_curves(history: dict[str, list[float]]) -> None:
    config.RESULTS_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"], label="val")
    axes[0].set_title("Pérdida (entropía cruzada)")
    axes[1].plot(history["val_acc"], color="tab:green")
    axes[1].set_title("Accuracy de validación")
    for ax in axes:
        ax.set_xlabel("Época")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    out = config.RESULTS_DIR / "mlp_curves.png"
    fig.savefig(out, dpi=150)
    print(f"Curvas guardadas en {out}")


def train(args: argparse.Namespace) -> None:
    config.set_seed()
    tr, va = load_split("train"), load_split("val")

    mean = torch.tensor(tr.vecs.mean(axis=0), dtype=torch.float32)
    std = torch.tensor(tr.vecs.std(axis=0) + 1e-8, dtype=torch.float32)
    Xtr = (torch.tensor(tr.vecs, dtype=torch.float32) - mean) / std
    Xva = (torch.tensor(va.vecs, dtype=torch.float32) - mean) / std
    ytr, yva = encode(tr.labels), encode(va.labels)

    model = MLP(hidden=args.hidden, dropout=args.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(config.SEED)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_loss, best_state, wait = float("inf"), None, 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        running = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            running += loss.item() * len(idx)

        model.eval()
        with torch.no_grad():
            logits = model(Xva)
            val_loss = loss_fn(logits, yva).item()
            val_acc = (logits.argmax(1) == yva).float().mean().item()
        history["train_loss"].append(running / len(Xtr))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_loss < best_loss:
            best_loss, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= args.patience:
                print(f"Early stopping en la época {epoch}")
                break

    model.load_state_dict(best_state)
    _, probs = predict_vectors(model, mean, std, va.vecs)
    final_acc = float(np.mean(probs.argmax(1) == yva.numpy()))
    print(f"Entrenamiento: {time.time() - t0:.1f} s")
    print(f"Oculta={args.hidden}, dropout={args.dropout} -> "
          f"accuracy en validación: {final_acc:.3%}")

    save_model(model, mean, std, args.hidden, args.dropout)
    print(f"Modelo guardado en {MODEL_PATH}")
    plot_curves(history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena el MLP")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=15)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train(parser.parse_args())