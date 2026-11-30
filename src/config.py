"""Configuración global del proyecto."""
from pathlib import Path
import random
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

FSDD_URL = (
    "https://github.com/Jakobovski/free-spoken-digit-dataset/"
    "archive/refs/heads/master.zip"
)
FSDD_RECORDINGS = DATA_DIR / "free-spoken-digit-dataset-master" / "recordings"

SEED = 42
TARGET_SR = 16_000

# Vocabulario: dígitos 0-9 (10 clases)
LABELS = [str(d) for d in range(10)]

# Split por locutor: ningún locutor de test aparece en entrenamiento.
SPLIT_SPEAKERS = {
    "train": ["jackson", "nicolas", "theo", "yweweler"],
    "val": ["george"],
    "test": ["lucas"],
}


def set_seed(seed: int = SEED) -> None:
    """Fija semillas para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass