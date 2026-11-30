"""Construcción (con caché) de características por partición train/val/test."""
from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

from . import config, features
from .data_loader import split_samples
from .preprocess import preprocess_file

CACHE_DIR = config.DATA_DIR / "cache"


@dataclass
class SplitData:
    seqs: list[np.ndarray]   # secuencias (T, 39) para el GMM-HMM
    vecs: np.ndarray         # vectores (N, 78) para el MLP
    labels: np.ndarray       # etiquetas como str, forma (N,)
    paths: list[str]


def load_split(name: str, use_cache: bool = True) -> SplitData:
    """Devuelve las características de la partición `name`.

    La caché se guarda como dict simple (no como clase) para que siga siendo
    legible sin importar desde qué módulo se ejecute. Si cambias el
    preprocesamiento o las características, borra data/cache/.
    """
    cache = CACHE_DIR / f"{name}.pkl"
    if use_cache and cache.exists():
        with open(cache, "rb") as f:
            d = pickle.load(f)
        return SplitData(**d)

    seqs, vecs, labels, paths = [], [], [], []
    for s in tqdm(split_samples()[name], desc=f"Características [{name}]"):
        y = preprocess_file(s.path)
        seqs.append(features.extract_sequence(y))
        vecs.append(features.extract_vector(y))
        labels.append(s.label)
        paths.append(str(s.path))

    d = dict(seqs=seqs, vecs=np.array(vecs), labels=np.array(labels), paths=paths)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(d, f)
    return SplitData(**d)


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        data = load_split(split)
        print(f"{split:5s}: {len(data.seqs)} audios | vectores {data.vecs.shape}")