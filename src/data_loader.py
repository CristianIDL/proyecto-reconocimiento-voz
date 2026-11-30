"""Descarga y carga del Free Spoken Digit Dataset (FSDD)."""
from __future__ import annotations

import logging
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from . import config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str
    speaker: str


def download_fsdd(force: bool = False) -> None:
    """Descarga y descomprime FSDD en data/ si aún no existe."""
    if config.FSDD_RECORDINGS.exists() and not force:
        logger.info("FSDD ya existe en %s", config.FSDD_RECORDINGS)
        return
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = config.DATA_DIR / "fsdd.zip"
    logger.info("Descargando FSDD (~30 MB)...")
    urllib.request.urlretrieve(config.FSDD_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(config.DATA_DIR)
    zip_path.unlink()
    logger.info("FSDD listo en %s", config.FSDD_RECORDINGS)


def list_samples() -> list[Sample]:
    """Lista todas las muestras, parseando etiqueta y locutor del nombre."""
    if not config.FSDD_RECORDINGS.exists():
        raise FileNotFoundError(
            "Corpus no encontrado. Ejecuta: python -m src.data_loader"
        )
    samples = []
    for wav in sorted(config.FSDD_RECORDINGS.glob("*.wav")):
        label, speaker, _ = wav.stem.split("_")
        samples.append(Sample(wav, label, speaker))
    return samples


def split_samples() -> dict[str, list[Sample]]:
    """Divide en train/val/test según los locutores de config.SPLIT_SPEAKERS."""
    samples = list_samples()
    return {
        name: [s for s in samples if s.speaker in speakers]
        for name, speakers in config.SPLIT_SPEAKERS.items()
    }


if __name__ == "__main__":
    import librosa

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    download_fsdd()
    splits = split_samples()
    for name, items in splits.items():
        print(f"{name:5s}: {len(items):4d} muestras")
    y, sr = librosa.load(splits["train"][0].path, sr=None)
    print(f"Ejemplo: {splits['train'][0].path.name} -> sr={sr} Hz, "
          f"{len(y)} muestras ({len(y)/sr:.2f} s)")