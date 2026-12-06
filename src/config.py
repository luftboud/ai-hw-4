"""Paths, constants and loading of keys from the local .env file."""
from __future__ import annotations

import os
import random
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
IMAGES_DIR = ROOT / "images"
SUBMISSIONS_DIR = ROOT / "submissions"

COMPETITION = "ukrainian-school-math-slm-hw4-ucu-ai-2026"

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}

SEED = 42
VAL_SIZE = 400


def ensure_dirs() -> None:
    for d in (DATA_DIR, RESULTS_DIR, IMAGES_DIR, SUBMISSIONS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise EnvironmentError(f"Environment variable {name} is not set. Add it to {ROOT / '.env'} (see .env.example).")
    return value
