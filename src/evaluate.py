"""Metrics: accuracy, per-skill accuracy, a log of all experiments."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import RESULTS_DIR
from .answers import normalize_answer, value_of

METRICS_PATH = RESULTS_DIR / "metrics.csv"


def add_correctness(results: pd.DataFrame) -> pd.DataFrame:
    """Adds the columns correct (exact match of canonical strings) and value_match (match by value).

    The difference between them is format errors (e.g. 0.5 instead of 1/2), which the competition metric counts as wrong.
    """
    out = results.copy()
    gold = out["gold"].map(normalize_answer)
    pred = out["pred"].map(normalize_answer)
    out["correct"] = [p is not None and p == g for p, g in zip(pred, gold)]
    out["value_match"] = [
        p is not None and g is not None and value_of(p) == value_of(g) for p, g in zip(pred, gold)
    ]
    return out


def summarize(results: pd.DataFrame) -> dict:
    s = {
        "n": len(results),
        "accuracy": float(results["correct"].mean()),
        "value_accuracy": float(results["value_match"].mean()),
        "no_answer_rate": float(results["pred"].isna().mean()),
    }
    if "finish_reason" in results:
        s["truncated_rate"] = float((results["finish_reason"] == "length").mean())
    return s


def accuracy_by(results: pd.DataFrame, by: str = "skill") -> pd.DataFrame:
    """Accuracy per group, from worst to best."""
    return (
        results.groupby(by)["correct"]
        .agg(n="size", accuracy="mean")
        .sort_values(["accuracy", "n"], ascending=[True, False])
    )


def log_metrics(row: dict, path: Path = METRICS_PATH) -> None:
    """Appends a row to results/metrics.csv: one row = one run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), **row}
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def load_metrics(path: Path = METRICS_PATH) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()
