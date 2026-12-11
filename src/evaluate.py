"""Metrics, the experiment log and error analysis."""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import RESULTS_DIR
from .answers import normalize_answer, value_of
from .data import parse_typical_errors

METRICS_PATH = RESULTS_DIR / "metrics.csv"
PROMPTING_DIR = RESULTS_DIR / "prompting"
ERROR_CATEGORIES = ["correct", "format", "typical_error", "exec_error", "truncated", "no_answer", "other"]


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
    # Runs log different fields (e.g. exec_fail_rate only for PoT), so the file is rewritten with the union of columns.
    df = pd.concat([load_metrics(path), pd.DataFrame([row])], ignore_index=True)
    df.to_csv(path, index=False)


def load_metrics(path: Path = METRICS_PATH) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def latest_metrics(split: str = "val") -> pd.DataFrame:
    """The last logged row for every (model, run) on the given split."""
    m = load_metrics()
    if m.empty:
        return m
    return m[m["split"] == split].drop_duplicates(["model", "run"], keep="last").reset_index(drop=True)


# ---------------------------------------------------------------- error analysis

def load_runs(split: str = "val", directory: Path = PROMPTING_DIR) -> dict[str, pd.DataFrame]:
    """Reads saved runs as {"<model>/<run>": DataFrame}. File names: <model>_<run>_<split>.csv."""
    runs = {}
    for path in sorted(directory.glob(f"*_{split}.csv")):
        model, run = path.stem[: -len(split) - 1].split("_", 1)
        runs[f"{model}/{run}"] = pd.read_csv(path, dtype={"id": str, "pred": str, "gold": str, "skill": str})
    return runs


def typical_error_map(df: pd.DataFrame) -> dict[str, set[str]]:
    """id -> set of canonical typical wrong answers."""
    if "typical_errors" not in df.columns:
        return {}
    return {
        i: {a for a in map(normalize_answer, parse_typical_errors(v)) if a is not None}
        for i, v in zip(df["id"], df["typical_errors"])
    }


def categorize_errors(results: pd.DataFrame, typical: dict[str, set[str]] | None = None) -> pd.Series:
    """One category per problem, checked in the order of ERROR_CATEGORIES."""
    typical = typical or {}

    def category(row) -> str:
        if row["correct"]:
            return "correct"
        truncated = row.get("finish_reason") == "length"
        if pd.isna(row["pred"]):
            if isinstance(row.get("exec_error"), str):
                return "exec_error"
            return "truncated" if truncated else "no_answer"
        if row["value_match"]:
            return "format"
        if row["pred"] in typical.get(row["id"], set()):
            return "typical_error"
        return "truncated" if truncated else "other"

    return results.apply(category, axis=1)


def runs_table(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Accuracy and related rates for every run, best first."""
    rows = [{"model": k.split("/")[0], "run": k.split("/")[1], **summarize(r)} for k, r in runs.items()]
    return pd.DataFrame(rows).sort_values("accuracy", ascending=False).reset_index(drop=True)


def skill_matrix(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Skill x run accuracy, the weakest skills (by mean accuracy) first."""
    m = pd.concat({k: r.groupby("skill")["correct"].mean() for k, r in runs.items()}, axis=1)
    return m.loc[m.mean(axis=1).sort_values().index]


def error_breakdown(runs: dict[str, pd.DataFrame], typical: dict[str, set[str]]) -> pd.DataFrame:
    """Share of each error category for every run (rows: runs, columns: categories)."""
    table = pd.concat(
        {k: categorize_errors(r, typical).value_counts(normalize=True) for k, r in runs.items()}, axis=1
    ).T.fillna(0.0)
    return table[[c for c in ERROR_CATEGORIES if c in table.columns]]


# ---------------------------------------------------------------- voting

def majority_vote(answers: list) -> tuple[str | None, float]:
    """Most frequent non-empty answer and its share among all samples. Ties go to the earliest sample."""
    valid = [a for a in answers if a is not None and a == a]  # a == a filters NaN
    if not valid:
        return None, 0.0
    answer, count = Counter(valid).most_common(1)[0]
    return answer, count / len(answers)


def vote_runs(runs: list[pd.DataFrame]) -> pd.DataFrame:
    """Majority vote over the saved samples of several runs (any models), without saving or logging.

    Used to try combinations on val for free; returns id, pred, agreement, gold, correct, value_match.
    """
    base = runs[0][["id", "gold"] + (["skill"] if "skill" in runs[0].columns else [])].copy()
    by_id = [r.set_index("id")["samples"].map(json.loads) for r in runs]
    votes = [majority_vote(sum((s[i] for s in by_id), [])) for i in base["id"]]
    base["pred"] = [v[0] for v in votes]
    base["agreement"] = [round(v[1], 3) for v in votes]
    return add_correctness(base)


def exec_error_table(runs: dict[str, pd.DataFrame], top: int = 6) -> pd.DataFrame:
    """Most frequent code execution errors (first sample of every problem) for runs that execute code."""
    rows = {}
    for k, r in runs.items():
        if "exec_error" not in r.columns:
            continue
        msgs = r["exec_error"].dropna().astype(str).str.split(":").str[0]
        rows[k] = msgs.value_counts().head(top)
    return pd.DataFrame(rows).fillna(0).astype(int)

