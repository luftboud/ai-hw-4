"""Competition data: download, column standardization, the fixed validation split and submissions."""
from __future__ import annotations

import ast
import json
import os
import re
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .answers import normalize_answer
from .config import COMPETITION, DATA_DIR, RESULTS_DIR, SEED, SUBMISSIONS_DIR, VAL_SIZE

DATA_FILES = ("train.csv", "test.csv", "sample_submission.csv")
VAL_IDS_PATH = RESULTS_DIR / "val_ids.csv"
CANONICAL_RE = re.compile(r"-?\d+|-?\d+\.\d*[1-9]|-?\d+/\d+")
DEFAULT_ANSWER = "0"

# Standard column name -> possible names in the CSV (case-insensitive).
# If a column is not found on the first run, add its actual name here.
COLUMN_CANDIDATES: dict[str, tuple[str, ...]] = {
    "id": ("id",),
    "problem": ("problem", "statement", "question", "task", "text", "condition"),
    "steps": ("steps", "solution"),
    "answer": ("answer", "target", "label"),
    "hint": ("hint", "hints"),
    "typical_errors": ("typical_errors", "typical_wrong_answers", "wrong_answers", "distractors"),
    "skill": ("skill", "skills", "topic", "category"),
}


def download_data(force: bool = False) -> Path:
    """Downloads the competition files into data/ via the Kaggle API (credentials from .env)."""
    if not force and all((DATA_DIR / f).exists() for f in DATA_FILES):
        return DATA_DIR
    has_legacy = os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")
    if not (has_legacy or os.getenv("KAGGLE_API_TOKEN")):
        raise EnvironmentError("Add KAGGLE_USERNAME and KAGGLE_KEY (or KAGGLE_API_TOKEN) to .env.")

    # Import the package itself: in kaggle>=2.x importing kaggle.api.kaggle_api_extended first
    # causes a circular import. The package creates the client on import.
    import kaggle

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    api = kaggle.api
    api.authenticate()
    api.competition_download_files(COMPETITION, path=str(DATA_DIR), quiet=True)
    for archive in DATA_DIR.glob("*.zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(DATA_DIR)
        archive.unlink()

    missing = [f for f in DATA_FILES if not (DATA_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Files {missing} are missing in {DATA_DIR} after download")
    return DATA_DIR


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    lower = {c.lower().strip(): c for c in df.columns}
    mapping = {}
    for std_name, candidates in COLUMN_CANDIDATES.items():
        for cand in candidates:
            if cand in lower:
                mapping[lower[cand]] = std_name
                break
    return df.rename(columns=mapping)


def _read(name: str, required: tuple[str, ...]) -> pd.DataFrame:
    # dtype=str: answers such as "17,7" or "9/10" must not be converted to float.
    df = pd.read_csv(DATA_DIR / name, dtype=str, keep_default_na=False)
    df = standardize_columns(df)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"{name}: columns {missing} not found. Available: {list(df.columns)}. "
            "Add the actual names to COLUMN_CANDIDATES (src/data.py)."
        )
    return df


def load_train() -> pd.DataFrame:
    return _read("train.csv", ("id", "problem", "answer"))


def load_test() -> pd.DataFrame:
    return _read("test.csv", ("id", "problem"))


def load_sample_submission() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "sample_submission.csv", dtype=str, keep_default_na=False)


def parse_json_list(value) -> list:
    """Parses a JSON (or Python-literal) list stored in a CSV cell; returns [] for empty or invalid cells.

    In train.csv the columns steps, hint and typical_errors are such lists.
    """
    s = str(value).strip() if value is not None else ""
    if not s.startswith("["):
        return []
    for loader in (json.loads, ast.literal_eval):
        try:
            parsed = loader(s)
            return list(parsed) if isinstance(parsed, (list, tuple)) else []
        except (ValueError, SyntaxError, TypeError):
            continue
    return []


def parse_typical_errors(value) -> list[str]:
    """Wrong answers from typical_errors: a list of {"id", "value", "explanation"} objects -> the "value" fields."""
    out = []
    for item in parse_json_list(value):
        v = item.get("value") if isinstance(item, dict) else item
        if v is not None and str(v).strip():
            out.append(str(v).strip())
    return out


def make_val_split(
    train: pd.DataFrame,
    val_size: int = VAL_SIZE,
    seed: int = SEED,
    stratify_col: str = "skill",
) -> list[str]:
    """Returns the ids of validation problems, stratified by skill.

    Skills with a single problem are merged into "_rare", because stratification needs >= 2 examples per class.
    """
    strata = None
    if stratify_col in train.columns:
        counts = train[stratify_col].map(train[stratify_col].value_counts())
        strata = train[stratify_col].where(counts >= 2, "_rare")
        if (strata == "_rare").sum() == 1:
            strata = strata.replace("_rare", strata.value_counts().idxmax())
    _, val = train_test_split(train, test_size=val_size, random_state=seed, stratify=strata)
    return sorted(val["id"].tolist())


def save_val_ids(ids: list[str], path: Path = VAL_IDS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids}).to_csv(path, index=False)


def load_val_ids(path: Path = VAL_IDS_PATH) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run notebooks/01_data_exploration.ipynb first.")
    return pd.read_csv(path, dtype=str)["id"].tolist()


def split_train_val(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Splits train into (train_part, val) using the saved val_ids.csv."""
    val_ids = set(load_val_ids())
    is_val = train["id"].isin(val_ids)
    if is_val.sum() != len(val_ids):
        raise ValueError("Some ids from val_ids.csv are missing in train.csv.")
    return train[~is_val].reset_index(drop=True), train[is_val].reset_index(drop=True)


# ---------------------------------------------------------------- submissions

def validate_submission(sub: pd.DataFrame, sample: pd.DataFrame) -> None:
    assert list(sub.columns) == ["id", "answer"], f"Columns must be id, answer, got {list(sub.columns)}"
    assert len(sub) == len(sample), f"Got {len(sub)} rows, expected {len(sample)}"
    assert sub["id"].is_unique, "Duplicate ids"
    assert sub["id"].tolist() == sample["id"].tolist(), "Id order does not match sample_submission.csv"
    bad = sub.loc[~sub["answer"].map(lambda a: bool(CANONICAL_RE.fullmatch(str(a)))), "answer"]
    assert bad.empty, f"Non-canonical answers: {bad.head().tolist()}"


def make_submission(predictions: pd.DataFrame, name: str, out_dir: Path = SUBMISSIONS_DIR) -> Path:
    """predictions: columns id and pred. The order comes from sample_submission.csv, missing answers -> "0"."""
    sample = load_sample_submission()
    merged = sample[["id"]].merge(predictions[["id", "pred"]], on="id", how="left")
    merged["answer"] = merged["pred"].map(normalize_answer).fillna(DEFAULT_ANSWER)
    sub = merged[["id", "answer"]]
    validate_submission(sub, sample)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    sub.to_csv(path, index=False)
    n_default = int(merged["pred"].map(normalize_answer).isna().sum())
    print(f"Saved {path} ({len(sub)} rows, missing answers -> '0': {n_default})")
    return path
