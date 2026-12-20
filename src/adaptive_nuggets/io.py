"""Loading and saving: nugget banks, leaderboards and the per-nugget grade table.

Everything here is plain JSON/text parsing so the analysis code does not need the
LLM stack installed.

Grade table (one row per response x nugget), stored as JSONL:
    track, topic_id, run_id, nugget_id, position, question, grade, [reasoning, confidence, model]
`position` is the nugget's 0-based index in the bank, i.e. PrefNugget's discovery order.
"""

from __future__ import annotations

import gzip
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

ALL = "all"  # topic id of the per-run aggregate row in leaderboards


# ----------------------------------------------------------------------------
# Nugget banks
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Nugget:
    nugget_id: str
    question: str
    position: int


def load_banks(path: str | Path) -> "OrderedDict[str, List[Nugget]]":
    """Load a *.nuggets.jsonl file -> {topic_id: [Nugget, ...] in discovery order}.

    The nugget id matches what the starterkit uses when grading
    (question_id, or the question text if there is no id).
    """
    banks: "OrderedDict[str, List[Nugget]]" = OrderedDict()
    for line in _open_text(path):
        if not line.strip():
            continue
        d = json.loads(line)
        nuggets = []
        for i, (key, q) in enumerate(d["nugget_bank"].items()):
            question = q.get("question", key)
            nuggets.append(Nugget(q.get("question_id") or question, question, i))
        banks[str(d["query_id"])] = nuggets
    return banks


# ----------------------------------------------------------------------------
# Leaderboards
# ----------------------------------------------------------------------------

def load_leaderboard(path: str | Path, fmt: str = "auto") -> pd.DataFrame:
    """Load a 4-column leaderboard -> DataFrame[run_id, topic_id, measure, value].

    fmt: "tot" (run measure topic value; judge outputs), "ir_measures"
    (run topic measure value; truth files, often with a header), or "auto".
    """
    rows = []
    for line in _open_text(path):
        parts = line.split()
        if len(parts) != 4:
            continue
        rows.append(parts)
    if not rows:
        raise ValueError(f"No 4-column rows in {path}")
    if rows[0][0] in ("run_id", "run", "runid"):  # header
        header = [h.lower() for h in rows[0]]
        rows = rows[1:]
        if fmt == "auto":
            fmt = "ir_measures" if header[1] in ("query_id", "topic_id", "qid", "topic") else "tot"
    if fmt == "auto":
        fmt = _guess_format(rows)
    if fmt == "tot":
        df = pd.DataFrame(rows, columns=["run_id", "measure", "topic_id", "value"])
    elif fmt == "ir_measures":
        df = pd.DataFrame(rows, columns=["run_id", "topic_id", "measure", "value"])
    else:
        raise ValueError(f"unknown leaderboard format {fmt!r}")
    df["value"] = df["value"].astype(float)
    df["topic_id"] = df["topic_id"].astype(str)
    return df[["run_id", "topic_id", "measure", "value"]]


def _guess_format(rows: List[List[str]]) -> str:
    # measures are usually upper/lower-case words; topic ids are often numeric or 'all'
    col1 = {r[1] for r in rows}
    col2 = {r[2] for r in rows}
    if ALL in col2 or all(c.isdigit() for c in col2 - {ALL}):
        return "tot"
    if ALL in col1 or all(c.isdigit() for c in col1 - {ALL}):
        return "ir_measures"
    return "tot" if len(col1) < len(col2) else "ir_measures"


def system_scores(lb: pd.DataFrame, measure: str, use_all_row: bool = True) -> pd.Series:
    """Per-run system score for one measure: the 'all' row if present, else the topic mean."""
    sub = lb[lb["measure"] == measure]
    if sub.empty:
        raise KeyError(f"measure {measure!r} not in leaderboard; have {sorted(lb['measure'].unique())}")
    if use_all_row and (sub["topic_id"] == ALL).any():
        return sub[sub["topic_id"] == ALL].set_index("run_id")["value"].sort_index()
    return sub[sub["topic_id"] != ALL].groupby("run_id")["value"].mean().sort_index()


def per_topic_scores(lb: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Matrix run_id x topic_id for one measure (topic rows only)."""
    sub = lb[(lb["measure"] == measure) & (lb["topic_id"] != ALL)]
    return sub.pivot_table(index="run_id", columns="topic_id", values="value", aggfunc="first")


def write_leaderboard_tot(scores: pd.DataFrame, path: str | Path) -> None:
    """Write DataFrame[run_id, topic_id, measure, value] (with 'all' rows) in tot order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in scores.itertuples(index=False):
            f.write(f"{r.run_id}\t{r.measure}\t{r.topic_id}\t{r.value}\n")


# ----------------------------------------------------------------------------
# Grade table
# ----------------------------------------------------------------------------

GRADE_COLUMNS = ["track", "topic_id", "run_id", "nugget_id", "position", "question", "grade"]


def load_grades(paths: str | Path | Iterable[str | Path]) -> pd.DataFrame:
    """Load one or more *.grades.jsonl(.gz) files into a DataFrame."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    frames = []
    for p in paths:
        recs = [json.loads(l) for l in _open_text(p) if l.strip()]
        frames.append(pd.DataFrame.from_records(recs))
    df = pd.concat(frames, ignore_index=True)
    missing = set(GRADE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"grade table missing columns {missing}")
    df["topic_id"] = df["topic_id"].astype(str)
    df["grade"] = df["grade"].astype(int)
    df["position"] = df["position"].astype(int)
    dupes = df.duplicated(["track", "topic_id", "run_id", "nugget_id"], keep="last")
    if dupes.any():  # a re-run appended newer grades; keep the latest
        df = df[~dupes]
    return df.reset_index(drop=True)


def append_grades(records: Iterable[dict], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def grade_tensor(grades: pd.DataFrame, topic_id: str) -> pd.DataFrame:
    """For one topic: matrix run_id x nugget_id (columns in discovery order)."""
    sub = grades[grades["topic_id"] == str(topic_id)]
    order = sub.drop_duplicates("nugget_id").sort_values("position")["nugget_id"].tolist()
    m = sub.pivot_table(index="run_id", columns="nugget_id", values="grade", aggfunc="last")
    return m[order]


# ----------------------------------------------------------------------------

def _open_text(path: str | Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")
