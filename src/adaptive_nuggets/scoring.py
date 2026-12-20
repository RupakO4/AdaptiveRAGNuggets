"""Score any subset of nuggets from the stored grades — no LLM calls.

Matches the starterkit's aggregation (judges/shared/rubric_common.py,
`compute_nugget_aggregates`) for a bank restricted to the selected nuggets:

    AVG_GRADE       = mean grade over the selected nuggets
    MAX_GRADE       = max grade over the selected nuggets
    NUGGET_COVERAGE = fraction of selected nuggets with grade >= threshold (paper: 4)
    COVERED_COUNT   = number of selected nuggets with grade >= threshold

System score = mean over topics (the leaderboard's 'all' row). A run with no
response for a topic gets 0 for that topic (like the starterkit's fix_aggregate).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .io import ALL

MEASURES = ("AVG_GRADE", "MAX_GRADE", "NUGGET_COVERAGE", "COVERED_COUNT")
Selection = Mapping[str, Sequence[int]]  # topic_id -> column indices (positions in discovery order)


@dataclass
class TopicGrades:
    topic_id: str
    runs: List[str]
    nugget_ids: List[str]          # discovery order
    questions: List[str]
    G: np.ndarray                  # runs x nuggets, float, NaN = not graded

    @property
    def n_nuggets(self) -> int:
        return len(self.nugget_ids)


@dataclass
class GradeCube:
    """All grades of one track, organised per topic for fast subset scoring."""
    track: str
    runs: List[str]
    topics: Dict[str, TopicGrades] = field(default_factory=dict)

    @classmethod
    def from_grades(cls, grades: pd.DataFrame, track: Optional[str] = None) -> "GradeCube":
        if track is not None:
            grades = grades[grades["track"] == track]
        tracks = grades["track"].unique()
        if len(tracks) != 1:
            raise ValueError(f"expected one track, got {list(tracks)}; pass track=")
        runs = sorted(grades["run_id"].unique())
        cube = cls(track=str(tracks[0]), runs=runs)
        for topic, sub in grades.groupby("topic_id", sort=True):
            nug = sub.drop_duplicates("nugget_id").sort_values("position")
            m = sub.pivot_table(index="run_id", columns="nugget_id", values="grade", aggfunc="last")
            m = m.reindex(columns=nug["nugget_id"].tolist())
            t_runs = sorted(m.index)
            m = m.loc[t_runs]
            cube.topics[str(topic)] = TopicGrades(str(topic), t_runs, nug["nugget_id"].tolist(),
                                                  nug["question"].tolist(), m.to_numpy(dtype=float))
        return cube

    @property
    def topic_ids(self) -> List[str]:
        return list(self.topics)

    def full_selection(self) -> Dict[str, np.ndarray]:
        return {t: np.arange(tg.n_nuggets) for t, tg in self.topics.items()}

    def n_missing(self) -> int:
        """Ungraded (response, nugget) cells among responses that exist."""
        return int(sum(np.isnan(tg.G).sum() for tg in self.topics.values()))

    def missing_responses(self) -> Dict[str, int]:
        """run -> number of topics it has no response for. Those topics score 0 for
        the run (like the starterkit's fix_aggregate), which lowers its system score
        whatever the bank size. Responses that exist but are empty are graded (all 0) and
        are not counted here. In the paper's eval files RAGTIME run 'yew' scores 0 on every
        topic and five DRAGUN runs score 0 on 25 of 30 topics: check which case applies
        once the TREC responses are in hand."""
        out = {}
        for r in self.runs:
            n = sum(r not in tg.runs for tg in self.topics.values())
            if n:
                out[r] = n
        return out

    def complete_runs(self) -> List[str]:
        miss = self.missing_responses()
        return [r for r in self.runs if r not in miss]


def topic_scores(tg: TopicGrades, cols: Sequence[int], measure: str, threshold: int = 4) -> np.ndarray:
    """Per-run score of one topic using the selected nugget columns."""
    cols = np.asarray(cols, dtype=int)
    if cols.size == 0:
        return np.zeros(len(tg.runs))
    X = tg.G[:, cols]
    with np.errstate(all="ignore"):
        if measure == "AVG_GRADE":
            # starterkit divides by bank size, ungraded counts as 0
            return np.nan_to_num(X, nan=0.0).sum(axis=1) / cols.size
        if measure == "MAX_GRADE":
            return np.nan_to_num(np.nanmax(np.where(np.isnan(X), -np.inf, X), axis=1), neginf=0.0)
        covered = (np.nan_to_num(X, nan=-1) >= threshold).sum(axis=1)
        if measure == "COVERED_COUNT":
            return covered.astype(float)
        if measure == "NUGGET_COVERAGE":
            return covered / cols.size
    raise ValueError(f"unknown measure {measure}")


def score_array(cube: GradeCube, selection: Selection, measure: str, threshold: int = 4) -> np.ndarray:
    """Fast path: (n_runs x n_topics) numpy array, topics in selection order."""
    if not hasattr(cube, "_run_rows"):
        pos = {r: i for i, r in enumerate(cube.runs)}
        cube._run_rows = {t: np.array([pos[r] for r in tg.runs]) for t, tg in cube.topics.items()}
    out = np.zeros((len(cube.runs), len(selection)))
    for j, (t, cols) in enumerate(selection.items()):
        out[cube._run_rows[t], j] = topic_scores(cube.topics[t], cols, measure, threshold)
    return out


def score_matrix(cube: GradeCube, selection: Selection, measure: str, threshold: int = 4) -> pd.DataFrame:
    """run x topic matrix of scores for a selection (missing responses -> 0)."""
    return pd.DataFrame(score_array(cube, selection, measure, threshold), index=cube.runs, columns=list(selection))


def system_scores(cube: GradeCube, selection: Selection, measure: str, threshold: int = 4) -> pd.Series:
    """Per-run system score = mean over topics."""
    return score_matrix(cube, selection, measure, threshold).mean(axis=1)


def leaderboard(cube: GradeCube, selection: Selection, measures: Iterable[str] = MEASURES,
                threshold: int = 4) -> pd.DataFrame:
    """Full leaderboard (topic rows + 'all' rows) for a selection, like the judge's eval.txt."""
    rows = []
    for m in measures:
        sm = score_matrix(cube, selection, m, threshold)
        for run in sm.index:
            for t in sm.columns:
                rows.append((run, t, m, float(sm.at[run, t])))
            rows.append((run, ALL, m, float(sm.loc[run].mean())))
    return pd.DataFrame(rows, columns=["run_id", "topic_id", "measure", "value"])


def grading_cost(cube: GradeCube, selection: Selection) -> int:
    """LLM grading calls needed to evaluate the track's responses with this bank."""
    return int(sum(len(cube.topics[t].runs) * len(cols) for t, cols in selection.items()))
