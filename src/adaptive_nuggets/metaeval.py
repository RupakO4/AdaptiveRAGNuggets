"""Meta-evaluation: how well a judge's system ranking matches a reference ranking.

Kendall's tau here is tau-b (scipy), the same as the TREC Auto-Judge
`auto-judge-evaluate meta-evaluate` tool (pandas DataFrame.corr("kendall")), so
numbers are comparable with data/empirical_data/.

The reference is normally the official NIST leaderboard ("truth"), but any
leaderboard works — e.g. the paper's own gpt-oss-120b PrefNugget eval.txt, to see
how much a smaller grading model changes the ranking before truth data arrives.

Uncertainty: bootstrap over topics (resample topics with replacement, recompute
system means). With ~11-30 systems a single swap moves tau by 0.04-0.2, so always
report intervals, and use the *paired* bootstrap to compare two banks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats


def align(a: pd.Series, b: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    common = a.index.intersection(b.index)
    if len(common) < 3:
        raise ValueError(f"only {len(common)} common runs between rankings")
    return a.loc[common].to_numpy(float), b.loc[common].to_numpy(float)


def kendall(judge: pd.Series, truth: pd.Series) -> float:
    x, y = align(judge, truth)
    return float(stats.kendalltau(x, y).statistic)  # tau-b


def correlations(judge: pd.Series, truth: pd.Series) -> dict:
    x, y = align(judge, truth)
    return {
        "kendall": float(stats.kendalltau(x, y).statistic),
        "spearman": float(stats.spearmanr(x, y).statistic),
        "pearson": float(stats.pearsonr(x, y).statistic),
        "n_runs": len(x),
    }


@dataclass
class Interval:
    point: float
    lo: float
    hi: float
    samples: np.ndarray

    def __str__(self) -> str:
        return f"{self.point:.3f} [{self.lo:.3f}, {self.hi:.3f}]"


def _topic_samples(n_topics: int, B: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_topics, size=(B, n_topics))


def tau_b_batch(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Vectorised Kendall tau-b for each row pair of X, Y (shape B x n_runs).
    Identical to scipy.stats.kendalltau (tau-b) but fast for many bootstrap samples."""
    X = np.atleast_2d(X); Y = np.atleast_2d(Y)
    i, j = np.triu_indices(X.shape[1], k=1)
    dx = np.sign(X[:, i] - X[:, j])
    dy = np.sign(Y[:, i] - Y[:, j])
    n0 = len(i)
    denom = np.sqrt((n0 - (dx == 0).sum(1)) * (n0 - (dy == 0).sum(1)).astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, (dx * dy).sum(1) / denom, np.nan)


def _truth_matrix(truth: pd.Series | pd.DataFrame, runs, topics) -> np.ndarray:
    """runs x topics truth (a Series is broadcast: same value for every topic)."""
    if isinstance(truth, pd.Series):
        return np.repeat(truth.loc[runs].to_numpy(float)[:, None], len(topics), axis=1)
    return truth.reindex(index=runs, columns=topics).to_numpy(float)


def bootstrap_tau(score_matrix: pd.DataFrame, truth: pd.Series | pd.DataFrame,
                  B: int = 1000, seed: int = 0, alpha: float = 0.05) -> Interval:
    """Topic bootstrap of Kendall tau.

    score_matrix: run x topic judge scores (scoring.score_matrix).
    truth: per-run truth scores (Series), or run x topic truth matrix (DataFrame);
           with a matrix the same topics are resampled on both sides.
    """
    topics = list(score_matrix.columns)
    runs = score_matrix.index.intersection(truth.index)
    S = score_matrix.loc[runs].to_numpy(float)
    T = _truth_matrix(truth, runs, topics)
    point = stats.kendalltau(S.mean(axis=1), np.nanmean(T, axis=1)).statistic
    idx = _topic_samples(len(topics), B, seed)                 # B x n_topics
    Sb = S[:, idx].mean(axis=2).T                               # B x runs
    Tb = np.nanmean(T[:, idx], axis=2).T
    samples = tau_b_batch(Sb, Tb)
    lo, hi = np.nanquantile(samples, [alpha / 2, 1 - alpha / 2])
    return Interval(float(point), float(lo), float(hi), samples)


def paired_bootstrap_delta(sm_a: pd.DataFrame, sm_b: pd.DataFrame, truth: pd.Series | pd.DataFrame,
                           B: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """tau(A) - tau(B) with the same topic resamples for both. Positive = A better."""
    a = bootstrap_tau(sm_a, truth, B, seed, alpha)
    b = bootstrap_tau(sm_b[sm_a.columns], truth, B, seed, alpha)
    d = a.samples - b.samples
    lo, hi = np.nanquantile(d, [alpha / 2, 1 - alpha / 2])
    return {"tau_a": a.point, "tau_b": b.point, "delta": a.point - b.point,
            "lo": float(lo), "hi": float(hi), "p_a_not_better": float(np.mean(d <= 0))}


def swap_resolution(n_runs: int) -> float:
    """How much tau moves for a single discordant pair (no ties)."""
    return 2.0 / (n_runs * (n_runs - 1) / 2)
