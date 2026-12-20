"""Label-free saturation signals (PROJECT_PLAN.md, section 1). None of these look at
the official ranking, so they can be used to *choose* bank sizes.

Per nugget (relative to nuggets already in the bank):
  * text redundancy    max cosine similarity of the question to kept questions
  * grade redundancy   max correlation of its grade vector (over the topic's
                       responses) with kept nuggets' grade vectors
  * discrimination     spread of its grades over responses; near-constant
                       (everyone high / everyone low) separates nothing
Per bank size:
  * rank stability     Kendall tau between the topic's response ranking with
                       the first k-1 and the first k kept nuggets
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .scoring import GradeCube, TopicGrades, topic_scores


def _corr(a: np.ndarray, b: np.ndarray, method: str = "spearman") -> float:
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m], b[m]
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        # constant vectors: identical constants are fully redundant, otherwise undefined
        return 1.0 if len(a) and np.ptp(a) == 0 and np.ptp(b) == 0 and a[0] == b[0] else np.nan
    if method == "pearson":
        return float(stats.pearsonr(a, b).statistic)
    return float(stats.spearmanr(a, b).statistic)


def max_corr_to(G: np.ndarray, i: int, others: Sequence[int], method: str = "spearman") -> float:
    vals = [_corr(G[:, i], G[:, j], method) for j in others]
    vals = [v for v in vals if not np.isnan(v)]
    return max(vals) if vals else np.nan


def discrimination(col: np.ndarray, threshold: int = 4) -> dict:
    col = col[~np.isnan(col)]
    return {"std": float(np.std(col)) if col.size else 0.0,
            "frac_high": float(np.mean(col >= threshold)) if col.size else 0.0,
            "frac_zero": float(np.mean(col == 0)) if col.size else 0.0}


def rank_stability(tg: TopicGrades, cols_prev: Sequence[int], cols_now: Sequence[int],
                   measure: str = "AVG_GRADE") -> float:
    a = topic_scores(tg, cols_prev, measure)
    b = topic_scores(tg, cols_now, measure)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(stats.kendalltau(a, b).statistic)


def nugget_signal_table(cube: GradeCube, text_vecs: Optional[dict] = None, threshold: int = 4,
                        corr: str = "spearman") -> pd.DataFrame:
    """Signals for every nugget along discovery order (each nugget vs all earlier ones),
    plus rank stability of the first-k bank. For exploration and plots."""
    rows = []
    for t, tg in cube.topics.items():
        V = text_vecs.get(t) if text_vecs else None
        for i in range(tg.n_nuggets):
            prev = list(range(i))
            d = discrimination(tg.G[:, i], threshold)
            rows.append(dict(
                topic_id=t, position=i, question=tg.questions[i], **d,
                grade_redundancy=max_corr_to(tg.G, i, prev, corr) if prev else np.nan,
                text_redundancy=float(np.max(V[prev] @ V[i])) if (V is not None and prev) else np.nan,
                rank_stability=rank_stability(tg, prev, prev + [i]) if len(prev) >= 1 else np.nan,
            ))
    return pd.DataFrame(rows)
