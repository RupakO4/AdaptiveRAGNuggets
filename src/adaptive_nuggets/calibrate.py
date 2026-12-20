"""Compare two sets of grades for the same (response, nugget) pairs — e.g. our small
Kaggle model vs gpt-oss-120b (the paper's model) on a random sample.

    anb-compare-grades outputs/grades/ragtime.qwen7b.grades.jsonl \
                       outputs/grades/ragtime.sample200.gptoss120b.grades.jsonl
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

from .io import load_grades

KEY = ["topic_id", "run_id", "nugget_id"]


def compare(a: pd.DataFrame, b: pd.DataFrame, threshold: int = 4) -> dict:
    m = a[KEY + ["grade"]].merge(b[KEY + ["grade"]], on=KEY, suffixes=("_a", "_b"))
    if m.empty:
        raise ValueError("no common (topic, run, nugget) pairs")
    x, y = m.grade_a.to_numpy(), m.grade_b.to_numpy()
    return {
        "n_pairs": len(m),
        "exact": float(np.mean(x == y)),
        "within_1": float(np.mean(np.abs(x - y) <= 1)),
        "mean_a": float(x.mean()), "mean_b": float(y.mean()),
        "spearman": float(stats.spearmanr(x, y).statistic),
        "kappa_quadratic": float(cohen_kappa_score(x, y, weights="quadratic", labels=list(range(6)))),
        f"covered_agree(>={threshold})": float(np.mean((x >= threshold) == (y >= threshold))),
        "confusion": pd.crosstab(pd.Series(x, name="a"), pd.Series(y, name="b")),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--threshold", type=int, default=4)
    args = ap.parse_args(argv)
    res = compare(load_grades(args.a), load_grades(args.b), args.threshold)
    conf = res.pop("confusion")
    for k, v in res.items():
        print(f"{k:>24}: {v:.3f}" if isinstance(v, float) else f"{k:>24}: {v}")
    print("\nconfusion (rows = a, cols = b):")
    print(conf)


if __name__ == "__main__":
    main()
