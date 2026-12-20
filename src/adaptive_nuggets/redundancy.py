"""Text redundancy inside nugget banks (label-free signal #1, wording side).

Needs only the banks, no grades and no LLM, so it runs today on the paper's banks.

For each nugget, in discovery order, we record how similar it is to the most
similar *earlier* nugget of the same topic. A nugget that repeats an earlier one
adds grading cost but little new information.

Embeddings: sentence-transformers (pip install -e ".[embed]") if available,
otherwise TF-IDF cosine. Report which one was used; thresholds differ between them.

    anb-redundancy --track ragtime \
        --banks data/judge-output/ragtime/tmp-iter20bothties-few.nuggets.jsonl \
        --out outputs/redundancy/ragtime
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .io import load_banks

# PrefNugget extraction prompt words that leak into questions ("according to the winner passage").
# "passage" alone is not enough: "Title IX's passage in 1972", "biblical passage" are legitimate.
LEAK_RE = re.compile(r"\b(winner|loser)\b|\b(the|this|that) passage\b", re.I)
DEFAULT_ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, method: str = "auto", model: str = DEFAULT_ST_MODEL):
        self.method = method
        self.model_name = model
        self._st = None
        if method in ("auto", "st"):
            try:
                from sentence_transformers import SentenceTransformer
                self._st = SentenceTransformer(model)
                self.method = "st"
            except Exception as e:  # not installed / no download
                if method == "st":
                    raise
                print(f"sentence-transformers unavailable ({type(e).__name__}); using TF-IDF")
                self.method = "tfidf"

    def encode_topic(self, texts: Sequence[str]) -> np.ndarray:
        """L2-normalised vectors. TF-IDF is fitted per call (per topic)."""
        if self.method == "st":
            v = self._st.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(v, dtype=float)
        from sklearn.feature_extraction.text import TfidfVectorizer
        v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit_transform(texts)
        v = v.toarray()
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.where(norms == 0, 1, norms)


def max_prev_similarity(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each row i: max cosine to rows j<i, and that j (-1 for the first)."""
    S = vecs @ vecs.T
    n = len(vecs)
    best = np.full(n, np.nan)
    arg = np.full(n, -1)
    for i in range(1, n):
        j = int(np.argmax(S[i, :i]))
        best[i], arg[i] = S[i, j], j
    return best, arg


def greedy_dedupe(vecs: np.ndarray, threshold: float, order: Optional[Sequence[int]] = None) -> List[int]:
    """Walk nuggets in `order` (default discovery order); keep one unless it is
    >= threshold similar to an already kept nugget. Returns kept positions in order."""
    order = list(range(len(vecs))) if order is None else list(order)
    kept: List[int] = []
    for i in order:
        if not kept or float(np.max(vecs[kept] @ vecs[i])) < threshold:
            kept.append(i)
    return kept


def redundancy_table(banks, embedder: Embedder, track: str = "") -> pd.DataFrame:
    rows = []
    for topic, nuggets in banks.items():
        qs = [n.question for n in nuggets]
        vecs = embedder.encode_topic(qs)
        best, arg = max_prev_similarity(vecs)
        for n, s, j in zip(nuggets, best, arg):
            rows.append(dict(track=track, topic_id=topic, position=n.position, nugget_id=n.nugget_id,
                             question=n.question, max_prev_sim=s, most_similar_position=int(j),
                             most_similar_question=qs[j] if j >= 0 else "",
                             leaks_prompt=bool(LEAK_RE.search(n.question))))
    return pd.DataFrame(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--banks", required=True)
    ap.add_argument("--track", required=True)
    ap.add_argument("--out", required=True, help="output prefix (dir/name)")
    ap.add_argument("--method", default="auto", choices=["auto", "st", "tfidf"])
    ap.add_argument("--model", default=DEFAULT_ST_MODEL)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.7, 0.8, 0.9])
    args = ap.parse_args(argv)

    banks = load_banks(args.banks)
    emb = Embedder(args.method, args.model)
    df = redundancy_table(banks, emb, args.track)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{out}.redundancy.csv", index=False)

    n = len(df)
    print(f"{args.track}: {len(banks)} topics, {n} nuggets, embeddings={emb.method}")
    print(f"  mention winner/loser/'the passage': {df.leaks_prompt.sum()} ({df.leaks_prompt.mean():.1%})")
    for t in args.thresholds:
        r = (df.max_prev_sim >= t)
        print(f"  similarity >= {t:.2f} to an earlier nugget: {r.sum()} ({r.mean():.1%})")
    by_pos = df.groupby("position")["max_prev_sim"].mean()
    print("  mean max-similarity by position:", " ".join(f"{p}:{v:.2f}" for p, v in by_pos.items() if p > 0))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.5))
        g = df[df.position > 0].groupby("position")["max_prev_sim"]
        ax.plot(g.mean().index + 1, g.mean().values, marker="o", label="mean")
        ax.fill_between(g.mean().index + 1, g.quantile(0.25).values, g.quantile(0.75).values, alpha=0.2, label="IQR")
        ax.set_xlabel("nugget position in bank (discovery order)")
        ax.set_ylabel(f"max similarity to earlier nuggets ({emb.method})")
        ax.set_title(f"{args.track}: redundancy as the bank grows")
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"{out}.redundancy.png", dpi=150)
        print(f"  wrote {out}.redundancy.csv and .png")
    except Exception as e:
        print(f"  (plot skipped: {e})")


if __name__ == "__main__":
    main()
