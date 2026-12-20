"""Synthetic grade tables for testing the analysis code without TREC data.

Systems have a latent quality; nuggets have a difficulty and a discrimination;
some nuggets are near-duplicates of earlier ones (copied grade vectors + noise).
The 'truth' leaderboard is the latent quality plus noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_track(n_runs=11, n_topics=16, n_nuggets=18, dup_rate=0.25, seed=0, track="synthetic"):
    rng = np.random.default_rng(seed)
    runs = [f"run{i:02d}" for i in range(n_runs)]
    quality = np.sort(rng.normal(0, 1, n_runs))[::-1]
    rows, truth_rows = [], []
    for t in range(n_topics):
        topic = f"t{t:03d}"
        k = int(rng.integers(max(5, n_nuggets - 7), n_nuggets + 1))
        topic_eff = rng.normal(0, 0.5, n_runs)
        G = np.zeros((n_runs, k), dtype=int)
        for j in range(k):
            if j > 0 and rng.random() < dup_rate:
                src = rng.integers(0, j)
                G[:, j] = np.clip(G[:, src] + rng.integers(-1, 2, n_runs), 0, 5)
                continue
            diff, disc = rng.normal(0, 1), abs(rng.normal(1, 0.5))
            latent = disc * (quality + topic_eff) - diff + rng.normal(0, 0.8, n_runs)
            G[:, j] = np.clip(np.round(2.5 + 1.2 * latent), 0, 5).astype(int)
        for i, r in enumerate(runs):
            for j in range(k):
                rows.append(dict(track=track, topic_id=topic, run_id=r, nugget_id=f"{topic}-n{j}", position=j,
                                 question=f"question {j} of {topic}", grade=int(G[i, j])))
            truth_rows.append((r, topic, "truth_measure", float(quality[i] + topic_eff[i] + rng.normal(0, 0.3))))
    grades = pd.DataFrame(rows)
    truth = pd.DataFrame(truth_rows, columns=["run_id", "topic_id", "measure", "value"])
    return grades, truth


def write_track(dirpath, **kw):
    import json
    from pathlib import Path
    d = Path(dirpath)
    d.mkdir(parents=True, exist_ok=True)
    grades, truth = make_track(**kw)
    with open(d / "synthetic.grades.jsonl", "w") as f:
        for r in grades.to_dict("records"):
            f.write(json.dumps(r) + "\n")
    with open(d / "synthetic.truth.ir_measures.txt", "w") as f:
        f.write("run_id\tquery_id\tmeasure\tvalue\n")
        for r in truth.itertuples(index=False):
            f.write(f"{r.run_id}\t{r.topic_id}\t{r.measure}\t{r.value}\n")
    return d
