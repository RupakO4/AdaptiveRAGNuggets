"""RQ1 — the coverage-saturation curve: ranking quality as the bank grows 1..K.

For k = 1..K each topic keeps k nuggets (or all of them if it has fewer):
  * first-k  : PrefNugget's discovery order (strongest winner/loser pairs first)
  * random-k : R random subsets per k (mean and 95% band over draws)
and the resulting system ranking is compared with

  * the full bank of our own grades ("self", label-free: how many nuggets are
    needed to reproduce the 20-nugget ranking), and, when given,
  * the official truth leaderboard (--truth, --truth-measure), and/or
  * any other reference leaderboard, e.g. the paper's eval.txt (--reference).

first-k also gets a topic-bootstrap interval.

    anb-saturation --grades outputs/grades/ragtime.qwen7b.grades.jsonl --track ragtime \
        --truth trec-data/ragtime/truth.ir_measures.txt --truth-measure nugget_coverage \
        --out outputs/saturation/ragtime
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import metaeval
from .io import load_grades, load_leaderboard, per_topic_scores, system_scores as lb_system_scores
from .scoring import GradeCube, grading_cost, score_array, score_matrix

JUDGE_MEASURES = ("AVG_GRADE", "MAX_GRADE")


def first_k(cube: GradeCube, k: int) -> Dict[str, np.ndarray]:
    return {t: np.arange(min(k, tg.n_nuggets)) for t, tg in cube.topics.items()}


def random_k(cube: GradeCube, k: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    return {t: np.sort(rng.choice(tg.n_nuggets, size=min(k, tg.n_nuggets), replace=False))
            for t, tg in cube.topics.items()}


def load_references(args) -> Dict[str, object]:
    """name -> per-run Series or run x topic DataFrame (truth with topics enables paired topic bootstrap)."""
    refs: Dict[str, object] = {}
    if args.truth:
        tlb = load_leaderboard(args.truth, args.truth_format)
        for m in args.truth_measure:
            pt = per_topic_scores(tlb, m)
            refs[f"truth:{m}"] = pt if pt.shape[1] > 1 else lb_system_scores(tlb, m)
    for spec in args.reference or []:
        path, measure = spec.rsplit(":", 1)
        refs[f"ref:{Path(path).stem}:{measure}"] = lb_system_scores(load_leaderboard(path), measure)
    return refs


def load_cube(grade_files, track: str, drop_incomplete_runs: bool = False) -> GradeCube:
    grades = load_grades(grade_files)
    cube = GradeCube.from_grades(grades, track)
    miss = cube.missing_responses()
    if miss:
        print(f"note: {len(miss)} runs lack responses for some topics (scored 0 there): "
              + ", ".join(f"{r}:{n}" for r, n in sorted(miss.items(), key=lambda x: -x[1])))
        if drop_incomplete_runs:
            keep = set(cube.complete_runs())
            cube = GradeCube.from_grades(grades[grades["run_id"].isin(keep)], track)
            print(f"      --drop-incomplete-runs: keeping {len(cube.runs)} complete runs")
    if cube.n_missing():
        print(f"warning: {cube.n_missing()} response x nugget grades missing (counted as 0); "
              "re-run anb-grade to fill them")
    return cube


def dedup_order(cube: GradeCube, banks, threshold: float, method: str = "auto") -> Dict[str, np.ndarray]:
    """PROJECT_PLAN step 2: per topic, nuggets that survive greedy text dedupe (discovery
    order) first, then the removed near-duplicates. Taking the first k of this order gives
    'dedup-k' banks."""
    from .redundancy import Embedder, greedy_dedupe
    emb = Embedder(method)
    orders = {}
    for t, tg in cube.topics.items():
        qmap = {n.nugget_id: n.question for n in banks.get(t, [])}
        vecs = emb.encode_topic([qmap.get(nid, q) for nid, q in zip(tg.nugget_ids, tg.questions)])
        kept = greedy_dedupe(vecs, threshold)
        orders[t] = np.array(kept + [i for i in range(tg.n_nuggets) if i not in kept])
    print(f"dedup ({emb.method}, threshold {threshold}): keeps "
          f"{np.mean([len(greedy_dedupe(emb.encode_topic(tg.questions), threshold)) for tg in cube.topics.values()]):.1f} "
          f"of {np.mean([tg.n_nuggets for tg in cube.topics.values()]):.1f} nuggets per topic on average")
    return orders


def run(cube: GradeCube, refs: Dict[str, object], K: int, R: int, B: int, seed: int,
        measures: Sequence[str] = JUDGE_MEASURES,
        orders: Optional[Dict[str, Dict[str, np.ndarray]]] = None) -> pd.DataFrame:
    """orders: extra deterministic orderings {name: {topic: positions}}, e.g. {"dedup-k": dedup_order(...)}."""
    rng = np.random.default_rng(seed)
    full = cube.full_selection()
    rows: List[dict] = []
    for measure in measures:
        full_sm = score_matrix(cube, full, measure)
        all_refs = {"self:full-bank": full_sm.mean(axis=1), **refs}
        for k in range(1, K + 1):
            sel = first_k(cube, k)
            base = dict(measure=measure, k=k, mean_size=np.mean([len(c) for c in sel.values()]),
                        cost=grading_cost(cube, sel))
            det = {"first-k": sel}
            for oname, order in (orders or {}).items():
                det[oname] = {t: order[t][:min(k, len(order[t]))] for t in cube.topics}
            for oname, osel in det.items():
                sm = score_matrix(cube, osel, measure)
                for rname, ref in all_refs.items():
                    ref_for_boot = full_sm if rname == "self:full-bank" else ref
                    iv = metaeval.bootstrap_tau(sm, ref_for_boot, B=B, seed=seed)
                    rows.append({**base, "order": oname, "reference": rname,
                                 "tau": iv.point, "lo": iv.lo, "hi": iv.hi})
            # random-k: spread over draws
            draws = np.stack([score_array(cube, random_k(cube, k, rng), measure).mean(axis=1) for _ in range(R)])
            for rname, ref in all_refs.items():
                ref_s = ref if isinstance(ref, pd.Series) else ref.mean(axis=1)
                common = [i for i, r in enumerate(cube.runs) if r in ref_s.index]
                ref_v = ref_s.loc[[cube.runs[i] for i in common]].to_numpy(float)
                ts = metaeval.tau_b_batch(draws[:, common], np.broadcast_to(ref_v, (R, len(common))))
                rows.append({**base, "order": "random-k", "reference": rname, "tau": float(np.nanmean(ts)),
                             "lo": float(np.nanquantile(ts, 0.025)), "hi": float(np.nanquantile(ts, 0.975))})
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, out: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    refs = list(df["reference"].unique())
    measures = list(df["measure"].unique())
    fig, axes = plt.subplots(len(measures), len(refs), figsize=(4.2 * len(refs), 3.2 * len(measures)),
                             squeeze=False, sharex=True)
    for i, m in enumerate(measures):
        for j, r in enumerate(refs):
            ax = axes[i][j]
            styles = [("first-k", "-o", "first-k (band: topic bootstrap 95%)"),
                      ("random-k", "--", "random-k (band: 95% of draws)")]
            styles += [(o, "-s", f"{o} (band: topic bootstrap 95%)") for o in df.order.unique()
                       if o not in ("first-k", "random-k")]
            for order, style, lab in styles:
                d = df[(df.measure == m) & (df.reference == r) & (df.order == order)].sort_values("k")
                ax.plot(d.k, d.tau, style, ms=3, label=lab)
                ax.fill_between(d.k, d.lo, d.hi, alpha=0.15)
            ax.set_title(f"{m} vs {r}", fontsize=9)
            ax.set_ylim(min(0, df.lo.min()), 1.02)
            ax.grid(alpha=0.3)
            if i == len(measures) - 1:
                ax.set_xlabel("nuggets per topic (k)")
            if j == 0:
                ax.set_ylabel("Kendall tau")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grades", required=True, nargs="+")
    ap.add_argument("--track", required=True)
    ap.add_argument("--truth", help="official leaderboard file")
    ap.add_argument("--truth-format", default="auto", choices=["auto", "tot", "ir_measures"])
    ap.add_argument("--truth-measure", nargs="*", default=[])
    ap.add_argument("--reference", nargs="*", help="other leaderboards as PATH:MEASURE (e.g. paper eval.txt:AVG_GRADE)")
    ap.add_argument("--measures", nargs="+", default=list(JUDGE_MEASURES))
    ap.add_argument("--max-k", type=int, default=20)
    ap.add_argument("--random-draws", type=int, default=200)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-incomplete-runs", action="store_true",
                    help="exclude runs that lack responses for some topics (sensitivity check)")
    ap.add_argument("--banks", help="nugget bank file; with --dedupe-threshold adds a 'dedup-k' curve")
    ap.add_argument("--dedupe-threshold", type=float, help="text similarity for greedy dedupe (e.g. 0.8 ST, 0.7 TF-IDF)")
    ap.add_argument("--embed-method", default="auto", choices=["auto", "st", "tfidf"])
    ap.add_argument("--out", required=True, help="output prefix")
    args = ap.parse_args(argv)

    cube = load_cube(args.grades, args.track, args.drop_incomplete_runs)
    refs = load_references(args)
    orders = None
    if args.dedupe_threshold:
        if not args.banks:
            ap.error("--dedupe-threshold needs --banks")
        from .io import load_banks
        orders = {"dedup-k": dedup_order(cube, load_banks(args.banks), args.dedupe_threshold, args.embed_method)}
    df = run(cube, refs, args.max_k, args.random_draws, args.bootstrap, args.seed, args.measures, orders)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{args.out}.saturation.csv", index=False)
    plot(df, f"{args.out}.saturation.png",
         f"{args.track}: {len(cube.topics)} topics, {len(cube.runs)} runs "
         f"(1 swap = {metaeval.swap_resolution(len(cube.runs)):.3f} tau)")
    piv = df[df.order != "random-k"].pivot_table(index="k", columns=["order", "measure", "reference"], values="tau")
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.precision", 3):
        print(piv)
    print(f"wrote {args.out}.saturation.csv and .png")


if __name__ == "__main__":
    main()
