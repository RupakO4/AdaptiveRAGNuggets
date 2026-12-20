"""RQ2 / RQ3 — choose each topic's bank size from label-free signals, then compare
with fixed-size banks of the same average size and report the grading saved.

Rule (per topic, walking the bank in discovery order):
    skip a nugget if it is redundant (text similarity or grade correlation with a
    kept nugget >= threshold) or non-discriminative (grade std < min_std);
    otherwise keep it; stop once the topic's response ranking has stayed stable
    (tau(k-1, k) >= stability) for `patience` consecutive additions (after min_k).

Baselines at the same total budget:
    first-k uniform     : same k for every topic (budget spread evenly)
    random-k uniform    : random subsets, same per-topic sizes as first-k uniform
    first-k @ sizes     : adaptive's per-topic sizes, but plain discovery order
                          (separates "how many" from "which ones")
    random @ sizes      : adaptive's per-topic sizes, random nuggets
    full bank           : all nuggets (the 20-nugget baseline)

IMPORTANT (PROJECT_PLAN.md): rule parameters must not be picked by looking at tau
against the official ranking. Fix them a priori, or tune on one track and report
on the others (--tune-on-track in your own scripts), and say so in the write-up.

    anb-adaptive --grades outputs/grades/ragtime.qwen7b.grades.jsonl --track ragtime \
        --truth trec-data/ragtime/truth.ir_measures.txt --truth-measure nugget_coverage \
        --banks data/judge-output/ragtime/tmp-iter20bothties-few.nuggets.jsonl \
        --out outputs/adaptive/ragtime
"""

from __future__ import annotations

import argparse
import itertools
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import metaeval
from .io import load_banks, load_grades
from .saturation import load_cube, load_references
from .scoring import GradeCube, grading_cost, score_array, score_matrix
from .signals import discrimination, max_corr_to, rank_stability


@dataclass(frozen=True)
class Rule:
    text_sim: float = 1.01        # >1 disables
    grade_corr: float = 1.01      # >1 disables
    min_std: float = 0.0          # 0 disables
    stability: float = 1.01       # >1 disables early stopping
    patience: int = 2
    min_k: int = 3
    max_k: int = 20

    def name(self) -> str:
        parts = []
        if self.text_sim <= 1: parts.append(f"txt{self.text_sim:g}")
        if self.grade_corr <= 1: parts.append(f"gc{self.grade_corr:g}")
        if self.min_std > 0: parts.append(f"std{self.min_std:g}")
        if self.stability <= 1: parts.append(f"stab{self.stability:g}p{self.patience}")
        return "+".join(parts) or "none"


def select_topic(tg, rule: Rule, text_vecs: Optional[np.ndarray] = None) -> List[int]:
    kept: List[int] = []
    stable = 0
    for i in range(tg.n_nuggets):
        if len(kept) >= rule.max_k:
            break
        if kept:
            if text_vecs is not None and rule.text_sim <= 1 and float(np.max(text_vecs[kept] @ text_vecs[i])) >= rule.text_sim:
                continue
            if rule.grade_corr <= 1:
                c = max_corr_to(tg.G, i, kept)
                if not np.isnan(c) and c >= rule.grade_corr:
                    continue
        if rule.min_std > 0 and discrimination(tg.G[:, i])["std"] < rule.min_std:
            continue
        kept.append(i)
        if rule.stability <= 1 and len(kept) > rule.min_k:
            tau = rank_stability(tg, kept[:-1], kept)
            stable = stable + 1 if (not np.isnan(tau) and tau >= rule.stability) else 0
            if stable >= rule.patience:
                break
    return kept or [0]


def select(cube: GradeCube, rule: Rule, text_vecs: Optional[dict] = None) -> Dict[str, np.ndarray]:
    return {t: np.array(select_topic(tg, rule, (text_vecs or {}).get(t))) for t, tg in cube.topics.items()}


def uniform_sizes(cube: GradeCube, total: int) -> Dict[str, int]:
    """Spread a total budget as evenly as possible (capped by each topic's bank size)."""
    sizes = {t: 0 for t in cube.topics}
    caps = {t: tg.n_nuggets for t, tg in cube.topics.items()}
    remaining = total
    while remaining > 0:
        open_t = [t for t in sizes if sizes[t] < caps[t]]
        if not open_t:
            break
        for t in sorted(open_t, key=lambda x: sizes[x]):
            if remaining == 0:
                break
            sizes[t] += 1
            remaining -= 1
    return sizes


def evaluate(cube, selections: Dict[str, Dict[str, np.ndarray]], refs, measures, B, seed,
             random_baselines: Dict[str, List[Dict[str, np.ndarray]]]) -> List[dict]:
    rows = []
    full = cube.full_selection()
    for measure in measures:
        full_sm = score_matrix(cube, full, measure)
        all_refs = {"self:full-bank": full_sm.mean(axis=1), **refs}
        sms = {name: score_matrix(cube, sel, measure) for name, sel in selections.items()}
        for name, sel in selections.items():
            sizes = np.array([len(c) for c in sel.values()])
            for rname, ref in all_refs.items():
                rb = full_sm if rname == "self:full-bank" else ref
                iv = metaeval.bootstrap_tau(sms[name], rb, B=B, seed=seed)
                row = dict(selection=name, measure=measure, reference=rname, tau=iv.point, lo=iv.lo, hi=iv.hi,
                           mean_size=sizes.mean(), sd_size=sizes.std(), min_size=sizes.min(), max_size=sizes.max(),
                           cost=grading_cost(cube, sel), cost_saved=1 - grading_cost(cube, sel) / grading_cost(cube, full))
                if name != "first-k uniform" and "first-k uniform" in sms:
                    d = metaeval.paired_bootstrap_delta(sms[name], sms["first-k uniform"], rb, B=B, seed=seed)
                    row.update(delta_vs_uniform=d["delta"], delta_lo=d["lo"], delta_hi=d["hi"])
                rows.append(row)
        for name, draws in random_baselines.items():
            for rname, ref in all_refs.items():
                ref_s = ref if isinstance(ref, pd.Series) else ref.mean(axis=1)
                common = [i for i, r in enumerate(cube.runs) if r in ref_s.index]
                ref_v = ref_s.loc[[cube.runs[i] for i in common]].to_numpy(float)
                S = np.stack([score_array(cube, s, measure).mean(axis=1) for s in draws])[:, common]
                taus = metaeval.tau_b_batch(S, np.broadcast_to(ref_v, S.shape))
                sizes = np.array([len(c) for c in draws[0].values()])
                rows.append(dict(selection=name, measure=measure, reference=rname, tau=float(np.nanmean(taus)),
                                 lo=float(np.nanquantile(taus, .025)), hi=float(np.nanquantile(taus, .975)),
                                 mean_size=sizes.mean(), sd_size=sizes.std(), min_size=sizes.min(),
                                 max_size=sizes.max(), cost=grading_cost(cube, draws[0]),
                                 cost_saved=1 - grading_cost(cube, draws[0]) / grading_cost(cube, full)))
    return rows


def compare_rule(cube, rule: Rule, refs, text_vecs=None, measures=("AVG_GRADE", "MAX_GRADE"),
                 R: int = 200, B: int = 1000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    adaptive = select(cube, rule, text_vecs)
    sizes = {t: len(c) for t, c in adaptive.items()}
    uni = uniform_sizes(cube, sum(sizes.values()))
    selections = {
        "adaptive": adaptive,
        "first-k uniform": {t: np.arange(k) for t, k in uni.items()},
        "first-k @ adaptive sizes": {t: np.arange(k) for t, k in sizes.items()},
        "full bank": cube.full_selection(),
    }
    rand = {
        "random-k uniform": [{t: np.sort(rng.choice(cube.topics[t].n_nuggets, k, replace=False)) for t, k in uni.items()}
                             for _ in range(R)],
        "random @ adaptive sizes": [{t: np.sort(rng.choice(cube.topics[t].n_nuggets, k, replace=False))
                                     for t, k in sizes.items()} for _ in range(R)],
    }
    df = pd.DataFrame(evaluate(cube, selections, refs, measures, B, seed, rand))
    df.insert(0, "rule", rule.name())
    for k, v in asdict(rule).items():
        df[f"rule_{k}"] = v
    return df


def default_grid() -> List[Rule]:
    rules = []
    # text_sim 0.9 = paraphrase level for MiniLM (lab notebook E1/R2: 0.8 still matches merely same-topic
    # questions); with --embed-method tfidf the comparable level is ~0.5.
    for ts, gc, sd, st in itertools.product([1.01, 0.9], [1.01, 0.9], [0.0, 0.3], [1.01, 0.9, 0.95]):
        rules.append(Rule(text_sim=ts, grade_corr=gc, min_std=sd, stability=st))
    return rules


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grades", required=True, nargs="+")
    ap.add_argument("--track", required=True)
    ap.add_argument("--banks", help="nugget bank file; enables text-similarity signal")
    ap.add_argument("--embed-method", default="auto", choices=["auto", "st", "tfidf"])
    ap.add_argument("--truth")
    ap.add_argument("--truth-format", default="auto", choices=["auto", "tot", "ir_measures"])
    ap.add_argument("--truth-measure", nargs="*", default=[])
    ap.add_argument("--reference", nargs="*", help="PATH:MEASURE")
    ap.add_argument("--measures", nargs="+", default=["AVG_GRADE", "MAX_GRADE"])
    ap.add_argument("--rule", nargs="*", help="single rule as key=value (e.g. text_sim=0.9 stability=0.95); default: grid")
    ap.add_argument("--random-draws", type=int, default=200)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-incomplete-runs", action="store_true",
                    help="exclude runs that lack responses for some topics (sensitivity check)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    cube = load_cube(args.grades, args.track, args.drop_incomplete_runs)
    refs = load_references(args)
    text_vecs = None
    if args.banks:
        from .redundancy import Embedder
        banks = load_banks(args.banks)
        emb = Embedder(args.embed_method)
        text_vecs = {}
        for t, tg in cube.topics.items():
            qmap = {n.nugget_id: n.question for n in banks.get(t, [])}
            text_vecs[t] = emb.encode_topic([qmap.get(nid, q) for nid, q in zip(tg.nugget_ids, tg.questions)])

    if args.rule:
        kv = dict(s.split("=", 1) for s in args.rule)
        rules = [Rule(**{k: (int(v) if k in ("patience", "min_k", "max_k") else float(v)) for k, v in kv.items()})]
    else:
        rules = default_grid()
        if text_vecs is None:
            rules = [r for r in rules if r.text_sim > 1]
    print("NOTE: do not choose a rule by its tau against the official ranking (circular). "
          "Fix it a priori or tune on another track.")
    frames = [compare_rule(cube, r, refs, text_vecs, args.measures, args.random_draws, args.bootstrap, args.seed)
              for r in rules]
    df = pd.concat(frames, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{args.out}.adaptive.csv", index=False)
    show = df[df.selection.isin(["adaptive", "first-k uniform", "full bank"])]
    with pd.option_context("display.width", 250, "display.max_rows", 300, "display.max_columns", 20, "display.precision", 3):
        print(show.pivot_table(index=["rule", "measure", "reference"], columns="selection",
                               values="tau").round(3))
        print(df[df.selection == "adaptive"].groupby("rule")[["mean_size", "sd_size", "cost_saved"]].first().round(2))
    print(f"wrote {args.out}.adaptive.csv")


if __name__ == "__main__":
    main()
