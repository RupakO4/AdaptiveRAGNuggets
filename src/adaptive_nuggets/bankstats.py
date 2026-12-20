"""What the nugget banks alone can tell us (no grades, no LLM, no TREC data).

Phase 1 of docs/claude_code_kickoff.md. For each track and each embedder (sentence-transformers,
TF-IDF):

* redundancy: share of nuggets whose most similar *earlier* nugget is above a threshold (a sweep);
* a position null: the same "max similarity to earlier nuggets" by position, under random
  within-topic orders. The max over i-1 earlier items grows with i even for random order, so only
  the excess over this null says that later-discovered nuggets are more redundant;
* gaps: are highly similar pairs closer together in discovery order than chance? (PrefNugget extracts
  two pairs per batch, and both see the same existing questions);
* greedy-dedupe survivors per topic, with a binomial dispersion index (is the between-topic spread larger
  than independent removal would give?) and ST vs TF-IDF agreement on which topics are redundant;
* exact and normalised duplicates, prompt-leaking questions;
* the paper's baseline Kendall tau table from data/empirical_data.

    anb-bankstats --tracks ragtime rag dragun --out outputs/bankstats --figures outputs/figures
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from glob import glob
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .io import load_banks, load_leaderboard
from .metaeval import swap_resolution
from .redundancy import LEAK_RE, Embedder, greedy_dedupe, max_prev_similarity

BANK = "data/judge-output/{track}/tmp-iter20bothties-few.nuggets.jsonl"
EVAL = "data/judge-output/{track}/{variant}.eval.txt"
EMPIRICAL = "data/empirical_data/{track}-correlations-*.jsonl"

# response-graded variants (the -docs variants grade cited documents instead)
VARIANTS = {
    "tmp-iter20bothties-few": "PrefNugget",
    "tmp-iter20bothties-few-random-pairs": "PrefNugget (random pairs)",
    "tmp-ground-ground-response": "Grounded",
    "tmp-ground-ground-random-response": "Grounded (random resp.)",
    "tmp-prefnugget-rubric-response": "QueryOnly",
}
MAIN_TRUTH = {"rag": ["sub_coverage", "strict_vital_score"],
              "ragtime": ["nugget_coverage", "citation_support"],
              "dragun": ["supportive"]}

_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−­"), "-")
_QUOTES = {ord(c): "'" for c in "‘’‚‛′"} | {ord(c): '"' for c in "“”„″"}


# ----------------------------------------------------------------------------
# Duplicates and leakage
# ----------------------------------------------------------------------------

def normalise_question(q: str) -> str:
    """Canonical form for duplicate detection: NFKC, one dash and quote style, casefold,
    whitespace collapsed, trailing punctuation dropped."""
    q = unicodedata.normalize("NFKC", q).translate(_DASHES).translate(_QUOTES).casefold()
    q = re.sub(r"\s+", " ", q).strip()
    return re.sub(r"[\s?.!]+$", "", q)


def duplicate_table(banks) -> pd.DataFrame:
    """One row per nugget that repeats an earlier nugget of its topic, exactly or after normalisation."""
    rows = []
    for topic, nuggets in banks.items():
        seen_exact: Dict[str, int] = {}
        seen_norm: Dict[str, int] = {}
        for n in nuggets:
            key = normalise_question(n.question)
            if n.question in seen_exact:
                rows.append(dict(topic_id=topic, position=n.position, kind="exact",
                                 earlier_position=seen_exact[n.question], question=n.question,
                                 earlier_question=nuggets[seen_exact[n.question]].question))
            elif key in seen_norm:
                rows.append(dict(topic_id=topic, position=n.position, kind="normalised",
                                 earlier_position=seen_norm[key], question=n.question,
                                 earlier_question=nuggets[seen_norm[key]].question))
            seen_exact.setdefault(n.question, n.position)
            seen_norm.setdefault(key, n.position)
    return pd.DataFrame(rows, columns=["topic_id", "position", "kind", "earlier_position",
                                       "question", "earlier_question"])


def leak_table(banks) -> pd.DataFrame:
    rows = [dict(topic_id=t, position=n.position, match=LEAK_RE.search(n.question).group(0).lower(),
                 question=n.question)
            for t, ns in banks.items() for n in ns if LEAK_RE.search(n.question)]
    return pd.DataFrame(rows, columns=["topic_id", "position", "match", "question"])


# ----------------------------------------------------------------------------
# Redundancy by position, with a random-order null
# ----------------------------------------------------------------------------

def encode_banks(banks, embedder: Embedder) -> Dict[str, np.ndarray]:
    return {t: embedder.encode_topic([n.question for n in ns]) for t, ns in banks.items()}


def observed_by_position(vecs: Dict[str, np.ndarray]) -> pd.Series:
    """Mean over topics of max-similarity-to-earlier, by 0-based position (position 0 has none)."""
    per_pos: Dict[int, List[float]] = {}
    for V in vecs.values():
        best, _ = max_prev_similarity(V)
        for i in range(1, len(V)):
            per_pos.setdefault(i, []).append(best[i])
    return pd.Series({p: float(np.mean(v)) for p, v in sorted(per_pos.items())})


def position_null(vecs: Dict[str, np.ndarray], R: int = 200, seed: int = 0) -> pd.DataFrame:
    """The same statistic as observed_by_position under R random within-topic orders.
    Returns rows (draw, position, mean): the null distribution of the across-topic mean."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(R):
        per_pos: Dict[int, List[float]] = {}
        for V in vecs.values():
            best, _ = max_prev_similarity(V[rng.permutation(len(V))])
            for i in range(1, len(V)):
                per_pos.setdefault(i, []).append(best[i])
        rows += [(r, p, float(np.mean(v))) for p, v in per_pos.items()]
    return pd.DataFrame(rows, columns=["draw", "position", "mean"])


def position_excess(vecs: Dict[str, np.ndarray], R: int = 200, seed: int = 0) -> pd.DataFrame:
    """Observed vs null by position: null mean, 95% band, excess and a one-sided p (observed >= null)."""
    obs = observed_by_position(vecs)
    null = position_null(vecs, R, seed)
    out = []
    for p, o in obs.items():
        nv = null.loc[null.position == p, "mean"].to_numpy()
        out.append(dict(position=p, observed=o, null_mean=nv.mean(), null_lo=np.quantile(nv, 0.025),
                        null_hi=np.quantile(nv, 0.975), excess=o - nv.mean(),
                        p_greater=(1 + np.sum(nv >= o)) / (1 + len(nv)),
                        n_topics=sum(len(V) > p for V in vecs.values())))
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
# Gaps between highly similar pairs
# ----------------------------------------------------------------------------

def _close_pair_stats(V: np.ndarray, order: np.ndarray, threshold: float, max_gap: int) -> tuple[int, int]:
    """(# pairs with sim >= threshold, # of those within max_gap positions) for positions `order`
    (order[i] = position of nugget i)."""
    S = V @ V.T
    iu = np.triu_indices(len(V), k=1)
    hi = S[iu] >= threshold
    gaps = np.abs(order[iu[0]] - order[iu[1]])
    return int(hi.sum()), int((hi & (gaps <= max_gap)).sum())


def expected_close_share(n: int, max_gap: int) -> float:
    """Share of all pairs among n positions that lie within max_gap of each other (random order)."""
    if n < 2:
        return np.nan
    return sum(n - d for d in range(1, min(max_gap, n - 1) + 1)) / (n * (n - 1) / 2)


def gap_test(vecs: Dict[str, np.ndarray], threshold: float, max_gap: int = 3, R: int = 1000,
             seed: int = 0) -> dict:
    """Are pairs with similarity >= threshold closer in discovery order than random order gives?
    Permutation test: positions shuffled within topics, similarities kept."""
    rng = np.random.default_rng(seed)
    hi = close = 0
    for V in vecs.values():
        h, c = _close_pair_stats(V, np.arange(len(V)), threshold, max_gap)
        hi, close = hi + h, close + c
    null = np.zeros(R)
    for r in range(R):
        null[r] = sum(_close_pair_stats(V, rng.permutation(len(V)), threshold, max_gap)[1]
                      for V in vecs.values())
    return dict(threshold=threshold, max_gap=max_gap, similar_pairs=hi, within_gap=close,
                share_within_gap=close / hi if hi else np.nan,
                null_share=(null.mean() / hi) if hi else np.nan,
                p_greater=float((1 + np.sum(null >= close)) / (1 + R)))


# ----------------------------------------------------------------------------
# Per-topic dedupe survivors
# ----------------------------------------------------------------------------

def survivors(vecs: Dict[str, np.ndarray], thresholds: Sequence[float]) -> pd.DataFrame:
    """Nuggets kept by greedy dedupe in discovery order, per topic and threshold."""
    rows = []
    for t, V in vecs.items():
        for thr in thresholds:
            k = len(greedy_dedupe(V, thr))
            rows.append(dict(topic_id=t, threshold=thr, n=len(V), kept=k, frac_kept=k / len(V)))
    return pd.DataFrame(rows)


def greedy_dedupe_any(vec_list: Sequence[np.ndarray], thresholds: Sequence[float]) -> List[int]:
    """Greedy dedupe in discovery order where a nugget is redundant if ANY embedder says so
    (similarity >= its threshold to an already kept nugget)."""
    kept: List[int] = []
    for i in range(len(vec_list[0])):
        if not kept or all(float(np.max(V[kept] @ V[i])) < t for V, t in zip(vec_list, thresholds)):
            kept.append(i)
    return kept


def paraphrase_table(red_by_method: Dict[str, pd.DataFrame], rule: Dict[str, float]) -> pd.DataFrame:
    """Per nugget: flagged by each embedder at its threshold, and by the union ('any')."""
    base = None
    for m, thr in rule.items():
        d = red_by_method[m][["track", "topic_id", "position", "max_prev_sim"]].copy()
        d[f"flag_{m}"] = d.pop("max_prev_sim") >= thr
        base = d if base is None else base.merge(d, on=["track", "topic_id", "position"])
    base["flag_any"] = base[[f"flag_{m}" for m in rule]].any(axis=1)
    return base


def leak_positions(banks, leaks: pd.DataFrame) -> dict:
    """Where leaks sit: share in the second half of each bank vs the share of all nuggets there,
    and how concentrated they are in few topics."""
    late_all = sum(sum(n.position >= len(ns) / 2 for n in ns) for ns in banks.values())
    total = sum(map(len, banks.values()))
    sizes = {t: len(ns) for t, ns in banks.items()}
    late = sum(int(r.position >= sizes[str(r.topic_id)] / 2) for r in leaks.itertuples())
    per_topic = leaks.groupby("topic_id").size().sort_values(ascending=False)
    return dict(leaks=len(leaks), share_late=late / len(leaks) if len(leaks) else np.nan,
                share_late_all=late_all / total, topics_with_leaks=len(per_topic),
                top3_topics_share=per_topic.head(3).sum() / len(leaks) if len(leaks) else np.nan,
                p_late=float(stats.binomtest(late, len(leaks), late_all / total, alternative="greater").pvalue)
                if len(leaks) else np.nan)


def dispersion(surv: pd.DataFrame) -> pd.DataFrame:
    """Per threshold: spread of survivors across topics, and a binomial dispersion index
    D = observed variance of removed counts / variance if each nugget were removed independently
    with the pooled rate. D >> 1 means topics differ more than chance; p from chi-square (df = topics-1)."""
    rows = []
    for thr, g in surv.groupby("threshold"):
        removed = (g.n - g.kept).to_numpy(float)
        n = g.n.to_numpy(float)
        p = removed.sum() / n.sum()
        exp_var = n * p * (1 - p)
        chi2 = float(np.sum((removed - n * p) ** 2 / np.where(exp_var > 0, exp_var, np.nan)))
        df = len(g) - 1
        rows.append(dict(threshold=thr, topics=len(g), mean_kept=g.kept.mean(), sd_kept=g.kept.std(ddof=1),
                         min_kept=g.kept.min(), max_kept=g.kept.max(), mean_frac_kept=g.frac_kept.mean(),
                         sd_frac_kept=g.frac_kept.std(ddof=1), removal_rate=p,
                         dispersion=chi2 / df if df > 0 and p not in (0, 1) else np.nan,
                         p_overdispersed=float(stats.chi2.sf(chi2, df)) if df > 0 and p not in (0, 1) else np.nan))
    return pd.DataFrame(rows)


def matched_threshold(surv_ref: pd.DataFrame, thr_ref: float, surv_other: pd.DataFrame) -> float:
    """Threshold of the other embedder whose total removal is closest to the reference's at thr_ref."""
    target = surv_ref.loc[surv_ref.threshold == thr_ref, "kept"].sum()
    tot = surv_other.groupby("threshold").kept.sum()
    return float((tot - target).abs().idxmin())


def topic_agreement(surv_a: pd.DataFrame, thr_a: float, surv_b: pd.DataFrame, thr_b: float) -> dict:
    """Spearman over topics of the survival fraction under two embedders/thresholds."""
    a = surv_a[surv_a.threshold == thr_a].set_index("topic_id").frac_kept
    b = surv_b[surv_b.threshold == thr_b].set_index("topic_id").frac_kept.reindex(a.index)
    r = stats.spearmanr(a, b)
    kept_a = int(surv_a.loc[surv_a.threshold == thr_a, "kept"].sum())
    kept_b = int(surv_b.loc[surv_b.threshold == thr_b, "kept"].sum())
    return dict(thr_a=thr_a, thr_b=thr_b, kept_a=kept_a, kept_b=kept_b, spearman=float(r.statistic),
                p=float(r.pvalue), topics=len(a))


# ----------------------------------------------------------------------------
# Paper baselines
# ----------------------------------------------------------------------------

def n_runs(track: str, variant: str = "tmp-iter20bothties-few", root: Path = Path(".")) -> int:
    lb = load_leaderboard(root / EVAL.format(track=track, variant=variant))
    return lb.run_id.nunique()


def baseline_tau_table(tracks: Sequence[str], root: Path = Path("."),
                       measures: Sequence[str] = ("AVG_GRADE", "MAX_GRADE", "NUGGET_COVERAGE")) -> pd.DataFrame:
    """Paper's Kendall tau (vs official measure) for the response-graded variants, long format."""
    rows = []
    for track in tracks:
        files = sorted(glob(str(root / EMPIRICAL.format(track=track))))
        if not files:
            continue
        runs = n_runs(track, root=root)
        for line in open(files[-1]):
            d = json.loads(line)
            variant = d["Judge"].removesuffix(".eval")
            if variant in VARIANTS and d["TruthMeasure"] in MAIN_TRUTH[track] and d["EvalMeasure"] in measures:
                rows.append(dict(track=track, truth=d["TruthMeasure"], method=VARIANTS[variant],
                                 measure=d["EvalMeasure"], kendall=d["kendall"], runs=runs,
                                 one_swap=swap_resolution(runs)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Figures (static PNG; palette slots from the dataviz reference palette)
# ----------------------------------------------------------------------------

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def plot_position_excess(ex: Dict[str, pd.DataFrame], method: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(ex), figsize=(3.6 * len(ex), 3.2), sharey=True)
    for ax, (track, d) in zip(np.atleast_1d(axes), ex.items()):
        x = d.position + 1
        ax.fill_between(x, d.null_lo, d.null_hi, color=ORANGE, alpha=0.18, lw=0)
        ax.plot(x, d.null_mean, color=ORANGE, lw=2, label="random order (95% band)")
        ax.plot(x, d.observed, color=BLUE, lw=2, marker="o", ms=4, label="discovery order")
        ax.set_title(track, color=INK, fontsize=10)
        ax.set_xlabel("nugget position", color=INK2, fontsize=9)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel(f"mean max sim. to earlier ({method})", color=INK2, fontsize=9)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sweep(sweep: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tracks = list(dict.fromkeys(sweep.track))
    fig, axes = plt.subplots(1, len(tracks), figsize=(3.6 * len(tracks), 3.2), sharey=True)
    for ax, track in zip(np.atleast_1d(axes), tracks):
        for method, color in (("st", BLUE), ("tfidf", ORANGE)):
            d = sweep[(sweep.track == track) & (sweep.method == method)]
            ax.plot(d.threshold, 100 * d.share, color=color, lw=2, marker="o", ms=4,
                    label="sentence-transformers" if method == "st" else "TF-IDF")
        ax.set_title(track, color=INK, fontsize=10)
        ax.set_xlabel("similarity threshold", color=INK2, fontsize=9)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("% nuggets similar to an earlier one", color=INK2, fontsize=9)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_survivors(surv: Dict[str, pd.DataFrame], thr: float, method: str, path: Path,
                   label: Optional[str] = None) -> None:
    """Per-topic survivors, topics sorted, with the bank size behind each bar."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(surv), figsize=(3.6 * len(surv), 3.2), sharey=True)
    for ax, (track, s) in zip(np.atleast_1d(axes), surv.items()):
        d = s[s.threshold == thr].sort_values(["kept", "n"]).reset_index(drop=True)
        x = np.arange(len(d))
        ax.bar(x, d.n, width=0.8, color=GRID, label="bank size")
        ax.bar(x, d.kept, width=0.8, color=BLUE, label="kept after dedupe")
        ax.set_title(f"{track}: {d.kept.min()}-{d.kept.max()} kept", color=INK, fontsize=10)
        ax.set_xlabel("topics (sorted)", color=INK2, fontsize=9)
        _style(ax)
        ax.set_xticks([])
    np.atleast_1d(axes)[0].set_ylabel(label or f"nuggets ({method} >= {thr})", color=INK2, fontsize=9)
    h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, labelcolor=INK, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def band_samples(red: pd.DataFrame, bands: Sequence[float], per_band: int = 4, seed: int = 0) -> pd.DataFrame:
    """A few (nugget, most similar earlier nugget) pairs per similarity band, for reading by eye."""
    out = []
    edges = list(bands) + [1.0001]
    for lo, hi in zip(edges[:-1], edges[1:]):
        d = red[(red.max_prev_sim >= lo) & (red.max_prev_sim < hi)]
        if len(d):
            out.append(d.sample(min(per_band, len(d)), random_state=seed).assign(band=f"[{lo:.2f},{min(hi, 1):.2f})"))
    return pd.concat(out) if out else pd.DataFrame()


def main(argv: Optional[Sequence[str]] = None) -> None:
    from .redundancy import redundancy_table
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", nargs="+", default=["ragtime", "rag", "dragun"])
    ap.add_argument("--methods", nargs="+", default=["st", "tfidf"], choices=["st", "tfidf"])
    ap.add_argument("--root", default=".", help="repo root (for data/)")
    ap.add_argument("--out", default="outputs/bankstats")
    ap.add_argument("--figures", default="outputs/figures")
    ap.add_argument("--null-draws", type=int, default=200)
    ap.add_argument("--perm", type=int, default=1000, help="permutations for the gap test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dedupe-thresholds", type=float, nargs="+", default=[0.6, 0.7, 0.8, 0.9])
    ap.add_argument("--gap-st", type=float, default=0.8, help="similarity threshold for the gap test (ST)")
    ap.add_argument("--gap-tfidf", type=float, default=0.7, help="similarity threshold for the gap test (TF-IDF)")
    ap.add_argument("--para-st", type=float, default=0.9,
                    help="'paraphrase' rule: ST threshold (set by reading pairs, see lab notebook E1)")
    ap.add_argument("--para-tfidf", type=float, default=0.5, help="'paraphrase' rule: TF-IDF threshold")
    args = ap.parse_args(argv)

    root, out, figs = Path(args.root), Path(args.out), Path(args.figures)
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    gap_thr = {"st": args.gap_st, "tfidf": args.gap_tfidf}
    sweep_thr = np.round(np.arange(0.5, 0.951, 0.05), 2)
    grid = np.round(np.arange(0.1, 0.951, 0.05), 2)          # wide grid for matching ST and TF-IDF

    banks = {t: load_banks(root / BANK.format(track=t)) for t in args.tracks}
    embedders = {m: Embedder(m) for m in args.methods}
    vecs = {(t, m): encode_banks(banks[t], e) for t in args.tracks for m, e in embedders.items()}

    # 1. duplicates and leakage
    dup = pd.concat([duplicate_table(banks[t]).assign(track=t) for t in args.tracks])
    leak = pd.concat([leak_table(banks[t]).assign(track=t) for t in args.tracks])
    dup.to_csv(out / "duplicates.csv", index=False)
    leak.to_csv(out / "leaks.csv", index=False)
    sizes = pd.DataFrame([dict(track=t, topics=len(b), nuggets=sum(map(len, b.values())),
                               min_size=min(map(len, b.values())), max_size=max(map(len, b.values())))
                          for t, b in banks.items()]).set_index("track")
    sizes["exact_dup"] = dup[dup.kind == "exact"].groupby("track").size().reindex(sizes.index).fillna(0).astype(int)
    sizes["norm_dup"] = dup[dup.kind == "normalised"].groupby("track").size().reindex(sizes.index).fillna(0).astype(int)
    sizes["leaks"] = leak.groupby("track").size().reindex(sizes.index).fillna(0).astype(int)
    sizes["leak_share"] = sizes.leaks / sizes.nuggets
    lp = pd.DataFrame([dict(track=t, **leak_positions(banks[t], leak[leak.track == t])) for t in args.tracks])
    lp.to_csv(out / "leak_positions.csv", index=False)
    sizes.to_csv(out / "banks_summary.csv")
    print(sizes.to_string(), "\n")
    print(lp.round(3).to_string(), "\n")

    # 2. redundancy tables, sweep, band samples
    reds, sweep_rows, bands = [], [], []
    for (t, m), _ in vecs.items():
        red = redundancy_table(banks[t], embedders[m], t).assign(method=m)
        reds.append(red)
        for thr in sweep_thr:
            sweep_rows.append(dict(track=t, method=m, threshold=thr, share=float((red.max_prev_sim >= thr).sum() / len(red))))
        bands.append(band_samples(red[red.position > 0], [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], seed=args.seed).assign(method=m))
    red_all = pd.concat(reds)
    red_all.to_csv(out / "redundancy.csv", index=False)
    sweep = pd.DataFrame(sweep_rows)
    sweep.to_csv(out / "threshold_sweep.csv", index=False)
    pd.concat(bands).to_csv(out / "band_samples.csv", index=False)
    print(sweep.pivot_table(index="threshold", columns=["method", "track"], values="share").round(3).to_string(), "\n")
    top = (red_all[red_all.position > 0].sort_values("max_prev_sim", ascending=False)
           .groupby(["track", "method"]).head(15))
    top.to_csv(out / "top_pairs.csv", index=False)
    plot_sweep(sweep, figs / "redundancy_threshold_sweep.png")

    # 3. position null
    ex_rows = []
    for m in args.methods:
        ex = {t: position_excess(vecs[(t, m)], args.null_draws, args.seed) for t in args.tracks}
        plot_position_excess(ex, m, figs / f"redundancy_by_position_vs_null_{m}.png")
        ex_rows += [d.assign(track=t, method=m) for t, d in ex.items()]
    ex_all = pd.concat(ex_rows)
    ex_all.to_csv(out / "position_excess.csv", index=False)
    summ = (ex_all.assign(above=ex_all.observed > ex_all.null_hi, below=ex_all.observed < ex_all.null_lo)
            .groupby(["track", "method"])
            .agg(mean_excess=("excess", "mean"), min_excess=("excess", "min"), max_excess=("excess", "max"),
                 positions=("excess", "size"), above_band=("above", "sum"), below_band=("below", "sum")))
    summ.to_csv(out / "position_excess_summary.csv")
    print(summ.round(3).to_string(), "\n")

    # 4. gap test
    gaps = pd.DataFrame([dict(track=t, method=m, **gap_test(vecs[(t, m)], gap_thr[m], 3, args.perm, args.seed))
                         for t in args.tracks for m in args.methods])
    gaps.to_csv(out / "gap_test.csv", index=False)
    print(gaps.round(3).to_string(), "\n")

    # 5. per-topic survivors
    surv = {(t, m): survivors(vecs[(t, m)], sorted(set(args.dedupe_thresholds) | set(grid.tolist())))
            for t in args.tracks for m in args.methods}
    pd.concat([s.assign(track=t, method=m) for (t, m), s in surv.items()]).to_csv(out / "survivors.csv", index=False)
    disp = pd.concat([dispersion(s).assign(track=t, method=m) for (t, m), s in surv.items()])
    disp.to_csv(out / "survivors_dispersion.csv", index=False)
    print(disp[disp.threshold.isin(args.dedupe_thresholds)].round(3).to_string(), "\n")
    if "st" in args.methods:
        for thr in (0.7, 0.8):
            plot_survivors({t: surv[(t, "st")] for t in args.tracks}, thr, "st", figs / f"dedupe_survivors_st{int(thr*100)}.png")
    if set(args.methods) == {"st", "tfidf"}:
        agree = []
        for t in args.tracks:
            for thr in (0.7, 0.8, 0.9):
                mt = matched_threshold(surv[(t, "st")], thr, surv[(t, "tfidf")])
                agree.append(dict(track=t, **topic_agreement(surv[(t, "st")], thr, surv[(t, "tfidf")], mt)))
        agree = pd.DataFrame(agree)
        agree.to_csv(out / "survivors_st_vs_tfidf.csv", index=False)
        print(agree.round(3).to_string(), "\n")

    # 5b. 'paraphrase' rule: redundant if ST >= para_st OR TF-IDF >= para_tfidf (post hoc, set by eye)
    if set(args.methods) == {"st", "tfidf"}:
        rule = {"st": args.para_st, "tfidf": args.para_tfidf}
        para = paraphrase_table({m: red_all[red_all.method == m] for m in rule}, rule)
        para.to_csv(out / "paraphrase_flags.csv", index=False)
        ps = para.groupby("track")[["flag_st", "flag_tfidf", "flag_any"]].mean()
        both = para.groupby("track").apply(lambda g: (g.flag_st & g.flag_tfidf).sum() / max(g.flag_any.sum(), 1),
                                           include_groups=False)
        ps["overlap_of_any"] = both
        ps.to_csv(out / "paraphrase_summary.csv")
        print(f"paraphrase rule {rule}:\n", ps.round(3).to_string(), "\n")
        rows = []
        for t in args.tracks:
            for topic in banks[t]:
                V = [vecs[(t, "st")][topic], vecs[(t, "tfidf")][topic]]
                k = len(greedy_dedupe_any(V, [args.para_st, args.para_tfidf]))
                rows.append(dict(track=t, topic_id=topic, threshold=0.0, n=len(V[0]), kept=k, frac_kept=k / len(V[0])))
        ps_surv = pd.DataFrame(rows)
        ps_surv.to_csv(out / "survivors_paraphrase_rule.csv", index=False)
        pd_disp = pd.concat([dispersion(g).assign(track=t) for t, g in ps_surv.groupby("track", sort=False)])
        pd_disp.drop(columns="threshold").to_csv(out / "survivors_paraphrase_rule_dispersion.csv", index=False)
        print("survivors under the paraphrase rule:\n", pd_disp.drop(columns="threshold").round(3).to_string(), "\n")
        plot_survivors({t: g for t, g in ps_surv.groupby("track", sort=False)}, 0.0,
                       "rule", figs / "dedupe_survivors_paraphrase_rule.png",
                       label=f"nuggets kept (ST<{args.para_st} and TF-IDF<{args.para_tfidf})")

    # 6. baselines
    base = baseline_tau_table(args.tracks, root)
    base.to_csv(out / "baseline_tau_long.csv", index=False)
    wide = base.pivot_table(index=["track", "truth", "runs", "one_swap"], columns=["measure", "method"],
                            values="kendall").round(3)
    wide.to_csv(out / "baseline_tau.csv")
    print(wide.to_string())


if __name__ == "__main__":
    main()
