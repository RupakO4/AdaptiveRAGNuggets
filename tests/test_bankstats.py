"""Tests for bankstats (Phase 1 analysis of the banks; no LLM, no TREC data)."""

from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_nuggets import bankstats as bs
from adaptive_nuggets.io import Nugget

ROOT = Path(__file__).resolve().parents[1]


def _bank(*questions):
    return OrderedDict(t1=[Nugget(f"q{i}", q, i) for i, q in enumerate(questions)])


def _unit(rng, n, d=16):
    v = rng.normal(size=(n, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_normalise_unifies_unicode_hyphens_case_and_trailing_punctuation():
    assert bs.normalise_question("What is X‑ray  imaging?") == bs.normalise_question("what is x-ray imaging")
    assert bs.normalise_question("Who said “hi”?") == 'who said "hi"'
    assert bs.normalise_question("A?") != bs.normalise_question("B?")


def test_duplicate_table_separates_exact_and_normalised():
    banks = _bank("What is X-ray?", "Who?", "What is X-ray?", "what is X‐ray", "Other")
    d = bs.duplicate_table(banks)
    assert list(d.kind) == ["exact", "normalised"]
    assert list(d.position) == [2, 3]
    assert list(d.earlier_position) == [0, 0]


def test_leak_table_flags_prompt_words():
    banks = _bank("What does the winner passage say?", "When was the law passed?", "Plain question?")
    d = bs.leak_table(banks)
    assert list(d.position) == [0]          # "passed" is not "passage"


def test_position_null_matches_observed_for_random_vectors():
    """With exchangeable (random) vectors, discovery order is a random order: no excess."""
    rng = np.random.default_rng(0)
    vecs = {f"t{i}": _unit(rng, 20) for i in range(30)}
    ex = bs.position_excess(vecs, R=100, seed=1)
    assert ex.position.min() == 1 and ex.position.max() == 19
    assert abs(ex.excess.mean()) < 0.02
    # and the null itself rises with position (the mechanical max-of-more effect)
    assert ex.null_mean.iloc[-1] > ex.null_mean.iloc[0] + 0.1


def test_position_excess_detects_planted_late_duplicates():
    rng = np.random.default_rng(0)
    vecs = {}
    for i in range(20):
        V = _unit(rng, 20)
        V[15:] = V[:5] + 0.05 * rng.normal(size=(5, 16))   # last five repeat the first five
        vecs[f"t{i}"] = V / np.linalg.norm(V, axis=1, keepdims=True)
    ex = bs.position_excess(vecs, R=100, seed=1).set_index("position")
    assert (ex.loc[15:19, "excess"] > 0.2).all()
    assert (ex.loc[15:19, "p_greater"] < 0.05).all()


def test_expected_close_share():
    # n=4: pairs 6; gap<=1: 3 pairs; gap<=3: all 6
    assert bs.expected_close_share(4, 1) == pytest.approx(0.5)
    assert bs.expected_close_share(4, 3) == pytest.approx(1.0)


def test_gap_test_detects_adjacent_duplicates_and_not_far_ones():
    rng = np.random.default_rng(0)
    near, far = {}, {}
    for i in range(20):
        V = _unit(rng, 20)
        W = V.copy()
        V[1], W[19] = V[0], W[0]            # duplicate right after vs 19 positions later
        near[f"t{i}"], far[f"t{i}"] = V, W
    g_near = bs.gap_test(near, 0.95, max_gap=3, R=200)
    g_far = bs.gap_test(far, 0.95, max_gap=3, R=200)
    assert g_near["share_within_gap"] == 1.0 and g_near["p_greater"] < 0.01
    assert g_far["share_within_gap"] == 0.0 and g_far["p_greater"] > 0.5


def test_survivors_and_dispersion():
    rng = np.random.default_rng(0)
    clean = _unit(rng, 10)
    dup = np.repeat(clean[:2], 5, axis=0)        # 10 nuggets, only 2 distinct
    surv = bs.survivors({"clean": clean, "dup": dup}, [0.99])
    kept = surv.set_index("topic_id").kept
    assert kept["clean"] == 10 and kept["dup"] == 2
    d = bs.dispersion(surv).iloc[0]
    assert d.removal_rate == pytest.approx(8 / 20)
    assert d.dispersion > 1                          # far more spread than independent removal


def test_matched_threshold_and_agreement():
    a = pd.DataFrame(dict(topic_id=["x", "y", "z"] * 2, threshold=[0.8] * 3 + [0.9] * 3,
                          n=10, kept=[5, 7, 9, 8, 9, 10]))
    b = pd.DataFrame(dict(topic_id=["x", "y", "z"] * 2, threshold=[0.6] * 3 + [0.7] * 3,
                          n=10, kept=[4, 6, 8, 5, 7, 9]))
    a["frac_kept"], b["frac_kept"] = a.kept / a.n, b.kept / b.n
    assert bs.matched_threshold(a, 0.8, b) == 0.7          # 21 kept in both
    assert bs.topic_agreement(a, 0.8, b, 0.7)["spearman"] == pytest.approx(1.0)


def test_baseline_table_on_paper_data():
    if not (ROOT / "data/empirical_data").exists():
        pytest.skip("paper data not present")
    t = bs.baseline_tau_table(["ragtime", "rag", "dragun"], ROOT)
    assert set(t.method) == set(bs.VARIANTS.values())
    assert dict(t.groupby("track").runs.first()) == {"rag": 22, "ragtime": 11, "dragun": 28}
    # value quoted in docs/repo-overview.md
    v = t[(t.track == "ragtime") & (t.truth == "nugget_coverage") & (t.method == "PrefNugget")
          & (t.measure == "AVG_GRADE")].kendall.item()
    assert v == pytest.approx(0.782, abs=5e-4)


def test_leak_regex_ignores_legitimate_passage():
    banks = _bank("How did Title IX's passage in 1972 change sports?", "What biblical passage is cited?",
                  "Which countries border Morocco as mentioned in the passage?", "What does the loser say?")
    assert list(bs.leak_table(banks).position) == [2, 3]


def test_greedy_dedupe_any_uses_union_of_embedders():
    a = np.eye(3)                                   # embedder A: all distinct
    b = np.array([[1, 0], [1, 0], [0, 1.0]])        # embedder B: 0 and 1 identical
    assert bs.greedy_dedupe_any([a, a], [0.9, 0.9]) == [0, 1, 2]
    assert bs.greedy_dedupe_any([a, b], [0.9, 0.9]) == [0, 2]


def test_leak_positions_late_share():
    banks = OrderedDict(t=[Nugget(f"q{i}", f"q{i}", i) for i in range(10)])
    leaks = pd.DataFrame(dict(topic_id=["t"] * 3, position=[7, 8, 9], match="winner", question="x"))
    d = bs.leak_positions(banks, leaks)
    assert d["share_late"] == 1.0 and d["share_late_all"] == 0.5 and d["top3_topics_share"] == 1.0
