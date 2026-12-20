"""Tests for the analysis pipeline (no LLM, no TREC data needed)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_nuggets import metaeval
from adaptive_nuggets.adaptive import Rule, compare_rule, select, uniform_sizes
from adaptive_nuggets.io import load_banks, load_leaderboard, system_scores
from adaptive_nuggets.saturation import first_k, run as run_saturation
from adaptive_nuggets.scoring import GradeCube, grading_cost, leaderboard, score_matrix, topic_scores

from synthetic import make_track

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def track():
    grades, truth = make_track(seed=1)
    return GradeCube.from_grades(grades), truth


def test_banks_keep_discovery_order():
    p = ROOT / "data/judge-output/ragtime/tmp-iter20bothties-few.nuggets.jsonl"
    if not p.exists():
        pytest.skip("paper banks not present")
    banks = load_banks(p)
    assert len(banks) == 16
    assert all(n.position == i for b in banks.values() for i, n in enumerate(b))
    assert 11 <= min(len(b) for b in banks.values()) and max(len(b) for b in banks.values()) <= 20


def test_leaderboard_formats_and_all_row():
    p = ROOT / "data/judge-output/ragtime/tmp-iter20bothties-few.eval.txt"
    if not p.exists():
        pytest.skip("paper eval file not present")
    lb = load_leaderboard(p)
    s_all = system_scores(lb, "AVG_GRADE", use_all_row=True)
    s_mean = system_scores(lb, "AVG_GRADE", use_all_row=False)
    assert np.allclose(s_all.sort_index(), s_mean.sort_index())  # 'all' == mean over topics
    truth = load_leaderboard(FIX / "kiddie_fake.eval.ir_measures.txt")
    assert set(truth.columns) == {"run_id", "topic_id", "measure", "value"}
    assert truth["measure"].iloc[0] == "RELEVANCE"


def test_scoring_measures():
    from adaptive_nuggets.scoring import TopicGrades
    tg = TopicGrades("t", ["a", "b"], ["n0", "n1", "n2"], ["q0", "q1", "q2"],
                     np.array([[5, 3, 0], [4, 4, np.nan]], float))
    assert np.allclose(topic_scores(tg, [0, 1, 2], "AVG_GRADE"), [8 / 3, 8 / 3])  # NaN counts as 0
    assert np.allclose(topic_scores(tg, [0, 1, 2], "MAX_GRADE"), [5, 4])
    assert np.allclose(topic_scores(tg, [0, 1, 2], "COVERED_COUNT"), [1, 2])
    assert np.allclose(topic_scores(tg, [1], "NUGGET_COVERAGE"), [0, 1])


def test_full_bank_tau_is_one_against_itself(track):
    cube, _ = track
    full = cube.full_selection()
    s = score_matrix(cube, full, "AVG_GRADE").mean(axis=1)
    assert metaeval.kendall(s, s) == pytest.approx(1.0)
    lb = leaderboard(cube, full)
    assert set(lb.measure) == {"AVG_GRADE", "MAX_GRADE", "NUGGET_COVERAGE", "COVERED_COUNT"}


def test_bootstrap_interval_contains_point(track):
    cube, truth = track
    tr = truth.pivot_table(index="run_id", columns="topic_id", values="value")
    iv = metaeval.bootstrap_tau(score_matrix(cube, cube.full_selection(), "AVG_GRADE"), tr, B=200)
    assert iv.lo <= iv.point <= iv.hi
    assert metaeval.swap_resolution(11) == pytest.approx(2 / 55)


def test_saturation_shapes(track):
    cube, truth = track
    tr = truth.pivot_table(index="run_id", columns="topic_id", values="value")
    df = run_saturation(cube, {"truth": tr}, K=6, R=10, B=50, seed=0, measures=["AVG_GRADE"])
    assert set(df.order) == {"first-k", "random-k"}
    assert set(df.reference) == {"self:full-bank", "truth"}
    last = df[(df.k == 6) & (df.order == "first-k")]
    assert (last.mean_size <= 6).all()
    assert grading_cost(cube, first_k(cube, 3)) == sum(len(tg.runs) * min(3, tg.n_nuggets) for tg in cube.topics.values())


def test_adaptive_rule_and_baselines(track):
    cube, truth = track
    rule = Rule(grade_corr=0.9, stability=0.9, patience=2, min_k=3)
    sel = select(cube, rule)
    assert all(1 <= len(c) <= cube.topics[t].n_nuggets for t, c in sel.items())
    sizes = uniform_sizes(cube, 50)
    assert sum(sizes.values()) == 50 and max(sizes.values()) - min(sizes.values()) <= 1
    tr = truth.pivot_table(index="run_id", columns="topic_id", values="value")
    df = compare_rule(cube, rule, {"truth": tr}, measures=["AVG_GRADE"], R=5, B=50)
    assert {"adaptive", "first-k uniform", "full bank", "random-k uniform"} <= set(df.selection)
    full_row = df[(df.selection == "full bank") & (df.reference == "self:full-bank")]
    assert full_row.tau.iloc[0] == pytest.approx(1.0)
    assert (df[df.selection == "adaptive"].cost_saved >= 0).all()


def test_missing_responses_and_export(tmp_path):
    grades, _ = make_track(n_runs=6, n_topics=4, seed=3)
    grades = grades[~((grades.run_id == "run05") & (grades.topic_id.isin(["t000", "t001"])))]  # run05 skips 2 topics
    cube = GradeCube.from_grades(grades)
    assert cube.missing_responses() == {"run05": 2}
    assert "run05" not in cube.complete_runs()
    sm = score_matrix(cube, cube.full_selection(), "AVG_GRADE")
    assert (sm.loc["run05", ["t000", "t001"]] == 0).all()        # missing -> 0, like fix_aggregate

    import json
    from adaptive_nuggets.export import main as export_main
    gfile = tmp_path / "g.grades.jsonl"
    gfile.write_text("\n".join(json.dumps(r) for r in grades.to_dict("records")))
    out = tmp_path / "lb.eval.txt"
    export_main(["--grades", str(gfile), "--track", "synthetic", "--first-k", "3", "--out", str(out)])
    lb = load_leaderboard(out)
    assert set(lb.measure) == {"AVG_GRADE", "MAX_GRADE", "NUGGET_COVERAGE", "COVERED_COUNT"}
    assert np.allclose(system_scores(lb, "AVG_GRADE", True), system_scores(lb, "AVG_GRADE", False))
