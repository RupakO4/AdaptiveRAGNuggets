"""End-to-end grading on the kiddie data against a fake local LLM server.
Checks: grades saved per nugget, resume, YAML-only config, failure handling,
and exact agreement with the starterkit's own aggregation."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("judges.shared.rubric_common", reason="starterkit not installed")

ROOT = Path(__file__).resolve().parents[1]
KIDDIE = ROOT / "prefnugget-starterkit/data/kiddie"
BANK = Path(__file__).parent / "fixtures/kiddie.nuggets.jsonl"


@pytest.fixture(scope="module")
def server():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    proc = subprocess.Popen([sys.executable, str(Path(__file__).parent / "fake_llm.py"), str(port)])
    time.sleep(0.8)
    yield f"http://127.0.0.1:{port}/v1"
    proc.terminate()


def _run_grade(args, env_extra=None, clean_env=True):
    env = {k: v for k, v in os.environ.items() if not (clean_env and k.startswith("OPENAI_"))}
    env.update(env_extra or {})
    return subprocess.run([sys.executable, "-m", "adaptive_nuggets.grade", *args], env=env,
                          capture_output=True, text=True, cwd=ROOT)


def test_grade_with_yaml_only_resume_and_parity(server, tmp_path):
    cfg = tmp_path / "llm.yml"
    cfg.write_text(f"base_url: {server}\nmodel: fake\napi_key: x\nmax_outstanding: 4\nrpm: 0\n")
    out = tmp_path / "kiddie.grades.jsonl"
    args = ["--track", "kiddie", "--banks", str(BANK), "--responses", str(KIDDIE / "runs/repgen"),
            "--topics", str(KIDDIE / "topics/kiddie-topics.jsonl"), "--llm-config", str(cfg), "--out", str(out)]
    r = _run_grade(args)            # no OPENAI_* env vars at all
    assert r.returncode == 0, r.stderr[-2000:]
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == 4 * 25      # 4 runs x 25 nuggets
    assert {"grade", "position", "nugget_id", "reasoning", "model"} <= set(rows[0])
    r2 = _run_grade(args)           # resume: nothing left to do
    assert "0 to go" in r2.stdout
    assert len(out.read_text().splitlines()) == 100

    # parity with the starterkit's aggregation on the same grades
    from judges.shared.rubric_common import NuggetGradeData, compute_nugget_aggregates
    from adaptive_nuggets.io import load_grades
    from adaptive_nuggets.scoring import GradeCube, leaderboard
    g = load_grades(out)
    data = [NuggetGradeData(run_id=x.run_id, query_id=x.topic_id, nugget_id=x.nugget_id, question=x.question,
                            passage="", grade=int(x.grade)) for x in g.itertuples()]
    per_topic = g.groupby("topic_id").nugget_id.nunique().to_dict()
    agg = compute_nugget_aggregates(data, per_topic, grade_threshold=4)
    lb = leaderboard(GradeCube.from_grades(g), GradeCube.from_grades(g).full_selection())
    lb = lb.set_index(["run_id", "topic_id", "measure"]).value
    for key, a in agg.items():
        run, topic = key.split(":")
        assert lb[(run, topic, "AVG_GRADE")] == pytest.approx(a.avg_grade)
        assert lb[(run, topic, "MAX_GRADE")] == pytest.approx(a.max_grade)
        assert lb[(run, topic, "NUGGET_COVERAGE")] == pytest.approx(a.coverage_score)
        assert lb[(run, topic, "COVERED_COUNT")] == pytest.approx(a.covered_count)


def test_failed_pairs_are_logged_not_blocking(server, tmp_path):
    bank = tmp_path / "bank.jsonl"
    nb = {q: {"question": q, "question_id": f"id{i}", "query_id": "leaf"}
          for i, q in enumerate(["Why do leaves change color?", "FAILME what is this?", "What is chlorophyll?"])}
    bank.write_text(json.dumps({"query_id": "leaf", "title_query": "leaf", "nugget_bank": nb}) + "\n")
    cfg = tmp_path / "llm.yml"
    cfg.write_text(f"base_url: {server}\nmodel: fake\napi_key: x\nmax_attempts: 2\nrpm: 0\n")
    out = tmp_path / "g.grades.jsonl"
    r = _run_grade(["--track", "kiddie", "--banks", str(bank), "--responses", str(KIDDIE / "runs/repgen"),
                    "--llm-config", str(cfg), "--out", str(out)])
    assert r.returncode == 2, r.stdout[-2000:] + r.stderr[-2000:]
    good = [json.loads(l) for l in out.read_text().splitlines()]
    failed = [json.loads(l) for l in (tmp_path / "g.grades.failures.jsonl").read_text().splitlines()]
    assert len(good) == 4 * 2 and len(failed) == 4
    assert all("FAILME" in f["question"] for f in failed)


def test_parse_grade_matches_starterkit():
    from judges.shared.rubric_common import _parse_grade
    from adaptive_nuggets.grade import parse_grade
    # raw grade text -> (grade, parse_ok); the grade always equals the starterkit's _parse_grade
    cases = {"4": (4, True), " 5\n": (5, True), "Grade: 3": (3, True), "3/5": (3, True), "0": (0, True),
             "4.5": (4, True), "-1": (1, True),            # starterkit quirks, kept for parity
             "N/A": (0, False), "not applicable": (0, False), "": (0, False), "10": (0, False), None: (0, False)}
    for raw, expected in cases.items():
        assert parse_grade(raw) == expected, raw
        assert parse_grade(raw)[0] == _parse_grade("" if raw is None else raw), raw


def test_unparsed_grades_are_flagged(server, tmp_path):
    bank = tmp_path / "bank.jsonl"
    nb = {q: {"question": q, "question_id": f"id{i}", "query_id": "leaf"}
          for i, q in enumerate(["Why do leaves change color?", "NOGRADE what is this?"])}
    bank.write_text(json.dumps({"query_id": "leaf", "title_query": "leaf", "nugget_bank": nb}) + "\n")
    cfg = tmp_path / "llm.yml"
    cfg.write_text(f"base_url: {server}\nmodel: fake\napi_key: x\nmax_attempts: 2\nrpm: 0\n")
    out = tmp_path / "g.grades.jsonl"
    r = _run_grade(["--track", "kiddie", "--banks", str(bank), "--responses", str(KIDDIE / "runs/repgen"),
                    "--llm-config", str(cfg), "--out", str(out)])
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "4 grades had no digit 0-5" in r.stdout
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    bad = [x for x in rows if "NOGRADE" in x["question"]]
    good = [x for x in rows if "NOGRADE" not in x["question"]]
    assert len(bad) == 4 and all(x["parse_ok"] is False and x["grade"] == 0 and x["grade_raw"] == "not applicable"
                                 for x in bad)
    assert len(good) == 4 and all(x["parse_ok"] is True and x["grade_raw"] == str(x["grade"]) for x in good)


def test_bench_long_prompts(server, tmp_path):
    from adaptive_nuggets.bench import hours_per_track, long_passages, make_pairs, TRACK_GRADES
    from adaptive_nuggets.io import load_banks
    ps = long_passages(["aaa bbb", "ccc ddd eee", "fff"], n=3, target_chars=100, seed=0)
    assert len(ps) == 3 and all(len(p) >= 100 for p in ps) and len(set(ps)) > 1
    assert len(make_pairs(load_banks(BANK), ps)) == 3 * 25
    assert hours_per_track(None)["dragun (28 runs)"] is None
    assert hours_per_track(1.0)["dragun (28 runs)"] == round(TRACK_GRADES["dragun (28 runs)"] / 3600, 2)

    cfg = tmp_path / "llm.yml"
    cfg.write_text(f"base_url: {server}\nmodel: fake\napi_key: x\nmax_outstanding: 4\nrpm: 0\n")
    out = tmp_path / "bench.json"
    r = subprocess.run([sys.executable, "-m", "adaptive_nuggets.bench", "--banks", str(BANK),
                        "--responses", str(KIDDIE / "runs/repgen"), "--n-passages", "2", "--target-chars", "3000",
                        "--llm-config", str(cfg), "--out-json", str(out), "--out-grades", str(tmp_path / "b.grades.jsonl")],
                       capture_output=True, text=True, cwd=ROOT,
                       env={k: v for k, v in os.environ.items() if not k.startswith("OPENAI_")})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    st = json.loads(out.read_text())
    assert st["n_grades"] == 50 and st["parse_ok_rate"] == 1.0 and st["passage_chars_mean"] >= 3000
    assert st["prompt_tokens_per_grade"] > 3000 / 4 and st["generation_tokens_per_grade"] == 30
    assert set(st["hours_per_track"]) == set(TRACK_GRADES)
    assert len((tmp_path / "b.grades.jsonl").read_text().splitlines()) == 50
