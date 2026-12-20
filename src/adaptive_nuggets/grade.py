"""Step 1 (the only LLM step): grade every response against every nugget of an
existing bank ONCE and store each individual grade.

Uses the paper's own prompt (`GradeNuggetAnswer`) and LLM batch runner from the
starterkit, so grades are produced exactly as in *Too Many Questions*; the only
difference is that every grade is written to disk (the starterkit keeps only
per-response totals).

Grading is done topic by topic and appended to the output file, so an interrupted
run (e.g. a Kaggle session that hits its 12 h limit) resumes where it stopped.

Examples
--------
    # whole track, endpoint from env vars (OPENAI_BASE_URL / OPENAI_MODEL / OPENAI_API_KEY)
    anb-grade --track ragtime \
        --banks data/judge-output/ragtime/tmp-iter20bothties-few.nuggets.jsonl \
        --responses trec-data/ragtime/runs/ --topics trec-data/ragtime/topics.jsonl \
        --out outputs/grades/ragtime.qwen7b.grades.jsonl

    # random sample of 200 pairs with another model, for judge calibration
    anb-grade ... --llm-config configs/llm/groq-gpt-oss-120b.yml --sample 200 --seed 1 \
        --out outputs/grades/ragtime.sample200.gptoss120b.grades.jsonl
"""

from __future__ import annotations

import argparse
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .io import append_grades, load_banks, load_grades


def _llm_config(path: Optional[str]):
    """MinimaLlmConfig from env vars, overlaid with an optional YAML file.

    YAML keys: base_url, model, api_key (or api_key_env: NAME_OF_ENV_VAR),
    max_outstanding, rpm, timeout_s, max_attempts, cache_dir, ...
    """
    import yaml
    from minima_llm import MinimaLlmConfig

    raw: dict = {}
    if path:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        env_name = raw.pop("api_key_env", None)
        if env_name:
            if not os.environ.get(env_name):
                sys.exit(f"api_key_env={env_name} is set in {path} but the env var is empty")
            raw["api_key"] = os.environ[env_name]
        raw = {k: v for k, v in raw.items() if v is not None}
    if "base_url" not in raw and not os.environ.get("OPENAI_BASE_URL"):
        sys.exit("No endpoint: set OPENAI_BASE_URL/OPENAI_MODEL (and OPENAI_API_KEY) or pass --llm-config")
    if "model" not in raw and not os.environ.get("OPENAI_MODEL"):
        sys.exit("No model: set OPENAI_MODEL or put model: in the --llm-config file")
    # minima-llm always reads OPENAI_BASE_URL/OPENAI_MODEL first, even when the YAML sets them
    for key, env in (("base_url", "OPENAI_BASE_URL"), ("model", "OPENAI_MODEL")):
        if key in raw:
            os.environ.setdefault(env, str(raw[key]))
    return MinimaLlmConfig.from_dict(raw)


def _load_reports(responses: Sequence[str]):
    from autojudge_base import load_report

    files: List[Path] = []
    for r in responses:
        p = Path(r)
        if p.is_dir():
            files += sorted(x for x in p.rglob("*") if x.is_file() and x.name.endswith((".jsonl", ".json")))
        else:
            files.append(p)
    if not files:
        sys.exit(f"No response files found in {responses}")
    reports = []
    for f in files:
        reports += load_report(f)
    return reports


def build_pairs(reports, banks, runs: Optional[Set[str]] = None, topics: Optional[Set[str]] = None,
                max_passage_chars: Optional[int] = None) -> List[dict]:
    """All (response, nugget) pairs to grade, as plain dicts."""
    pairs = []
    seen_responses: Set[Tuple[str, str]] = set()
    for rep in reports:
        run_id, topic_id = rep.metadata.run_id, str(rep.metadata.topic_id)
        if topic_id not in banks or (runs and run_id not in runs) or (topics and topic_id not in topics):
            continue
        if (run_id, topic_id) in seen_responses:
            print(f"warning: duplicate response {run_id}/{topic_id}, keeping the first", file=sys.stderr)
            continue
        seen_responses.add((run_id, topic_id))
        text = rep.get_report_text()
        if max_passage_chars and len(text) > max_passage_chars:
            text = text[:max_passage_chars]
        for n in banks[topic_id]:
            pairs.append(dict(run_id=run_id, topic_id=topic_id, nugget_id=n.nugget_id,
                              position=n.position, question=n.question, passage=text))
    return pairs


GRADE_RE = re.compile(r"\b([0-5])\b")   # the starterkit's _parse_grade pattern


def parse_grade(raw) -> Tuple[int, bool]:
    """(grade, parse_ok) for the raw text of the model's grade field.

    The grade is exactly what the starterkit's `_parse_grade` returns (first standalone digit 0-5, else 0),
    so scores stay comparable with the paper. parse_ok is False when no such digit exists: the starterkit
    then silently records 0, indistinguishable from a real 0. (minima-llm's TolerantChatAdapter does not
    enforce the Literal["0".."5"] type, so text like "N/A" reaches the parser unchanged.)
    """
    m = GRADE_RE.search("" if raw is None else str(raw))
    return (int(m.group(1)), True) if m else (0, False)


def _convert(prediction, data) -> None:
    """Starterkit conversion + keep the raw grade text and a parse flag (prompt and starterkit unchanged)."""
    from judges.shared.rubric_common import GradeNuggetAnswer
    GradeNuggetAnswer.convert_prompt_output(prediction, data)
    raw = getattr(prediction, "grade", None)
    grade, ok = parse_grade(raw)
    data.grade_raw = None if raw is None else str(raw)[:200]
    data.parse_ok = ok


def grade_pairs(pairs: List[dict], llm_config) -> List[dict]:
    """Grade pairs with the paper's GradeNuggetAnswer prompt. Returns pairs + grade fields
    (grade, reasoning, confidence, grade_raw = the model's raw grade text, parse_ok)."""
    from minima_llm.dspy_adapter import run_dspy_batch_generic
    from judges.shared.rubric_common import GradeNuggetAnswer, NuggetGradeData

    class GradeData(NuggetGradeData):
        grade_raw: Optional[str] = None
        parse_ok: Optional[bool] = None

    data = [GradeData(run_id=p["run_id"], query_id=p["topic_id"], nugget_id=p["nugget_id"],
                      question=p["question"], passage=p["passage"]) for p in pairs]
    data = run_dspy_batch_generic(data, GradeNuggetAnswer, _convert, llm_config)
    out = []
    for p, d in zip(pairs, data):
        out.append({**{k: v for k, v in p.items() if k != "passage"},
                    "grade": int(d.grade), "reasoning": d.reasoning, "confidence": d.confidence,
                    "grade_raw": d.grade_raw, "parse_ok": d.parse_ok})
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", required=True, help="label stored with every grade, e.g. ragtime")
    ap.add_argument("--banks", required=True, help="*.nuggets.jsonl with the bank to grade against")
    ap.add_argument("--responses", required=True, nargs="+", help="response dir(s) or jsonl file(s)")
    ap.add_argument("--topics", help="topics jsonl (only used to check coverage)")
    ap.add_argument("--out", required=True, help="output *.grades.jsonl (appended to; resumable)")
    ap.add_argument("--llm-config", help="YAML overlay for the endpoint (see configs/llm/)")
    ap.add_argument("--runs", nargs="*", help="only these run ids")
    ap.add_argument("--only-topics", nargs="*", help="only these topic ids")
    ap.add_argument("--sample", type=int, help="grade a random sample of N pairs (calibration)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-passage-chars", type=int, help="truncate very long responses (small context models)")
    ap.add_argument("--dry-run", action="store_true", help="count pairs and exit")
    args = ap.parse_args(argv)

    banks = load_banks(args.banks)
    reports = _load_reports(args.responses)
    pairs = build_pairs(reports, banks, set(args.runs or []) or None, set(args.only_topics or []) or None,
                        args.max_passage_chars)

    resp_topics = {p["topic_id"] for p in pairs}
    missing = [t for t in banks if t not in resp_topics]
    if missing:
        print(f"warning: {len(missing)} bank topics have no responses: {missing[:10]}", file=sys.stderr)
    if args.topics:
        from autojudge_base import load_requests_from_file
        topic_ids = {str(t.request_id) for t in load_requests_from_file(Path(args.topics))}
        absent = sorted(set(banks) - topic_ids)
        if absent:
            print(f"warning: bank topics not in topics file: {absent[:10]}", file=sys.stderr)

    if args.sample:
        rng = random.Random(args.seed)
        pairs = rng.sample(pairs, min(args.sample, len(pairs)))

    out = Path(args.out)
    done: Set[Tuple[str, str, str]] = set()
    if out.exists() and out.stat().st_size > 0:
        prev = load_grades(out)
        done = set(zip(prev["topic_id"], prev["run_id"], prev["nugget_id"]))
    todo = [p for p in pairs if (p["topic_id"], p["run_id"], p["nugget_id"]) not in done]

    n_resp = len({(p["run_id"], p["topic_id"]) for p in pairs})
    print(f"{args.track}: {len(pairs)} pairs ({n_resp} responses, {len(resp_topics)} topics); "
          f"{len(done)} already graded, {len(todo)} to go")
    if args.dry_run or not todo:
        return

    llm = _llm_config(args.llm_config)
    print(f"endpoint {llm.base_url}  model {llm.model}  max_outstanding {llm.max_outstanding}  rpm {llm.rpm}")

    # one batch per topic so progress is saved as we go
    by_topic: Dict[str, List[dict]] = {}
    for p in todo:
        by_topic.setdefault(p["topic_id"], []).append(p)
    t0 = time.time()
    n_done = 0
    fail_path = out.with_name(out.name.replace(".jsonl", "") + ".failures.jsonl")
    n_failed = 0
    n_unparsed = 0
    for i, (topic, tp) in enumerate(by_topic.items(), 1):
        try:
            graded = grade_pairs(tp, llm)
        except RuntimeError as e:
            # minima-llm aborts the whole batch if any pair keeps failing (after max_attempts
            # retries). Grade this topic pair by pair so one bad pair cannot block the rest;
            # failed pairs are logged and retried on the next run (they are not marked done).
            print(f"  topic {topic}: batch failed ({str(e)[:200]}); retrying pair by pair", flush=True)
            graded, failed = [], []
            for p in tp:
                try:
                    graded += grade_pairs([p], llm)
                except RuntimeError as e1:
                    failed.append({k: v for k, v in p.items() if k != "passage"} | {"error": str(e1)[:500]})
            if failed:
                append_grades(failed, fail_path)
                n_failed += len(failed)
                print(f"  topic {topic}: {len(failed)} pairs failed -> {fail_path} (rerun to retry)", flush=True)
        for g in graded:
            g["track"] = args.track
            g["model"] = llm.model
            n_unparsed += g.get("parse_ok") is False
        append_grades(graded, out)
        n_done += len(graded)
        rate = n_done / max(time.time() - t0, 1e-9)
        eta = (len(todo) - n_done) / rate if rate else float("nan")
        print(f"[{i}/{len(by_topic)}] topic {topic}: {len(graded)} grades  "
              f"({rate:.2f}/s, ~{eta/60:.0f} min left)", flush=True)
    print(f"done: {n_done} grades -> {out}" + (f"; {n_failed} pairs failed (rerun to retry)" if n_failed else ""))
    if n_unparsed:
        print(f"WARNING: {n_unparsed} grades had no digit 0-5 in the grade field (parse_ok=false, recorded as 0 "
              "like the starterkit); inspect grade_raw before using them", flush=True)
    if n_failed:
        sys.exit(2)


if __name__ == "__main__":
    main()
