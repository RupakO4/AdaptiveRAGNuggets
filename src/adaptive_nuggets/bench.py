"""Throughput of the grading endpoint on LONG prompts, without TREC data (Kaggle smoke test, lab notebook E4).

Kiddie responses are a few sentences, but real TREC reports run to thousands of tokens, so timing kiddie alone
underestimates the cost per grade. This builds long synthetic passages by concatenating shuffled kiddie
responses (default ~10k characters, about 2.5k tokens), grades every passage against every kiddie nugget with the
paper's prompt (`grade_pairs`, same path as anb-grade), and reports grades per second, tokens per grade, the
parse rate and hours per track. Token counts come from vLLM's Prometheus counters (/metrics) when the endpoint
is vLLM, else they are left empty.

    anb-bench --banks tests/fixtures/kiddie.nuggets.jsonl \
        --responses prefnugget-starterkit/data/kiddie/runs/repgen \
        --n-passages 6 --target-chars 10000 --out-json outputs/bench/long.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .grade import _llm_config, _load_reports, grade_pairs
from .io import append_grades, load_banks

# Grades needed per track = runs x topics x mean bank size (eval-file run sets, lab notebook E2; "full" = pilot
# Table 2 run counts with the same topics and bank sizes; see docs/data_access.md).
TRACK_GRADES = {
    "ragtime (11 runs)": round(11 * 16 * 17.9),
    "rag (22 runs)": round(22 * 22 * 19.7),
    "dragun (28 runs)": 28 * 30 * 20,
    "ragtime full (59 runs)": round(59 * 16 * 17.9),
    "rag full (51 runs)": round(51 * 22 * 19.7),
}

_METRIC_RE = re.compile(r"^(vllm:(?:prompt|generation)_tokens_total)(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$")


def vllm_counters(base_url: str, timeout: float = 5.0) -> Optional[Dict[str, float]]:
    """Cumulative prompt/generation token counters from a vLLM server's /metrics (None if unavailable)."""
    root = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
    try:
        text = urllib.request.urlopen(f"{root}/metrics", timeout=timeout).read().decode()
    except Exception:
        return None
    out = {"prompt": 0.0, "generation": 0.0}
    found = False
    for line in text.splitlines():
        m = _METRIC_RE.match(line)
        if m:
            out["prompt" if "prompt" in m.group(1) else "generation"] += float(m.group(2))
            found = True
    return out if found else None


def kiddie_texts(responses: Sequence[str]) -> List[str]:
    return [r.get_report_text() for r in _load_reports(responses)]


def long_passages(texts: Sequence[str], n: int, target_chars: int, seed: int = 0) -> List[str]:
    """n passages, each shuffled responses joined until >= target_chars (different order per passage)."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        parts: List[str] = []
        while sum(len(p) + 2 for p in parts) < target_chars:
            pool = list(texts)
            rng.shuffle(pool)
            parts += pool
        passage, k = "", 0
        while len(passage) < target_chars:
            passage += ("\n\n" if passage else "") + parts[k]
            k += 1
        out.append(passage)
    return out


def make_pairs(banks, passages: Sequence[str]) -> List[dict]:
    pairs = []
    for i, passage in enumerate(passages):
        for topic, nuggets in banks.items():
            for n in nuggets:
                pairs.append(dict(run_id=f"long{i}", topic_id=topic, nugget_id=n.nugget_id, position=n.position,
                                  question=n.question, passage=passage))
    return pairs


def timed_grade(pairs: List[dict], llm) -> tuple[dict, List[dict]]:
    """Grade pairs; return (stats, graded rows). Stats: seconds, grades/s, tokens per grade (vLLM only)."""
    c0 = vllm_counters(llm.base_url)
    t0 = time.time()
    graded = grade_pairs(pairs, llm)
    dt = time.time() - t0
    c1 = vllm_counters(llm.base_url)
    n = len(graded)
    stats = {
        "n_grades": n,
        "seconds": round(dt, 2),
        "grades_per_s": round(n / dt, 3) if dt > 0 else None,
        "passage_chars_mean": round(sum(len(p["passage"]) for p in pairs) / max(n, 1), 1),
        "parse_ok_rate": round(sum(bool(g.get("parse_ok")) for g in graded) / max(n, 1), 4),
        "grade_counts": {str(k): sum(g["grade"] == k for g in graded) for k in range(6)},
    }
    if c0 and c1:
        stats["prompt_tokens_per_grade"] = round((c1["prompt"] - c0["prompt"]) / max(n, 1), 1)
        stats["generation_tokens_per_grade"] = round((c1["generation"] - c0["generation"]) / max(n, 1), 1)
    return stats, graded


def hours_per_track(grades_per_s: Optional[float]) -> Dict[str, Optional[float]]:
    if not grades_per_s:
        return {k: None for k in TRACK_GRADES}
    return {k: round(v / grades_per_s / 3600, 2) for k, v in TRACK_GRADES.items()}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--banks", required=True)
    ap.add_argument("--responses", required=True, nargs="+", help="kiddie response files or directory")
    ap.add_argument("--n-passages", type=int, default=6)
    ap.add_argument("--target-chars", type=int, default=10000, help="~4 characters per token")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm-config", help="YAML endpoint config (else OPENAI_* env vars)")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-grades", help="optional: also save the graded rows (*.grades.jsonl)")
    args = ap.parse_args(argv)

    banks = load_banks(args.banks)
    passages = long_passages(kiddie_texts(args.responses), args.n_passages, args.target_chars, args.seed)
    pairs = make_pairs(banks, passages)
    llm = _llm_config(args.llm_config)
    print(f"bench: {len(pairs)} pairs ({len(passages)} passages of ~{args.target_chars} chars x "
          f"{sum(len(v) for v in banks.values())} nuggets) -> {llm.base_url}", flush=True)
    stats, graded = timed_grade(pairs, llm)
    stats.update(n_passages=args.n_passages, target_chars=args.target_chars, seed=args.seed, model=llm.model,
                 max_outstanding=llm.max_outstanding, hours_per_track=hours_per_track(stats["grades_per_s"]),
                 track_grades=TRACK_GRADES)
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2))
    if args.out_grades:
        for g in graded:
            g.update(track="bench-long", model=llm.model)
        append_grades(graded, args.out_grades)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
