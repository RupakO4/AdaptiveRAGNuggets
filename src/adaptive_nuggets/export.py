"""Write a leaderboard file for a nugget subset, from stored grades (no LLM).

Use it to get official numbers without local truth files: upload the file to the TREC
Auto-Judge meta-evaluation service (see prefnugget-starterkit/README.md, "Meta-evaluation
service", and documentation/README.md for TIRA uploads). Format: tot
(run measure topic value), like the paper's eval.txt and the TIRA skeleton.

    anb-export-leaderboard --grades outputs/grades/ragtime.qwen2.5-7b.grades.jsonl --track ragtime \
        --first-k 5 --out outputs/leaderboards/ragtime.first5.eval.txt
    anb-export-leaderboard ... --rule grade_corr=0.9 stability=0.95 --out outputs/leaderboards/ragtime.adaptive.eval.txt
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import numpy as np

from .adaptive import Rule, select
from .io import write_leaderboard_tot
from .saturation import first_k, load_cube
from .scoring import grading_cost, leaderboard


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grades", required=True, nargs="+")
    ap.add_argument("--track", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--first-k", type=int, help="first k nuggets per topic (default: full bank)")
    g.add_argument("--rule", nargs="*", help="adaptive rule as key=value pairs (see anb-adaptive)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    cube = load_cube(args.grades, args.track)
    if args.first_k:
        sel = first_k(cube, args.first_k)
    elif args.rule:
        kv = dict(s.split("=", 1) for s in args.rule)
        sel = select(cube, Rule(**{k: (int(v) if k in ("patience", "min_k", "max_k") else float(v)) for k, v in kv.items()}))
    else:
        sel = cube.full_selection()
    write_leaderboard_tot(leaderboard(cube, sel), args.out)
    sizes = [len(c) for c in sel.values()]
    print(f"wrote {args.out}: {len(cube.runs)} runs, {len(sel)} topics, "
          f"{np.mean(sizes):.1f} nuggets/topic on average, {grading_cost(cube, sel)} grading calls")


if __name__ == "__main__":
    main()
