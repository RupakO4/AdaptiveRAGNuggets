"""Adaptive nugget banks for RAG evaluation.

Pipeline (see PROJECT_PLAN.md):
    grade      -> grade every response x nugget of the existing banks ONCE (only LLM step)
    scoring    -> score any subset of nuggets from the stored grades (no LLM)
    metaeval   -> Kendall tau vs a reference leaderboard, with topic bootstrap
    saturation -> RQ1: tau as the bank grows 1..20 (first-k vs random-k)
    signals    -> label-free saturation signals (redundancy, discrimination, rank stability)
    adaptive   -> RQ2/RQ3: per-topic bank sizes from the signals, compared with fixed-k at equal size
"""

__version__ = "0.1.0"
