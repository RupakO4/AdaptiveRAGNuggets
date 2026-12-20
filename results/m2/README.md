# results/m2: raw result files behind the M2 deck (18 Dec 2026)

These are the files that `notebooks/m2_analysis.ipynb` reads. They were copied from the working output folder
(`outputs/`, which is not tracked) on 20 Dec 2026 and are not edited, except where noted: the prompt-leak columns
are dropped because that analysis was not presented at M2. Lab notebook entries (`docs/lab_notebook.md`) are E1
for the bank analysis, E3 for the Mac judge and E4 for the Kaggle judge.

## Files

| File | What it is | Command that made it (commit) | Used in |
|---|---|---|---|
| `bankstats/banks_summary.csv` | Topics, nuggets, min/max bank size, exact and invisible duplicates per track. Columns `leaks`, `leak_share` dropped. | `anb-bankstats --tracks ragtime rag dragun --out outputs/bankstats --figures outputs/figures` (1) | Data slide; notebook §1 |
| `bankstats/threshold_sweep.csv` | Share of nuggets whose most similar earlier nugget (same topic) is ≥ threshold, 0.50-0.95, for MiniLM (`st`) and TF-IDF (`tfidf`). | same (1) | Findings slide; §2a, fig2 |
| `bankstats/band_samples.csv` | 4 random nugget pairs per similarity band per track and method (seed 0), used to choose the 0.9 / 0.5 cut-offs by reading. Column `leaks_prompt` dropped. | same (1) | Findings slide; §2b |
| `bankstats/paraphrase_flags.csv` | Per nugget: flagged by MiniLM ≥ 0.9, TF-IDF ≥ 0.5, either (the repeat rule). | same (1) | Findings slide; §2c, fig3 |
| `bankstats/paraphrase_summary.csv` | Share flagged per track (`flag_any` is the repeat rule). | same (1) | Findings slide; §2c |
| `bankstats/survivors_paraphrase_rule.csv` | Per topic: nuggets kept after greedy de-duplication under the repeat rule. | same (1) | §2d, fig4 |
| `bankstats/survivors_paraphrase_rule_dispersion.csv` | Per track: mean/sd/min/max kept, removal rate, binomial dispersion index. | same (1) | §2d |
| `bankstats/duplicates.csv` | The 12 invisible duplicates (same text after Unicode normalisation, different raw text). | same (1) | Findings slide; §3 (recomputed independently and checked) |
| `bankstats/top_pairs.csv` | The 15 most similar (nugget, earlier nugget) pairs per track and method. Column `leaks_prompt` dropped. | same (1) | background for §2 |
| `bankstats/baseline_tau.csv`, `baseline_tau_long.csv` | The paper's Kendall tau per method, measure and truth, read from `data/empirical_data/`, with the number of systems and the tau of one swap. | same (1) | background (paper setup slide) |
| `grades/kiddie.qwen3-4b-mlx.grades.jsonl` | 100 grades (4 kiddie systems × 25 nuggets) by Qwen3-4B-Instruct-2507, 4-bit MLX, on the Mac. Predates the `grade_raw`/`parse_ok` fields. | `anb-grade --track kiddie --banks tests/fixtures/kiddie.nuggets.jsonl --responses prefnugget-starterkit/data/kiddie/runs/repgen --llm-config configs/llm/mlx-local.yml --out outputs/grades/kiddie.qwen3-4b-mlx.grades.jsonl` (2) | Findings slide; §4, §5 |
| `grades/kiddie.qwen2.5-7b.grades.jsonl` | The same 100 pairs graded by Qwen2.5-7B-Instruct (fp16, vLLM 0.33.0, Kaggle 2× T4). | `anb-grade --track kiddie --banks tests/fixtures/kiddie.nuggets.jsonl --responses prefnugget-starterkit/data/kiddie/runs/repgen --out …` inside `notebooks/kaggle_grade.ipynb` (3) | Findings slide; §4, §5 |
| `grades/bench_long.qwen2.5-7b.grades.jsonl` | 150 grades (6 synthetic ~10k-character reports × 25 nuggets) by the same 7B, for speed at realistic lengths. Run ids `long0`-`long5`. | `anb-bench --banks tests/fixtures/kiddie.nuggets.jsonl --responses prefnugget-starterkit/data/kiddie/runs/repgen --n-passages 6 --target-chars 10000 --seed 0 --out-json … --out-grades …` (3) | Findings, next-steps slides; §5 |
| `kaggle/summary.json` | The Kaggle run: GPUs, versions, setup times, kiddie and long-prompt throughput, tokens per grade, grade counts, estimated hours per track. | `notebooks/kaggle_grade.ipynb` (3) | Next-steps slide (~17 GPU-hours); §5c, fig8 |
| `kaggle/long.json` | The `anb-bench` output alone (identical to `summary.json["long"]`). | (3) | §5c |
| `figures/fig1-fig8*.png` | Figures written by `notebooks/m2_analysis.ipynb`. | `HF_HUB_OFFLINE=1 jupyter nbconvert --to notebook --execute --inplace notebooks/m2_analysis.ipynb` | notebook |

1. Run on 13 Dec 2026 on the Mac with `HF_HUB_OFFLINE=1` (embedder `sentence-transformers/all-MiniLM-L6-v2` from the
   local cache, snapshot `1110a243`; TF-IDF on word 1-2 grams per topic; seed 0). The code is `bankstats.py` as committed
   in `53dd16d` on the development branch (`prelim-results`); it is unchanged in this branch. Reproduced on 20 Dec 2026
   from this branch: every value in every file above is identical (the only byte differences are the dropped leak
   columns). Set `RECOMPUTE = True` in the notebook to rerun it.
2. Run on 13 Dec 2026 (lab notebook E3) with code at `c2e811e` on `prelim-results` plus `configs/llm/mlx-local.yml`,
   against `mlx_lm.server --model mlx-community/Qwen3-4B-Instruct-2507-4bit --port 8080` (mlx-lm 0.32.2).
3. Run on 16 Dec 2026 (lab notebook E4) as a private Kaggle notebook on GPU T4 ×2 (vLLM 0.33.0, torch 2.14.0+cu130,
   `--dtype half --tensor-parallel-size 2 --enforce-eager --seed 0`). The code came from a private Kaggle dataset made
   with `git archive` of commit `11212ba` on `prelim-results`.

## Licence check: no TREC data in these files

`.gitignore` excludes `outputs/` because grade files can contain text from TREC system answers. None of these do:

- The grade files hold only the kiddie topics (`leaf`, `cloud`, `bee`, `earthworms`, `hibernation`) and the runs
  `run1`-`run4` (kiddie) or `long0`-`long5` (kiddie answers concatenated). Kiddie is the starterkit's synthetic practice
  data. Checked on 20 Dec 2026: none of the 68 TREC topic ids in the three banks, and no `msmarco` document id, occurs
  in any grade file.
- The grade files store the nugget question, the grade and the judge's reasoning, not the answer text.
- The bank-analysis files quote nugget questions from `data/judge-output/`, which is public in the paper's repository
  and already in this repository.
- Nothing here was copied from `trec-data/`.
