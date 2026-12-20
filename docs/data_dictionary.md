# Data dictionary: what is in the project (16 Dec 2026)

For each kind of file: where it is, what one row means, the columns, the first rows, and how we use it.
Missing data (TREC answers, topics, official scores) is described in `docs/data_access.md`.

Contents: **A** the paper's data (`data/`) · **B** the starter kit's practice data (`prefnugget-starterkit/data/kiddie/`)
· **C** our outputs (`outputs/`) · **D** test fixtures and configs.

---

## A. The paper's data (`data/`, from the *Too Many Questions* appendix; do not modify)

### A1. Nugget banks: `data/judge-output/<track>/<variant>.nuggets.jsonl`

**One line = one topic**, with its nugget bank as a JSON object whose keys are the questions, in the order the
method found them (discovery order). Our code flattens it to one row per nugget (`adaptive_nuggets.io.load_banks`).

| Field | Type | Meaning |
|---|---|---|
| `query_id` | str | topic ID (e.g. `1001` RAGTIME, `14` RAG, `msmarco_v2.1_doc_…` DRAGUN) |
| `title_query` | str | short topic title |
| `format_version` | str | `v3` |
| `nugget_bank` | object | `{question_text: {question, question_id, query_id}}`; key order = discovery order |
| ↳ `question` | str | the nugget: a short question a good answer should cover |
| ↳ `question_id` | str | MD5 of the question; the nugget ID used in grading |
| `references` (only in `*.nugget-docs.*`, see A2) | list | cited documents that answer the nugget |

Flattened head (RAGTIME, PrefNugget):

| query_id | title_query | position | question_id | question |
|---|---|---|---|---|
| 1001 | Geoffrey Hinton's AI Concerns | 0 | 18c6b230… | What does Geoffrey Hinton mean by AI posing an existential threat to humanity? |
| 1001 | Geoffrey Hinton's AI Concerns | 1 | 06c0bbfe… | How does Hinton describe AI's potential to create fake realities and spread misinformation? |
| 1001 | Geoffrey Hinton's AI Concerns | 2 | 5eb48a6e… | How does Hinton say AI could increase economic inequality and social unrest? |

**Variants** (file name → method; `-docs` variants use the same bank as their twin but grade cited documents):

| Variant | Method | RAGTIME (topics; nuggets/topic) | RAG | DRAGUN |
|---|---|---|---|---|
| `tmp-iter20bothties-few` | **PrefNugget (our starting banks)** | 16; 11-20, mean 17.9 | 22; 18-20, mean 19.7 | 30; 20 |
| `tmp-iter20bothties-few-random-pairs` | PrefNugget, random pairs | 16; 16-20 | 22; 15-20 | 30; 12-20 |
| `tmp-ground-ground-response` | GroundedNugget | 16; 5-16, mean 10.2 | 22; 4-20, mean 11.7 | 30; 5-20, mean 18.6 |
| `tmp-ground-ground-random-response` | GroundedNugget, random responses | 16; 6-18 | 22; 5-20 | 30; 8-20 |
| `tmp-prefnugget-rubric-response` | QueryOnlyNugget | 16; 8-15, mean 11.2 | 22; 5-15, mean 10.2 | 30; 6-19, mean 10.7 |
| `…-docs`, `…-docs-random-pairs`, `tmp-ground-ground-docs`, `…-random-docs` | same methods, graded on cited documents | | | |

Use: the banks are the starting point; everything is measured on PrefNugget's banks. Phase 1 analysed their text
(redundancy, duplicates, leaks; section C2).

### A2. Nugget-document links: `<variant>.nugget-docs.nuggets.jsonl` (document-graded variants only)

Same structure as A1 plus `references`: a list of `{doc_id}` for cited documents that the paper's model graded ≥ 4
for that nugget, pooled over all runs. Example (RAGTIME): `[{"doc_id": "28a083d6-…_452338678"}, …]`.
Use: a free, label-free proxy for how often a nugget is covered (lab notebook E2); not used yet.

### A3. Leaderboards: `<variant>.eval.txt`

Whitespace-separated, **no header**, "tot" column order. **One row = one run × one topic × one measure**, plus a
topic `all` row per run and measure (= mean over topics).

| Column | Meaning |
|---|---|
| 1 `run_id` | anonymised system name (e.g. `alpaca`, `berry`) |
| 2 `measure` | `AVG_GRADE`, `MAX_GRADE`, `NUGGET_COVERAGE`, `COVERED_COUNT` |
| 3 `topic_id` | topic ID, or `all` |
| 4 `value` | score |

Measures (per answer, over the topic's nuggets; grades are 0-5; "covered" = grade ≥ 4):
`AVG_GRADE` = sum of grades / bank size · `MAX_GRADE` = highest grade · `NUGGET_COVERAGE` = share of nuggets
covered · `COVERED_COUNT` = number covered. A missing answer scores 0.

Head (RAG, PrefNugget):

| run_id | measure | topic_id | value |
|---|---|---|---|
| alpaca | NUGGET_COVERAGE | 58 | 0.05 |
| alpaca | AVG_GRADE | 58 | 0.45 |
| alpaca | MAX_GRADE | 58 | 4.0 |
| alpaca | COVERED_COUNT | 58 | 1.0 |
| … | | | |
| alpaca | AVG_GRADE | all | 1.226 |

Size: RAG 22 runs × 23 topic rows × 4 measures; RAGTIME 11 × 17 × 4 (187 rows per measure); DRAGUN 28 × 31 × 4
(DRAGUN `-docs` variants: 27 runs). All variants of a track share one run set.
Use: the paper's rankings (gpt-oss-120b); our reference ranking until official scores are available.
No individual grades: only these totals.

### A4. Run settings: `<variant>.config.yml`

YAML snapshot of how each variant was run. Key fields: `name`, `llm_model` (all `openai/gpt-oss-120b`),
`timestamp`, `git`, `nugget_settings` (e.g. `max_nuggets_per_topic: 20`, `max_pairs_considered: 100`,
`max_questions_per_pair: 2`, `random_pairs`), `judge_settings` (`grade_threshold: 4`, `grade_text: response`
or `document_paragraphs`), `settings.pref_judge` (`must_decide` for our baseline).

### A5. Correlations with official scores: `data/empirical_data/<track>-correlations-2026-02-13_01-08-12.jsonl`

**One line = one judge variant × one official measure × one judge measure.**

| Field | Meaning |
|---|---|
| `Judge` | variant name + `.eval` (A1) |
| `TruthMeasure` | official measure: RAG `sub_coverage`, `strict_vital_score`; RAGTIME `nugget_coverage`, `citation_support` (+8 more); DRAGUN `supportive` |
| `EvalMeasure` | judge measure (A3) |
| `kendall`, `spearman`, `pearson` | correlation of system rankings/scores over all systems |
| `tauap_b` | AP-weighted tau (top-weighted) |
| `kendall@15/@10/@5`, `spearman@…` | over the **top 15/10/5 systems** (not bank sizes) |

Head (RAG): `{"Judge": "tmp-ground-ground-docs.eval", "TruthMeasure": "strict_vital_score", "EvalMeasure":
"AVG_GRADE", "kendall": 0.692, "pearson": 0.890, "spearman": 0.874, "tauap_b": 0.453, "kendall@15": 0.692, …}`

Rows: RAG 80, RAGTIME 400, DRAGUN 40. RAG values fit **13 systems**, not the 22 in the eval files (E2).
Use: the paper's baseline tau (table in `outputs/bankstats/baseline_tau*.csv`). No per-topic official scores.

### A6. `data/full_empirical_result_analysis.pdf`
The appendix's extra plots and tables (5 pages), including Wilcoxon tests between methods.

---

## B. Practice data: `prefnugget-starterkit/data/kiddie/` (synthetic, for plumbing tests)

### B1. Topics: `topics/kiddie-topics.jsonl` — one line = one topic (5: leaf, cloud, bee, earthworms, hibernation)

| Field | Example |
|---|---|
| `request_id` | `leaf` |
| `title` | `fall leaf color change chlorophyll` |
| `problem_statement` | "My 5-year-old keeps noticing that leaves turn red, orange, and yellow…" |
| `background` | "This is for a child who loves collecting leaves on walks…" |

Same fields as the real TREC topics (autojudge-base `Request`).

### B2. Answers ("runs"): `runs/repgen/run1-4.jsonl` — one file = one system, one line = its answer to one topic (5 each)

| Field | Meaning / example |
|---|---|
| `metadata.team_id`, `metadata.run_id`, `metadata.topic_id` | `teamA`, `run1`, `leaf` |
| `responses[]` | the answer as sentences: `{"text": "Leaves change color in fall because of a green pigment called chlorophyll.", "citations": ["Chlorophyll"]}` |
| `documents{}` | cited documents: `{"Chlorophyll": {"id", "text", "title", "url"}}` |

The real TREC answers use this "Report" format (much longer). Run4 is deliberately off-topic.

### B3. Made-up official scores: `eval/kiddie_fake.eval.ir_measures.txt`
Tab-separated **with header**, "ir_measures" order: `run_id query_id measure value`, e.g. `run1 leaf RELEVANCE 0.85`.
Real truth files use this order.

---

## C. Our outputs (`outputs/`, gitignored; produced by our code)

### C1. Grade tables: `outputs/grades/*.grades.jsonl`, `outputs/kaggle/smoke/attempt1/grades/*.grades.jsonl`

**One line = one answer × one nugget** (written by `anb-grade`; the central data structure of the project).

| Field | Meaning |
|---|---|
| `track` | `kiddie` (later `ragtime`, `rag`, `dragun`) |
| `topic_id`, `run_id` | which answer |
| `nugget_id`, `position`, `question` | which nugget (`position` = discovery order) |
| `grade` | 0-5 from the paper's `GradeNuggetAnswer` prompt |
| `reasoning`, `confidence` | the judge's explanation and self-reported confidence |
| `grade_raw`, `parse_ok` | raw grade text and whether it parsed (added 16 Dec; Kaggle files only) |
| `model` | grader (`grader` = Qwen2.5-7B on Kaggle; Mac: Qwen3-4B MLX) |

Head (Kaggle, Qwen2.5-7B): `run1 | leaf | b29133b1… | 0 | Why do leaves change color in the fall? | 5 | "The passage
provides a detailed explanation…" | 0.95 | "5" | true`.
Files: `kiddie.qwen3-4b-mlx.grades.jsonl` (Mac, 100 rows), `kiddie.qwen2.5-7b.grades.jsonl` (Kaggle, 100),
`bench_long.qwen2.5-7b.grades.jsonl` (Kaggle speed test on long synthetic passages, 150).

### C2. Bank analysis: `outputs/bankstats/*.csv` (from `anb-bankstats`, Phase 1; text only, no grades)

Embedder `method`: `st` = sentence-transformers all-MiniLM-L6-v2 (meaning), `tfidf` = shared words.
`max_prev_sim` = similarity of a nugget to its most similar **earlier** nugget in the same topic.

| File (rows) | One row = | Columns | What it tells you |
|---|---|---|---|
| `banks_summary.csv` (3) | track | topics, nuggets, min_size, max_size, exact_dup, norm_dup, leaks, leak_share | bank sizes; 0 exact and 3/4/5 normalised duplicates; 15/23/16 leaks |
| `redundancy.csv` (2642) | nugget × method | track, topic_id, position, nugget_id, question, max_prev_sim, most_similar_position, most_similar_question, leaks_prompt, method | the base table for everything below |
| `threshold_sweep.csv` (60) | track × method × threshold | track, method, threshold, share | share of nuggets above each similarity threshold (Figure 1) |
| `band_samples.csv` (168) | sampled nugget pair | as redundancy + `band` | pairs read by eye per similarity band, to pick thresholds |
| `top_pairs.csv` (90) | most similar pairs | as redundancy | the strongest repeats per track and method |
| `paraphrase_flags.csv` (1321) | nugget | track, topic_id, position, flag_st (ST ≥ 0.9), flag_tfidf (TF-IDF ≥ 0.5), flag_any | which nuggets the paraphrase rule flags |
| `paraphrase_summary.csv` (3) | track | flag_st, flag_tfidf, flag_any, overlap_of_any | 30% / 27% / 35% flagged (RAGTIME/RAG/DRAGUN) |
| `position_excess.csv` (114) | position × track × method | position, observed, null_mean, null_lo, null_hi, excess, p_greater, n_topics | observed vs random-order similarity by position (Figures 2-3) |
| `position_excess_summary.csv` (6) | track × method | mean/min/max excess, positions, above_band, below_band | excess ≈ 0: no "late redundancy" |
| `gap_test.csv` (6), `gap_test_paraphrase_posthoc.csv` (12) | track × method × threshold × gap | similar_pairs, within_gap, share_within_gap, null_share, p_greater | are repeats close together? (no) |
| `survivors.csv` (2448) | topic × threshold × method | topic_id, threshold, n, kept, frac_kept | nuggets left after greedy dedupe |
| `survivors_dispersion.csv` (108) | track × method × threshold | mean/sd/min/max kept, removal_rate, dispersion, p_overdispersed | is the spread across topics bigger than chance? (D) |
| `survivors_paraphrase_rule.csv` (68), `…_dispersion.csv` (3) | topic / track | as above, paraphrase rule | Figure 4: kept per topic 7-15 / 10-18 / 9-18 |
| `survivors_st_vs_tfidf.csv` (9) | track × threshold pair | thr_a, thr_b, kept_a, kept_b, spearman, p, topics | do the two embedders agree which topics are redundant? (yes, rho 0.79-0.94) |
| `duplicates.csv` (12) | duplicate nugget | topic_id, position, kind, earlier_position, question, earlier_question, track | invisible-character duplicates |
| `leaks.csv` (54), `leak_positions.csv` (3) | leaking nugget / track | question, match / share_late, top3_topics_share, p_late | "winner passage" leaks: late in the bank, few topics |
| `baseline_tau.csv` (wide), `baseline_tau_long.csv` (75) | track × truth × method × measure | kendall, runs, one_swap | the paper's tau table (A5) |
| `run.log` | | | console log of the run |

### C3. Figures: `outputs/figures/*.png`
`redundancy_threshold_sweep` (Fig. 1), `redundancy_by_position_vs_null_st` / `_tfidf` (Figs. 2-3),
`dedupe_survivors_paraphrase_rule` / `_st80` / `_st70` (Figs. 4-6). Explained in `outputs/podcast/`.

### C4. Kaggle smoke test: `outputs/kaggle/smoke/`
`summary.json`: model, vLLM version, GPUs, timings (install 286 s, download 73 s, server start 140 s), kiddie and
long-prompt results (grades/s, tokens per grade, parse rate, grade counts), estimated hours per track.
`attempt1/`: the downloaded Kaggle output (grades, `vllm.log`, `long.json`, the LLM cache `llm-cache/minima_llm.db`,
`anb-kaggle-smoke.log`, `grades_qwen2.5-7b.zip`).

### C5. Podcast: `outputs/podcast/`
Episode 1 audio and transcript (Phases 0-2).

---

## D. Test fixtures and configs
- `tests/fixtures/kiddie.nuggets.jsonl`: a hand-made 25-nugget bank for the kiddie topics (A1 format).
- `tests/fixtures/kiddie_fake.eval.ir_measures.txt`: copy of B3.
- `configs/llm/*.yml`: grading endpoints (MLX on the Mac, Ollama, Kaggle vLLM, Groq).
- `configs/datasets.yml`: per-track paths (TREC paths are placeholders until the data arrives).
