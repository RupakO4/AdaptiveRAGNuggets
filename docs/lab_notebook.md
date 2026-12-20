# Lab notebook

One entry per experiment or setup step. Every entry: date, goal, hypothesis (written *before* running),
exact command, git commit, outputs, result, interpretation, next step.
Facts, results and speculation are kept apart. Numbers here were produced in the session that wrote
the entry, or read from a file named in the entry.

---

## 2026-12-13 · E0 · Phase 0: orient and set up the local environment

**Goal.** Read the project docs, install the package and the starterkit on the MacBook, and confirm that both test
suites pass before any analysis.

**Hypothesis (before running).** Following `docs/setup.md` (uv, Python 3.12, `[dev,embed]`, nltk data) installs
cleanly on Apple Silicon. Our 10 tests and the starterkit's 20 tests pass, as they did when the package was written.
Risks: no Python 3.12 or uv on the machine; sentence-transformers pulling in a large torch wheel on a nearly full disk.

**Machine.** MacBook Air, Apple M1, 8 GB RAM, macOS 27.2.1. Free disk: about 12-13 GB of 228 GB (94% used).

**Commands** (repo root, branch `prelim-results`, created from `main` @ `f109e6d`):
```bash
git checkout -b prelim-results
export PATH=/opt/homebrew/bin:$PATH        # see "Mac differences" below
uv pip install --python .venv/bin/python -e ./prefnugget-starterkit -e ".[dev,embed]"   # 19 s
.venv/bin/python -m nltk.downloader punkt punkt_tab stopwords
source .venv/bin/activate
pytest -q                                   # our tests
(cd prefnugget-starterkit && pytest -q -p no:cacheprovider)   # the paper's tests
```

**Resolved versions.** Python 3.13.5; dspy 3.1.3, autojudge-base 1.2.0, minima-llm 0.2.8, litellm 1.113.3,
numpy 2.5.5, pandas 3.1.2, torch 2.15.0, sentence-transformers 6.3.0, nltk 3.10.4. `.venv` is 1.2 GB.

**Results.**
- Our tests: **10 passed** (186 s the first time, 96 s the second; the two grading tests take about 31 s and 37 s,
  and the rest is the dspy/litellm import and the first `.pyc` compile).
- Starterkit tests: **20 passed** (20 s).
- `trec-data/` does not exist yet, as expected.

**Mac differences from `docs/setup.md`** (environment facts, not research results):
1. `/opt/homebrew/bin` is not on the PATH of the shell Claude Code runs in, so `uv` and `python3.12` seemed
   missing at first. Both are installed there: uv 0.13.5, Python 3.12.15. There is also an Intel Homebrew at
   `/usr/local/bin/brew`. In your own terminal, check `which uv`; if it is empty, add `/opt/homebrew/bin` to PATH.
2. `.venv` already existed, created by PyCharm with **Python 3.13.5** (via virtualenv) and holding only pip.
   Replacing it with a 3.12 venv would have meant deleting it, so I installed into it instead. **All 30 tests pass on
   3.13**, so the pins also work on 3.13. Kaggle uses its own Python, so this does not affect grading there.
3. The editable install writes `prefnugget-starterkit/prefnugget_starterkit.egg-info/`. This is a build artifact,
   gitignored, and does not change the paper's materials.
4. nltk `punkt`/`punkt_tab` were already in `~/nltk_data`; `stopwords` was downloaded.
5. Ollama is **not installed** (needed for Phase 2). With 8 GB RAM, a 3B model (about 2 GB) is the sensible
   ceiling for local grading.
6. A copy of `docs/repo-overview.md` sits at the repo root (`repo-overview.md`, byte-identical, untracked). Left in
   place; not committed.
7. `jupyter`/`ipykernel` are not among the package dependencies. Running `notebooks/local_analysis.ipynb` needs
   PyCharm's notebook support or `uv pip install ipykernel`.

**Interpretation.** The environment works. The hypothesis held, except that the machine's existing venv is 3.13
rather than 3.12, which made no difference to the tests.

**Next.** Phase 1: redundancy (sentence-transformers and TF-IDF) on all three tracks, per-topic dedupe survival,
the paper's baseline tau table, and hypotheses H1-H5 written down before any grades exist.

---

## 2026-12-13 · E1 · Phase 1 plan: what the banks alone can tell us (written before running)

**Goal.** Results that need no TREC data and no LLM: (1) redundancy in the three PrefNugget banks with
sentence-transformers (ST, `all-MiniLM-L6-v2`, local HF cache, offline) and TF-IDF; (2) how many nuggets per topic
survive greedy dedupe, and how much that varies across topics; (3) a clean table of the paper's baseline tau.

**Design choices made before seeing the results.**
- **Position null.** The finding so far, that "similarity to earlier nuggets rises with position", is partly
  mechanical: the max over i-1 earlier nuggets grows with i even if the order is random. So each position's observed
  mean max-previous-similarity is compared with the same statistic over 200 random within-topic orders (seed 0).
  Only the excess over this null says that later-discovered nuggets are more redundant.
- **Thresholds are not comparable across embedders.** ST cosines run higher than TF-IDF cosines. Report a sweep
  (0.5-0.95) for both, and read sample pairs in each similarity band by eye before naming a "redundant" threshold.
- **Per-topic variation must survive two robustness checks** to count as evidence for per-topic sizes:
  (a) the spread of survivor counts is larger than bank-size differences alone explain (also report the survival
  *fraction*); (b) ST and TF-IDF broadly agree on which topics are redundant (Spearman over topics).
- Duplicates: exact strings, and strings equal after Unicode NFKC, dash/quote unification, casefolding and
  whitespace/punctuation normalisation.
- Prompt leakage: regex `winner|loser|passage`; every match is read by eye, because "passage" can be legitimate.

**Predictions (P1-P5, about the banks, tested in this entry).**
- P1. ST flags more pairs than TF-IDF at the same nominal threshold. At ST 0.8 the share is of the same order as
  TF-IDF 0.7 (~15%), because ST also catches paraphrases with different wording.
- P2. After subtracting the position null, the rise with position mostly disappears: the excess is small
  (|excess| < 0.05) at most positions. Reason: PrefNugget shows the LLM the existing questions, which should keep
  later questions from repeating earlier ones.
- P3. Redundant pairs cluster at short gaps (most similar earlier nugget 1-3 positions back), because the two pairs in
  one batch see the same existing questions and can each add the same idea. Measured against the gap distribution
  under random order.
- P4. Survivors after greedy dedupe vary across topics by more than a few nuggets (e.g. a range of at least 5 at
  ST 0.8 on DRAGUN, where every bank has 20). ST and TF-IDF survivor counts correlate positively (rho > 0.4).
- P5. Leakage is about 5% as found before; exact plus normalised duplicates are rare (< 2%) but non-zero.

**Hypotheses for later, once grades exist (H1-H5, not testable today).**
- H1. Tau against our *own* full bank saturates well before 20 for AVG_GRADE (e.g. 90% of the full-bank agreement
  by k <= 10).
- H2. First-k beats random-k at small k, because the early nuggets come from the strongest winner/loser pairs.
  Competing prediction: the paper saw PrefNugget *degrade* at budgets of 15/10/5, so the early nuggets may be no
  better than random. Either outcome is informative.
- H3. Dedupe-first beats first-k at the same small k: removing near-duplicates spends the budget on new information.
- H4. Saturation points differ across topics, so a per-topic (adaptive) size beats one uniform size at the same mean
  budget. P4 is the first, weak, label-free evidence for or against H4.
- H5. MAX_GRADE behaves differently from AVG_GRADE: it can only rise as nuggets are added, and it hits 5 with many
  ties, so its tau curve saturates earlier (or plateaus lower) than AVG's.

---

## 2026-12-13 · E1 (results) · Phase 1: redundancy, per-topic dedupe, baseline tau

**Command** (code: commit `53dd16d`; the run itself started from `dbb3cb7` plus the then-uncommitted
`bankstats.py`; seeds fixed at 0):
```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1     # MiniLM from the local HF cache, snapshot 1110a243
anb-bankstats --tracks ragtime rag dragun --out outputs/bankstats --figures outputs/figures   # ~30 s
# post hoc gap test at the paraphrase thresholds: inline script, output outputs/bankstats/gap_test_paraphrase_posthoc.csv
```
**Outputs** (gitignored): `outputs/bankstats/*.csv`, `run.log`; figures `outputs/figures/redundancy_threshold_sweep.png`,
`redundancy_by_position_vs_null_{st,tfidf}.png`, `dedupe_survivors_{st70,st80,paraphrase_rule}.png`.
Embeddings: ST = `sentence-transformers/all-MiniLM-L6-v2`; TF-IDF = word 1-2 grams, fitted per topic.

### Results (facts)

**Banks.** RAGTIME 16 topics / 287 nuggets (11-20 per topic), RAG 22 / 434 (18-20), DRAGUN 30 / 600 (20).

**R1. Threshold sweep: the share of nuggets similar to an earlier nugget of the same topic.**

| threshold | ST ragtime | ST rag | ST dragun | TF-IDF ragtime | TF-IDF rag | TF-IDF dragun |
|---|---|---|---|---|---|---|
| 0.5 | 86% | 83% | 86% | 24% | 22% | 27% |
| 0.7 | 57% | 51% | 65% | 16% | 14% | 17% |
| 0.8 | 38% | 37% | 48% | 10% | 9% | 12% |
| 0.9 | 29% | 26% | 32% | 6% | 4% | 5% |

**R2. What the similarity values mean (read by eye; 12 sampled pairs per band per embedder, my own judgement,
not blind, small sample).** ST < 0.7: the same topic but different facts (e.g. "When did Carlos Ghosn leave his
residence?" vs "What disguise did he wear?" at 0.73). ST 0.8-0.9: about half paraphrases or subsumptions.
ST >= 0.9: about 10 in 12 paraphrases or subsumptions, but distinct facts can still score high (UK lung cancer
5-year vs 1-year survival, 0.93). TF-IDF >= 0.5: about 11 in 12 paraphrases or subsumptions in every band.
TF-IDF misses rewordings ("Which private security operatives helped plan Ghosn's escape?" vs "Who were the private
security operatives that helped orchestrate..." scores ST 0.96). The tables have more samples, including TF-IDF
0.3-0.5 (`band_samples.csv`).
→ For MiniLM on same-topic questions, **0.8 is not a redundancy threshold**. ST >= 0.9 and TF-IDF >= 0.5 are
high-precision. Many "redundant" pairs are subsumptions (A asks X and Y; B asks X): partial, not total, redundancy.

**R3. "Paraphrase" rule (post hoc, set from R2 by eye, label-free): ST >= 0.9 OR TF-IDF >= 0.5.** It flags
**30% of RAGTIME, 27% of RAG and 35% of DRAGUN nuggets**. The two embedders agree on 78%, 79% and 65% of the
flagged nuggets. Greedy dedupe in discovery order under this rule keeps 204/287 (-29%), 321/434 (-26%) and
395/600 (-34%) nuggets.

**R4. Position null (pre-registered P2).** The mean max-similarity to earlier nuggets rises with position, from
about 0.53 to 0.85 (ST). But random within-topic orders give **the same rise**: the mean excess over the null is
between -0.003 and +0.004 on every track and for both embedders. Across 19 positions × 6 track/embedder curves, the
observed value leaves the 95% null band at 3 points above and 2 below, about what chance gives (114 points × 5% ≈ 6).
→ **The earlier finding "later nuggets add less new wording" (CLAUDE.md, repo-overview §4) was an artifact of
taking the max over more predecessors.** In discovery order, later nuggets are no more redundant than a random
nugget at the same position. Redundancy is spread through the bank, not concentrated at its end.

**R5. Gaps between similar pairs (pre-registered P3).** At ST 0.8 / TF-IDF 0.7, the share of similar pairs within
3 positions is 0.24-0.42 vs 0.28-0.31 by chance, with p = 0.04-0.83 across the 6 tests (no correction; inconsistent).
Post hoc, at the paraphrase thresholds: RAGTIME slightly above chance (p ≈ 0.04); RAG and DRAGUN at or below chance.
**Directly adjacent pairs are paraphrases less often than chance** (RAG 3% vs 10%, DRAGUN 7% vs 10%), which fits
the two questions from one LLM call being distinct from each other.

**R6. Per-topic survivors (P4).**

| | ST 0.8 kept | dispersion D (p) | paraphrase rule kept | D (p) |
|---|---|---|---|---|
| RAGTIME | 7-15, mean 11.5, sd 2.2 | 1.94 (0.016) | 7-15, mean 12.8, sd 2.3 | 1.88 (0.020) |
| RAG | 5-18, mean 12.7, sd 3.2 | 2.20 (0.001) | 10-18, mean 14.6, sd 2.4 | 1.43 (0.091) |
| DRAGUN | 7-17, mean 10.9, sd 2.7 | 1.46 (0.054) | 9-18, mean 13.2, sd 2.4 | 1.23 (0.185) |

D = between-topic variance of removed counts / the variance if each nugget were removed independently at the
pooled rate (binomial). TF-IDF alone gives D of 1.0-1.6, mostly not significant. **Do ST and TF-IDF agree on which
topics are redundant?** At matched removal rates: Spearman 0.94 / 0.89 / 0.79 (ST 0.8 vs TF-IDF 0.20-0.25) and
0.80 / 0.91 / 0.81 (ST 0.9 vs TF-IDF 0.40) for RAGTIME / RAG / DRAGUN, all p < 0.001.

**R7. Duplicates and leakage (P5).** **No exact duplicates.** Normalised duplicates: 3 / 4 / 5. They are invisible
variants: the Unicode non-breaking hyphen U+2011 vs "-", curly vs straight quotes, and pairs that look identical
(e.g. "Johnson & J COVID-19" twice), which differ in invisible characters. Prompt leakage, after reading every match:
the regex `winner|loser|passage` had 2 false positives ("Title IX's passage in 1972", "biblical passage"), so it is
now `winner|loser|the/this/that passage`. That leaves **15 / 23 / 16 leaking nuggets (5.2% / 5.3% / 2.7%; 4.1%
overall)**. They are **late and concentrated**: 87% / 78% / 88% sit in the second half of their bank (vs 50%;
binomial p = 0.003 / 0.005 / 0.002), and 3 topics hold 80% / 87% / 88% of each track's leaks (RAG topic 273 has 10,
topic 499 has 9). Leaking nuggets repeat an earlier nugget no more often than others (33% vs 31% under the
paraphrase rule). An impression from the samples, that "leaks are mostly copies of clean questions", did not hold
up when counted.

**R8. The paper's baseline Kendall tau** (`data/empirical_data/*-correlations-2026-02-13_01-08-12.jsonl`,
response-graded variants; "runs" = runs in the PrefNugget eval.txt; 1 swap = tau change for one discordant pair):

| Track / official measure | runs | 1 swap | PrefNugget AVG / MAX | PrefNugget (random pairs) | Grounded | Grounded (random resp.) | QueryOnly |
|---|---|---|---|---|---|---|---|
| rag sub_coverage | 22 (13 in tau, E2) | 0.026 | 0.872 / 0.771 | 0.744 / 0.813 | 0.692 / 0.632 | 0.744 / 0.379 | 0.846 / 0.701 |
| rag strict_vital_score | 22 (13 in tau, E2) | 0.026 | 0.769 / 0.876 | 0.795 / 0.684 | 0.949 / 0.739 | 0.846 / 0.576 | 0.795 / 0.831 |
| ragtime nugget_coverage | 11 | 0.036 | 0.782 / 0.759 | 0.782 / 0.699 | 0.782 / 0.636 | 0.709 / 0.496 | 0.818 / 0.624 |
| ragtime citation_support | 11 | 0.036 | -0.018 / -0.056 | -0.018 / 0.208 | -0.018 / -0.150 | -0.091 / 0.000 | 0.018 / -0.073 |
| dragun supportive | 28 | 0.005 | 0.723 / 0.747 | 0.739 / 0.727 | 0.717 / 0.701 | 0.745 / 0.639 | 0.620 / 0.605 |

No intervals are possible for these: the per-topic truth scores are not in the repo. On RAGTIME nugget_coverage,
all AVG values lie within one swap of each other (0.782 vs 0.818). Grounded AVG on RAG strict_vital (0.949) is far
above PrefNugget's (0.769); check it against the paper's figure before relying on it (known mismatches exist, see
data/README).

### Predictions vs results
- **P1 partly held.** ST flags far more than TF-IDF at every threshold, as predicted, but ST 0.8 flags 37-48%, not
  ~15%. The cause is that MiniLM gives same-topic questions high cosines, not that 40% are redundant (R2).
- **P2 held, more strongly than expected.** No excess at all (R4). This corrects an earlier claim.
- **P3 failed.** Similar pairs do not cluster at short gaps; adjacent pairs are paraphrases *less* often than chance (R5).
- **P4: (a) held only weakly; (b) held.** Ranges are wide (DRAGUN 9-18), but most of that spread is what independent
  removal would give (D = 1.2-2.2, significant on some track/threshold combinations). Embedders agree well on
  *which* topics are redundant (rho 0.79-0.94). My pre-set criterion "range >= 5" was too weak; D is the better test.
- **P5 held.** Leakage 4.1% (after fixing the regex), normalised duplicates 0.9% (12/1321), no exact duplicates.

### Interpretation (my reading; speculation marked)
1. **A quarter to a third of PrefNugget nuggets paraphrase or subsume an earlier nugget of the same topic**, on all
   three tracks. Every such nugget costs a full grading pass (one call per response) for little new information.
   This is the strongest bank-only evidence that 20 is more than needed. Whether removing them keeps tau is the
   grading-stage question (H3).
2. **Redundancy is not a "tail" phenomenon.** Paraphrases are spread through the bank (R4, R5), so truncating to
   first-k removes redundant and non-redundant nuggets at roughly the same rate. *Speculation:* this favours
   *selecting* nuggets (dedupe-k, direction B/D) over *truncating* them (first-k) at the same budget, which is a
   reason to expect H3 to hold.
3. **Topics differ in redundancy, but modestly.** Text-only survivors vary from about 7 to 18, two different
   embedders agree on which topics are redundant, and the spread is only 1.2-2x the independent-removal spread.
   That is weak support for per-topic sizes (H4). Text redundancy alone would move sizes by a few nuggets per topic,
   not by a factor of 2-3. The grade-based signals (discrimination, grade redundancy, rank stability) need grades.
4. **Leaks are a late-stage artifact of extraction**, concentrated in 3-4 topics per track: worth removing or
   rewriting in a "cleaned bank" (direction D). Unicode-variant duplicates are trivially fixable and should be
   merged before any grading budget is spent on them.

**Caveats.** The thresholds for the paraphrase rule were set by me reading a small, unblinded sample: label-free
(no grades, no rankings) but post hoc. Only one embedding model was tried; a stronger one (e.g. a paraphrase-tuned
mpnet) might separate "same topic" from "same question" better (not tried: the disk is 94% full).
Textual redundancy is not grading redundancy: two differently worded questions can still get identical grades, and
subsumptions can grade differently.

**Next.** Phase 2 (local grading smoke test). Ollama is not installed, but Qwen2.5-0.5B/1.5B-Instruct are in the HF
cache, which could avoid a system install (needs your OK either way). Phase 3 needs the TREC data.

---

## 2026-12-13 · E2 · Full read-through of the repo: what the data says (facts and checks)

**Goal.** Read every file (paper, appendix, starterkit code, data/, the supplementary PDF, our package, notebooks,
tests) and check claims against the files, before Phase 2. The checks are inline scripts (pandas over
`data/judge-output/*/*.eval.txt` and `data/empirical_data/*.jsonl`); no outputs were saved.

### How the PrefNugget banks were built (from the code and the config snapshots)
- Our baseline `tmp-iter20bothties-few` ran with **`pref_judge: must_decide`**, despite its name, i.e. the paper's
  "PrefNugget decide + borda". Grounded ran with `ties_allowed`. Model gpt-oss-120b, grade threshold 4.
- Phase 1 makes **one** LLM call per pair. The "swapped" judgment in the pseudocode is a mirrored copy of the same
  answer (`data.flip()`), not a second call. Borda = wins - losses.
- Phase 2: up to 100 pairs per topic, sorted by borda(winner) + 0.99·borda(loser), 2 pairs per topic per batch.
  Both pairs in a batch see the same `given_exam_questions`. The LLM may return *reused* existing questions, and
  these count towards the cap of 2 per pair (code: 2; the paper text says "at most one"). The bank = first
  occurrence of each question in that stream, exact-string dedupe, truncated to 20. How often a question was reused
  is tracked in memory, then thrown away.
  → **A bank with fewer than 20 nuggets means 100 pairs mostly produced reused questions**: PrefNugget's own,
  built-in saturation signal. RAGTIME has banks of 11-19.
- The judge's 4 measures come from per-nugget grades that are never saved. A grade the parser cannot read
  becomes **0** silently (`_parse_grade`), which matters for small local graders.
- All three tracks' config snapshots were written within 14 s of each other (2026-02-07, git tree dirty), so the
  files were probably produced by a replay with a warm LLM cache.

### What the leaderboards say
- **MAX_GRADE = 5 for 62-67% of responses** (RAGTIME 67%, RAG 63%, DRAGUN 62%). Top systems average 4.9-5.0 MAX,
  so MAX has many near-ties exactly among the systems that matter.
- Trivially last systems: RAGTIME `yew` is 0 everywhere and `hen` is at 0.5 AVG; five DRAGUN runs are at 0.06 AVG
  (missing on 25/30 topics). They make many system pairs automatically concordant, inflating tau.
- **On RAGTIME's 11 runs, every method ranks the systems almost identically**: Kendall tau between the system
  rankings of PrefNugget-AVG, PrefNugget-MAX, Grounded-AVG, QueryOnly-AVG and PrefNugget-random-AVG is 0.94-1.00.
  Only document grading differs (0.64-0.67). RAG: 0.64-0.86 between methods; DRAGUN: 0.72-0.89.
  → **On the RAGTIME run set in these files, the choice of bank hardly changes the ranking, so RAGTIME cannot
  discriminate between bank sizes.** The plan's "start with RAGTIME" is fine for plumbing, but the RQ1-RQ3 evidence
  has to come from RAG and DRAGUN (or from RAGTIME with all 59 runs, if the TREC data has them).
- **Bank sizes differ a lot between methods**: PrefNugget 17.9 / 19.7 / 20.0 nuggets per topic (RAGTIME / RAG /
  DRAGUN), Grounded 10.2 / 11.7 / 18.6 (per topic 4-20), QueryOnly 11.2 / 10.2 / 10.7 (5-19). The paper's
  "budget of 20" is a cap, not the size used. QueryOnly reaches similar tau with about half the nuggets, which is
  existing (confounded) evidence that ~10 per topic can be enough.

### Which systems the official tau uses (an open question, now partly answered from the files)
- Tau values sit on the grid 2/C(n,2) for n = 11 on RAGTIME (62-65% of values per truth measure; the rest have
  ties) and **n = 13 on RAG** (70%; e.g. 0.769 = 60/78, 0.872 = 68/78). And `kendall@15 == kendall` in every RAG
  and RAGTIME row (also `spearman@15 == spearman` in the supplementary PDF), so those correlations use at most
  15 systems. DRAGUN: `@15` differs from overall, consistent with 28 runs; ties prevent an exact count.
  → **The RAG correlations in data/empirical_data are over 13 systems, not the 22 runs in the eval files.**
  Presumably only 13 of the 22 runs are in the official RAG leaderboard (e.g. manually assessed runs). One swap
  on RAG therefore moves tau by 2/78 = **0.026**, not 0.009 as in the E1 baseline table.
- **The paper's Figure 3 does not match data/empirical_data or the supplementary PDF for RAG and RAGTIME.** E.g.
  PrefNugget (decide+borda) MAX on RAGTIME nugget_coverage: Fig. 3 0.70 vs file 0.759; Grounded MAX: Fig. 3 0.75 vs
  file 0.636. Figure 3 was probably computed on the full run sets of Table 1 (51 / 59 runs). DRAGUN, where the
  run sets agree (28), is closer (PrefNugget AVG 0.72 vs 0.723; QueryOnly 0.60 vs 0.605/0.620).
- RAGTIME judge scores also correlate with plain `character_count` (tau 0.64-0.71): longer reports score higher.
  A length baseline should be in the comparison.

### Free per-nugget information we already have
- `*-docs.nugget-docs.nuggets.jsonl` lists, per nugget, the cited documents that gpt-oss-120b graded >= 4,
  pooled over all runs (RAGTIME: 15 topics, 2-19 nuggets per topic, median 2 documents per nugget). It is document
  grading, not response grading, but it is a free, label-free proxy for "how commonly is this nugget covered".

### Our code (read in full)
- Scoring matches the starterkit's aggregation. Tau-b matches the official tool. Saturation, adaptive, export and
  grading look correct for their stated purpose.
- Points to change before Phase 4:
  - the default adaptive grid uses `text_sim=0.8`, which E1 showed is not a redundancy threshold for MiniLM (use
    0.9, or the paraphrase rule);
  - `local_analysis.ipynb` still plots "Later nuggets increasingly repeat earlier ones" (refuted in E1);
  - `anb-grade` cannot tell a parsed 0 from an unparsed 0, so a smoke test must inspect the reasoning text.
- The grade-based adaptive signals need grades of the full bank for the responses at hand. That is the one-time
  build cost (equal to the baseline); only *later* evaluations get cheaper.

### Implications for the plan
1. Prefer RAG and DRAGUN for RQ1-RQ3 evidence; use RAGTIME for plumbing and as a "ceiling" case.
2. Report tau with the right n (RAG 13, RAGTIME 11, DRAGUN 28) and say that the RAG run set is inferred.
3. Ask the supervisors which run set the official leaderboards use (now a sharper question: 13 of 22 RAG runs?)
   and whether the TREC data has all 51/59 runs.
4. New cheap signals: PrefNugget's bank size itself (fewer than 20 means saturated) and nugget-docs support counts.

---

## 2026-12-13 · E3 · Phase 2: local grading smoke test (plan, written before running)

**Setup change (user decision, 13 Dec).** All old HF cache models deleted (OPT 125m-6.7b, T5, distilgpt2,
Qwen2.5-0.5B/1.5B); only all-MiniLM-L6-v2 kept (our embedder). Local grader is now
**Qwen3-4B-Instruct-2507, 4-bit MLX** (`mlx-community/Qwen3-4B-Instruct-2507-4bit`, 2.3 GB, non-thinking),
served by `mlx_lm.server` (mlx-lm 0.32.2, added to the venv; Ollama not used). Config: `configs/llm/mlx-local.yml`.

**What:** `anb-grade` on the kiddie fixture bank (5 topics, 25 nuggets) x the 4 kiddie `repgen` runs, then inspect.

**Expectations, and why.**
- E3a. Plumbing works end to end through minima-llm + DSPy's chat adapter against mlx_lm.server: ≥ 95% of pairs
  parse on the first run (an instruct model at temperature 0 follows the `[[ ## grade ## ]]` format well;
  failures would show up in `*.failures.jsonl`, and silent parse failures as grade 0 with empty/odd reasoning).
- E3b. Speed: M1 8 GB, 4-bit 4B, prompt ≈ 0.5-1k tokens, output ≈ 60-120 tokens at ~15-25 tok/s, one request
  at a time → **roughly 4-8 s per grade**. So a RAGTIME-sized job (~3k grades in the 11-run set; ~16k with 59 runs)
  would take 4-7 h (or days) locally: the Mac is for smoke tests and small calibration samples, Kaggle for tracks.
- E3c. Grades look sensible by eye: a run that answers the nugget question gets 4-5, an off-topic one 0-1.
  Grade distribution leans high (kiddie responses are short and on-topic), like the 62-67% MAX=5 in the paper.

### E3 results (13 Dec, code at commit c2e811e + `configs/llm/mlx-local.yml`)
Commands:
```bash
HF_HUB_OFFLINE=1 mlx_lm.server --model mlx-community/Qwen3-4B-Instruct-2507-4bit --port 8080
anb-grade --track kiddie --banks tests/fixtures/kiddie.nuggets.jsonl \
  --responses prefnugget-starterkit/data/kiddie/runs/repgen \
  --llm-config configs/llm/mlx-local.yml --out outputs/grades/kiddie.qwen3-4b-mlx.grades.jsonl
# speed re-test: server with --prompt-cache-size 1, fresh LLM cache, --sample 10 --seed 3
```
- **R1 (E3a held).** 100/100 pairs parsed on the first run, 0 failures, no empty reasoning; confidence 0.7-1.0.
  Re-grading 10 pairs with a fresh cache gave the **same grade 10/10** (temperature 0; deterministic).
- **R2 (E3b failed: 3-5x slower).** 2022 s for 100 grades = **20.2 s per grade**; 18.5 s per grade after capping the
  server's prompt cache. Per grade ≈ 560 prompt + 120 output tokens; throughput ≈ 57 tok/s in, **10-14 tok/s out**.
  Cause: memory. 8 GB Mac with PyCharm, Brave, Notion, mongod open ran at **6-7.5 GB swap, 9% free memory** the
  whole time; generation is memory-bandwidth bound, so swapping dominates. The output length is fixed by the paper's
  prompt (a reasoning field before the grade), so it can't be cut without changing the grader.
  → At ~19 s per grade, the 11-run RAGTIME set (~3.1k grades) would take ~16 h locally. **The Mac is only for smoke
  tests and small samples; whole tracks go to Kaggle** (as planned).
- **R3 (E3c held, with one caveat).** Grades look sensible by eye (topic `bee`): the off-topic run4 (a spelling-bee
  article) gets 0 on 19/20 nuggets (AVG 0.12); plain correct answers get 5; questions the response does not address
  get 0 with a correct explanation; the jargon-heavy run3 gets partial credit (3). Caveat: the grade scale is
  **effectively 3-level**: 0 (37%), 3 (27%), 5 (29%); grades 1, 2, 4 are 0%, 2% and 5%. A ≥4 coverage threshold then
  only counts the 5s (plus a few 4s), and AVG is coarser than with the paper's model. Check the same on TREC
  responses with the 7B on Kaggle.
- Ranking check against the kiddie fake truth (RELEVANCE; 4 runs, no statistical meaning): MAX and
  NUGGET_COVERAGE order the runs exactly as the truth does; AVG swaps run2/run3 (3.01 vs 3.10), tau 0.67.

---

## 2026-12-16 · E4 · Kaggle GPU smoke test (Phase 3a; brief: `docs/claude_code_kaggle_smoke.md`)

**Why.** TREC data won't arrive before 18 Dec and truth leaderboards are TIRA-only (`docs/data_access.md`). The
one thing to de-risk now is GPU grading itself: install, serve Qwen2.5-7B-Instruct on 2x T4, grade kiddie, and
time long prompts, so the real run is one run and not a debugging session.

**Code changes before the run** (commits 953a472..9011a29): `anb-grade` records `grade_raw` + `parse_ok`
(silent-zero fix); `anb-bench` (long synthetic prompts, vLLM /metrics token counts); notebook pinned and timed.

### Pre-flight research (16 Dec, primary sources where reachable)
- **vLLM version.** Latest is v0.35.0 (8 Dec). Its only x86_64 CUDA wheel is built for **CUDA 13.2** ("PyPI (CUDA
  13.2) | pip install vllm"; no +cu12x wheel attached; release assets page), and release images moved to Python 3.14.
  Kaggle T4 sessions reported **driver 580.x, CUDA 13.0** (Oct 2026 telemetry dataset; Jun 2026 setup guide),
  so 13.2 wheels rely on CUDA minor-version compatibility: untested risk. A Kaggle T4 x2 project reports
  **vLLM 0.33.0 with `--tensor-parallel-size 2 --enforce-eager` working on 10-11 Nov 2026** (github.com/wuqingwei/
  kaggle-qwen3-coder-vllm; install 500 s, load 220 s) and states that T4 (CC 7.5) has no FlashAttention 2 and
  can't use CUDA graphs. → **Pinned vLLM 0.33.0, `--dtype half --enforce-eager`.** Not verified: vLLM's own
  docs on the minimum compute capability and the attention backend chosen on CC 7.5 (docs.vllm.ai returned 429).
- **Kaggle mounts.** No official statement found; late-2026 reports show attached datasets under both
  `/kaggle/input/<slug>/` and `/kaggle/input/datasets/<owner>/<slug>/`. → The notebook searches `/kaggle/input`
  for our `pyproject.toml` (`name = "adaptive-nuggets"`).
- **CLI.** `kernel-metadata.json` (Kaggle CLI docs): `machine_shape: "NvidiaTeslaT4"` = GPU T4 x2; `enable_gpu`,
  `enable_internet`, `is_private` (default true) as strings; `dataset_sources: ["user/slug"]`; `kaggle kernels push
  --accelerator NvidiaTeslaT4` also exists. A user report says omitting `machine_shape` gives a P100. Phone
  verification (GPU + internet) is web-only. `kaggle datasets create` is private unless `-u`.
- **Fallbacks, in order:** (1) another vLLM pin (0.29.x, also reported with Qwen2.5-7B on Kaggle T4 x2) or
  `--attention-backend TRITON_ATTN` if the backend fails; (2) llama.cpp's OpenAI-compatible `llama-server` with a
  GGUF build of Qwen2.5-7B-Instruct (Q8_0), one GPU or split over both: slower, but no CUDA-13/sm_75 wheel risk.

### Predictions (written before running)
- **Install** (uv, vLLM 0.33.0 into a venv): 3-6 min. **Model download** (15 GB): 1-3 min. **Server start**
  (TP=2, eager): 3-5 min. Main failure risk: vLLM/torch vs driver, or attention backend on CC 7.5.
- **Parse rate ≥ 99%** (`parse_ok`), 0 failures: Qwen2.5-7B follows the DSPy field format.
- **Kiddie** (~550 prompt + ~120 output tokens per grade, 64 in flight): 100 grades in 30-60 s, **2-3 grades/s**.
- **Long prompts** (~2.5k prompt tokens): prefill dominates: **~1 grade/s** (0.5-1.5). Then RAGTIME 11 runs
  (~3.2k grades) ≈ 1 h, RAG 22 runs (~9.5k) ≈ 2.5-3 h, DRAGUN (~16.8k) ≈ 4-5 h; full sets (59/51 runs,
  ~17k/22k) ≈ 5-6 h each. All fit the 12 h session limit and the ~30 h weekly quota, except doing everything in one week.
- **Grades:** less clumped than the Mac's 4B (0/3/5 = 93% there): grades 1, 2, 4 together ≥ 15%.
  Agreement with the Mac grades: exact 50-60%, within ±1 ~75%, quadratic kappa ~0.7.
- **Kiddie ranking:** run4 (off-topic) last on every measure; others as on the Mac (4 runs, no statistical meaning).

### E4 results (16 Dec; code at commit 11212ba, notebook `notebooks/kaggle_grade.ipynb`)
Run: private kernel `anb-kaggle-smoke` v1, pushed 00:54 UTC with `kaggle kernels push -p <dir> --accelerator
NvidiaTeslaT4` (metadata: `machine_shape NvidiaTeslaT4`, GPU + internet on, private dataset `adaptive-nuggets-code`
built by `git archive prelim-results`, paper PDF removed). **Attempt 1 of 3 succeeded**; finished 01:09:46 UTC
(~15 min of GPU session, budget 1.5 h). Outputs: `outputs/kaggle/smoke/attempt1/` (summary also at
`outputs/kaggle/smoke/summary.json`, vLLM log, kiddie + long-bench grades). Seeds: vLLM `--seed 0`, bench seed 0.

**Environment (facts from the run).** Python 3.13.16; 2x Tesla T4 15 GB, driver 580.178.04, CUDA 13.0;
vLLM 0.33.0 with torch 2.14.0+cu130; V1 engine, eager, **TRITON_ATTN** backend (auto, out of TRITON_ATTN /
FLEX_ATTENTION); prefix caching and chunked prefill on. Dataset mounted at
`/kaggle/input/datasets/rupakrajpantha/adaptive-nuggets-code` (the search found it; a hard-coded
`/kaggle/input/<slug>` would have failed).

| | predicted | measured |
|---|---|---|
| install (uv venv + vLLM, project, nltk) | 3-6 min | **286 s** |
| model download (15 GB) | 1-3 min | **73 s** |
| server start (TP=2, eager) | 3-5 min | **140 s** |
| parse rate | ≥ 99% | **100%** kiddie (100/100), **100%** long (150/150); 0 failures, all `grade_raw` a bare digit |
| kiddie: tokens per grade | ~550 + ~120 | **582 prompt + 64 generated** |
| kiddie: throughput | 2-3 grades/s | **1.72 grades/s** (100 in 58 s; small batch, ramp-up and tail dominate) |
| long (~10.2k chars): tokens per grade | ~2.5k | **2,617 prompt + 75 generated** |
| long: throughput | ~1 (0.5-1.5) grades/s | **0.48 grades/s** (150 in 310 s) |

- **R1. The pipeline works on Kaggle unchanged from the CLI**, first try. vLLM's own log shows why it is slower
  than predicted: during the long run, **prompt processing was 0.9-1.3k tokens/s** with 54-63 requests running
  and the KV cache only 60-68% full. So it is bound by prefill compute (fp16 on Turing, eager, Triton
  attention), not by memory or concurrency. Generation is negligible (64-75 tokens). Prefix-cache hit rate fell to
  ~23%: only the shared instruction part is reused, because the prompt puts the **question before the passage**,
  so the 20 nuggets of one response share no prefix beyond the instructions.
- **R2. Time per track** (hours, from the long-prompt rate; scales about linearly with report length):
  RAGTIME 11 runs 1.8 h, RAG 22 runs 5.5 h, DRAGUN 28 runs 9.6 h, RAGTIME full 9.7 h, RAG full 12.7 h. The
  kiddie-length rate gives 0.5 / 1.5 / 2.7 / 2.7 / 3.6 h. The true figure depends on the real report lengths
  (unknown; measure with `--dry-run` + a token count when the data arrives). The eval-file run sets (~17 h total)
  fit in one week's ~30 h quota; the full sets (~32 h at 2.6k tokens) do not, and RAG full needs two sessions.
- **R3. Grade distribution (prediction held: far less clumped).** Kiddie 7B: 0 49%, 1 8%, 2 18%, 3 6%, 4 6%,
  5 13% (grades 1, 2, 4 = 32% vs 7% for the Mac's 4B). Long bench: 0 19%, 1 16%, 2 11%, 3 9%, 4 5%, 5 41% (the
  concatenated passages contain every topic's answers, so 5s are expected).
- **R4. Agreement with the Mac's Qwen3-4B** (`anb-compare-grades`, 100 kiddie pairs): exact 0.49, within ±1 0.63,
  Spearman 0.79, quadratic kappa 0.64, covered (≥4) agreement 0.77. Prediction (exact 50-60%, ±1 ~75%,
  kappa ~0.7) held for exact, **not for ±1 or kappa**: the two graders differ in **level**, not just noise. Mean
  grade 7B 1.51 vs 4B 2.50; 13 of the 4B's 27 grade-3s are 7B 0s.
- **R5. By-eye read of 10 pairs** (6 with |Δ| ≥ 2, 4 agreements): the off-topic run4 (Spelling Bee, Maple
  Leafs) is 0 for both, with correct explanations. The 7B is **strict, sometimes too strict**: "Why do bees visit
  flowers?" vs "Bees visit flowers and drink sweet nectar" → 2 ("does not explicitly state…"), where the 4B's 5
  is right; "How do hibernating animals survive without eating?" vs "the fat gives them energy" → 3. But some 7B
  0s are right where the 4B was lenient ("Where does rainwater go after it lands?" for a response that never says
  → 7B 0, 4B 3). Recurring 7B phrase: "does not explicitly state", for correct but implicit answers.
- **R6. Kiddie ranking vs the fake truth** (4 runs, no statistical meaning): 7B AVG, MAX and NUGGET_COVERAGE all
  give run1 > run2 > run3 > run4 = truth order (tau 1.0); the 4B's AVG swapped run2/run3 (tau 0.67). The 7B
  separates the jargon run3 clearly (coverage 0.04 vs the 4B's 0.34).

**Interpretation.** (Facts above; this is judgment.) The GPU route is ready: when the data arrives, grading is a
config change and a push. Cost per grade is set by prompt length, so (a) the realistic first job is the
eval-file run sets (RAGTIME 11 runs ≈ 2 h), and (b) the biggest available speed-up would be putting the passage
before the question so vLLM's prefix cache reuses each response across its ~20 nuggets (likely several times
faster). That changes the paper's prompt, so it needs the supervisors' OK and a check that grades don't change.
The 7B is stricter than the 4B on implicit answers; with the ≥4 coverage threshold that lowers NUGGET_COVERAGE
for everyone, which matters less for rankings than for absolute scores. Calibrate against gpt-oss-120b on a sample
before trusting it as a stand-in (Groq, needs permission).

**Before the real run:** fix `TRACK_PATHS` to the pilot layout; decide prio vs full subset; consider
`--max-passage-chars` from the real length distribution; keep `MAX_MODEL_LEN` 8192 unless reports are longer.
