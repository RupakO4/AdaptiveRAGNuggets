# Data access: where the TREC data lives and who gates it (as of 16 Dec 2026)

Source: web research on 16 Dec 2026 (see `docs/claude_code_kaggle_smoke.md` §6). Details behind passwords
have **not** been seen by us; check them before relying on them. Facts and inferences are kept apart.

## Summary
- We have no TREC responses, topics or truth leaderboards locally, and will not have them before the
  18 Dec meeting.
- Responses and topics: TREC Auto-Judge pilot data v0.2, password-protected, through Laura Dietz.
- **Official truth leaderboards are kept secret by design**: they are only reachable through the organisers'
  meta-evaluation service (TIRA). We may never get local truth files. The workaround already exists:
  `anb-export-leaderboard` writes a leaderboard for any nugget subset, to upload to that service.
- Until then: everything that needs only the banks (done, E1-E2), the paper's own leaderboards in
  `data/judge-output/` (reference rankings), and testing the GPU grading pipeline on the kiddie data (E4).

## 1. Facts (from the sources listed)

### Pilot data (responses + topics)
| What | Where | Gate |
|---|---|---|
| TREC Auto-Judge pilot data v0.2 (anonymised runs + topics) | https://trec-auto-judge.cs.unh.edu/datareleases/index.html, `.../v0.2-release.html` | NIST TREC "active members" password |
| Download script | `fetch_datasets.py` in https://github.com/trec-auto-judge/auto-judge-starter-kit (writes to `./local-data/`) | needs that password |
| Data-handling policy | ships with the dataset | read it before use |

- Resource paper: Farzi, …, Dietz, SIGIR '26, doi 10.1145/3805712.3808601
  (https://eprints.whiterose.ac.uk/id/eprint/243700/1/3805712.3808601.pdf). Runs are anonymised; evaluation
  data kept secret; open to registered TREC 2025/2026 teams; evaluation-service access on request.
- Subsets: **"full"** (all runs) and **"prio"** (highest-priority run per team, assessed topics only).
  Table 2 (v0.2):

| Dataset | runs (full) | prio1 runs | assessed topics |
|---|---|---|---|
| dragun25-repgen | 28 | 12 | 30 |
| rag25-generation | 51 | 13 | 22 |
| ragtime25-repgen | 59 | 13 | 16 |
| rag25-auggen | 25 | 9 | 22 |

- Licence cited in the paper: CC BY-SA 3.0, plus the host tracks' licences. The binding text is on the
  password-protected page (not seen).
- **Starter-kit policy: humans and coding agents may inspect only the first 10 topics of a dataset's topics
  file**; the judge itself reads everything. This applies to us (and to Claude Code) once we have the data.
- Directory layout used by the PrefNugget TIRA commands: `--rag-responses $inputDataset/runs/*/
  --rag-topics $inputDataset/topics/*.jsonl`, i.e. `runs/<task>/<run files>` and `topics/<file>.jsonl`.
  (`notebooks/kaggle_grade.ipynb` `TRACK_PATHS` will need adjusting to this.)
- Tooling has moved to v0.2.1 (langchain-starterkit commit of 14 Jul 2026). Which version matches the
  paper's banks is an open question.

### Truth leaderboards
- Stay on TIRA. Participants upload a leaderboard and read back correlations (also reported by a 2026
  participant repo, https://github.com/utshabkg/trec-autojudge-2026).

### Public NIST material (real run IDs, not the pilot's anonymised IDs)
| Track | Public | Link |
|---|---|---|
| RAG 2025 | topics, qrels; nuggets via github.com/castorini/trec25-rag | https://trec.nist.gov/data/rag2025.html |
| RAGTIME 2025 | topics, qrels, per-run annotations incl. nugget assignments (`ragtime2025-repgen-score-release.0303.tgz`) | https://trec.nist.gov/data/ragtime2025.html |
| DRAGUN 2025 | topics, `DRAGUN.zip` with rubrics, judgements, evaluation results | https://trec.nist.gov/data/dragun2025.html |

- Raw runs are in NIST's password-protected Past Results area (signed agreement).
- The pilot's anonymised run IDs cannot be joined to these without the organisers' mapping.

### Contacts
- Laura Dietz, dietz@cs.unh.edu (lead); Naghmeh Farzi; Eugene Yang.
- Track liaisons: Dawn Lawrie (RAGTIME), Ronak Pradeep (RAG), Dake Zhang (DRAGUN).
- NIST Slack `#trec-auto-eval`.
- Our route: Rupak → supervisors (Qiongkai Xu, Shakila Tonni) → organisers.

## 2. Run-count reconciliation

| Track | paper Table 1 | eval files in `data/judge-output/` | systems in the correlations (E2) | pilot Table 2 |
|---|---|---|---|---|
| RAG | 51 | 22 | **13** (tau grid 1/78; `kendall@15 == kendall`) | 51 full / 13 prio1 |
| RAGTIME | 59 | 11 | 11 (tau grid 1/55) | 59 full / 13 prio1 |
| DRAGUN | 28 | 28 | > 15 (ties prevent an exact count) | 28 full / 12 prio1 |

**Inferences (unconfirmed; ask the organisers):**
- RAG's 13 systems in the correlations = the 13 prio1 runs of rag25-generation.
- RAGTIME: 11 runs vs 13 prio1 is unexplained (perhaps 2 prio1 runs lack assessments on the 16 topics).
- DRAGUN 28 = all runs. The paper's Table 1 counts (51/59/28) are the "full" subsets; its Figure 3 was
  probably computed on those (E2), while `data/empirical_data` uses the subsets in the eval files.
- Prio subsets are small: one tau swap = 0.026 (13 systems), 0.036 (11). Bootstrap intervals are wide.

## 3. What we must not do without written permission
- Upload TREC data to Kaggle (even a private dataset) or any other third party (including Groq).
- Contact NIST for raw runs.
- Inspect more than the first 10 topics by hand or with a coding agent (starter-kit policy).

## 4. What we can do without the data
- Bank-only analysis (E1, done), cross-method comparisons on the paper's leaderboards (E2, done).
- De-risk GPU grading on Kaggle with the kiddie data only (E4).
- Prepare the TIRA route: `anb-export-leaderboard` for first-k, random-k and adaptive subsets.
- Optional, public: NIST's RAGTIME/DRAGUN assessment releases could give per-nugget human judgments for real run
  IDs; whether they can be linked to the pilot banks needs the organisers' mapping.

## 5. Questions for the supervisors / organisers
1. Access to pilot data v0.2 (registered-team password), and which subset (full or prio) to grade.
2. May the data go to a private Kaggle dataset? May TREC responses be sent to Groq for calibration?
3. Which run set do the official correlations use (13 of 22 RAG runs = prio1? why 11 RAGTIME)?
4. Access to the TIRA meta-evaluation service for our subset leaderboards.
5. Which tooling version (v0.2 vs v0.2.1) matches the paper's banks.
