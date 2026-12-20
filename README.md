# Adaptive Nugget Banks: Project Materials

Starting materials for the *Adaptive Nugget Banks for RAG Evaluation* project.
Read [PROJECT_PLAN.md](PROJECT_PLAN.md) first.

Everything except this file, `PROJECT_PLAN.md` and `data/README.md` is copied unchanged
from the online appendix of the paper this project builds on:

> Laura Dietz, Naghmeh Farzi, Eugene Yang, Dawn Lawrie. *Too Many Questions: Deriving
> Concise and Effective Nugget Banks.* SIGIR 2026. https://doi.org/10.1145/3805712.3809981
>
> Appendix: https://github.com/laura-dietz/too-many-questions
> (commit `d50b0729`, 2026-04-21; license CC0, see `too-many-questions/LICENSE`)

You write your own code for this project. This folder contains no project code, only the
paper's materials.

## M2 submission (branch `m2-submission`, 20 Dec 2026)

This branch adds what was presented at the second supervisor meeting (M2, 18 Dec 2026; deck "Adaptive Nugget
Banks: M2 progress"), plus the code and configs the grading pipeline needs. The paper's materials above are
unchanged.

### What is here

```
├── notebooks/m2_analysis.ipynb     START HERE: every number on the M2 data/setup/findings slides, with graphs,
│                                   computed from the files below (executed; outputs saved)
├── results/m2/                     raw result files behind those numbers + README (what, which command, which commit)
│   ├── bankstats/                  bank-only analysis: repeats, invisible duplicates, paper's baseline tau
│   ├── grades/                     every kiddie grade from both judges, plus the long-prompt speed test
│   ├── kaggle/                     Kaggle run summary (versions, timings, throughput, hours per track)
│   └── figures/                    figures written by the notebook
├── src/adaptive_nuggets/           our package (8 command-line tools: anb-grade, anb-compare-grades,
│                                   anb-redundancy, anb-saturation, anb-adaptive, anb-export-leaderboard,
│                                   anb-bankstats, anb-bench)
├── tests/                          pytest (26 tests: grading end to end with a fake LLM, scoring and tau parity
│                                   with the paper's code, bank statistics)
├── notebooks/kaggle_grade.ipynb    GPU grading on Kaggle (vLLM, 2x T4); produced the results/m2/kaggle files
├── configs/                        LLM endpoints used for M2 (mlx-local, kaggle-vllm) and per-track paths
└── docs/
    ├── lab_notebook.md             experiments E0-E4: prediction, command, commit, result for each
    ├── data_access.md              where the TREC data lives and who gates it
    ├── data_dictionary.md          what each data file and output column means
    └── setup.md                    local and Kaggle setup
```

Not included (kept on the development branch): the prompt-leak analysis (not presented at M2), configs for
endpoints no presented result used (Groq, Ollama), and working notes. Commit ids quoted in
`results/m2/README.md` and `docs/lab_notebook.md` refer to the development branch `prelim-results`, which is not
published yet.

### How to reproduce

```bash
uv venv --python 3.13 && source .venv/bin/activate          # tested on Python 3.13 (Mac and Kaggle)
uv pip install -e ./prefnugget-starterkit -e ".[dev,embed,notebook]"
python -m nltk.downloader punkt punkt_tab stopwords          # autojudge-base needs these at import

pytest -q                                                    # our tests (26)
(cd prefnugget-starterkit && pytest -q -p no:cacheprovider)  # the paper's tests (20)
HF_HUB_OFFLINE=1 jupyter nbconvert --to notebook --execute --inplace notebooks/m2_analysis.ipynb   # ~15 s
```

- The notebook loads `results/m2/`. With `RECOMPUTE = True` it first reruns the bank analysis
  (`anb-bankstats`, ~30 s), which reproduces the committed files exactly. It needs `all-MiniLM-L6-v2` in the
  local Hugging Face cache; the notebook runs offline, so download it once first (~90 MB) if it is missing.
- Regrading needs an LLM endpoint: see `docs/setup.md` (Mac: `mlx_lm.server`, then `anb-grade ... --llm-config
  configs/llm/mlx-local.yml`; GPU: `notebooks/kaggle_grade.ipynb` on Kaggle). Kiddie grades from one model and
  seed should match the stored ones closely but not necessarily bit for bit, because inference on different
  hardware is not exactly deterministic.

### LLMs used

| Role | Model | Where | Used for |
|---|---|---|---|
| Judge (local smoke test) | Qwen3-4B-Instruct-2507, 4-bit MLX (`mlx-community/Qwen3-4B-Instruct-2507-4bit`) | MacBook Air M1 8 GB, `mlx_lm.server` 0.32.2 | 100 kiddie grades (lab notebook E3) |
| Judge (GPU) | Qwen2.5-7B-Instruct, fp16 (`Qwen/Qwen2.5-7B-Instruct`) | Kaggle, 2x Tesla T4, vLLM 0.33.0 | 100 kiddie grades + 150 long-prompt grades (E4) |
| Embedder (no LLM) | `sentence-transformers/all-MiniLM-L6-v2` | laptop CPU | similarity between nuggets (E1) |
| Paper's judge (reference only) | gpt-oss-120b | not run by us | produced the banks and leaderboards in `data/judge-output/` |

All grading uses the paper's prompt (`GradeNuggetAnswer`, 0-5) unchanged. The judge for the real runs is not
fixed yet: Qwen2.5-7B is the current candidate because it fits Kaggle's free GPUs. A sample graded by
gpt-oss-120b would show how far it is from the paper's model.

### Data status

- **Have:** the PrefNugget nugget banks and the paper's judge leaderboards (`data/judge-output/`), the paper's
  tau tables (`data/empirical_data/`), and the synthetic practice data (`prefnugget-starterkit/data/kiddie/`).
- **Missing:** the TREC Auto-Judge v0.2 system answers (password-gated) and the official scores (TIRA
  meta-evaluation service only). The paper's repository has a folder per track, but `runs/`, `topics/` and
  `eval/` are gitignored there (checked 20 Dec 2026). Details: `docs/data_access.md`.
- So every result here uses only the banks or the kiddie data. The research questions (RQ1 saturation, RQ2
  adaptive vs fixed banks, RQ3 cost) need the system answers. Once they arrive, grading RAGTIME, RAG and DRAGUN
  once takes about 17 GPU-hours on Kaggle (notebook §5c).
- TREC data is never committed (`trec-data/` and `outputs/` are gitignored). `results/m2/README.md` records the
  check that the committed grade files contain only kiddie data.

## What is here

```
├── PROJECT_PLAN.md                 the project: question, method, evaluation
├── too-many-questions/
│   ├── README.md                   the paper's appendix overview
│   ├── prompts.md                  the PrefNugget prompts (the method you build on)
│   ├── all_prompts.md              prompts of every method and variant in the paper
│   ├── pseudocode.md               control logic of each phase
│   └── LICENSE
├── data/                           the paper's outputs; see data/README.md
│   ├── judge-output/<track>/       nugget banks, leaderboards and configs per method
│   ├── empirical_data/             correlations of every method with the official rankings
│   └── full_empirical_result_analysis.pdf   all plots and tables
└── prefnugget-starterkit/          the paper's code: PrefNugget, GroundedNugget, QueryOnlyNugget
```

The appendix README links to `empirical_data/` and `full_empirical_result_analysis.pdf`.
In this folder both are in `data/`.

## Suggested reading order

1. The paper itself (ask your supervisor for the PDF if you do not have it).
2. `too-many-questions/pseudocode.md`, then `too-many-questions/prompts.md`: what each
   phase does and what the LLM is asked.
3. `prefnugget-starterkit/README.md`, then the code in `prefnugget-starterkit/judges/`.
   Start with `shared/rubric_common.py` (grading and scoring) and
   `prefnugget/prefnugget_judge.py` (the full pipeline).
4. `data/README.md`, then explore the files in `data/`.

## Running the starterkit

See `prefnugget-starterkit/README.md` for setup and commands. It runs on any
OpenAI-compatible LLM endpoint. The small synthetic `kiddie` dataset in
`prefnugget-starterkit/data/kiddie/` is the cheapest way to test your setup.

Never commit API keys (for example a `.env` file) or the TREC data to a shared repository.

## Practical notes

These issues are worth knowing about early:

- **DSPy version.** The starterkit allows any `dspy>=3.0`, but DSPy 3.5 fails with its LLM
  backend (`TypeError: Object of type Request is not JSON serializable`). Install DSPy 3.1,
  the version the paper used: `pip install "dspy>=3.1,<3.2"`.
- **Grading an existing bank.** `auto-judge run` can grade responses against a nugget bank
  you already have, without generating new nuggets. See the `--nugget-banks` and
  `--no-create-nuggets` options (`auto-judge run --help`).
- **What gets saved.** The judge writes per-response totals (`*.eval.txt`), not the grade of
  each individual nugget. Check what your analysis needs before you spend money on grading.
- **Prompt caching.** Setting `CACHE_DIR` (see the starterkit README) caches LLM answers,
  so repeating an identical run costs nothing.
- **Two leaderboard column orders.** Leaderboard files come in two 4-column orders; see
  `data/README.md`.
