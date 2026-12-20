# Adaptive Nugget Banks: M2 submission

## Notebook

`notebooks/m2_analysis.ipynb` is the place to start. It rebuilds every number on the M2 slides (18 Dec 2026) from
the files in `results/m2/`, with graphs, in the order of the deck:

1. Data inventory: topics and nuggets per track in the PrefNugget banks
2. Repeats in the nugget banks: threshold sweep, sample pairs, share flagged, what survives de-duplication
3. Invisible duplicates: recomputed from the bank files
4. Pipeline check on the practice data (kiddie): our scores vs the paper's code, Kendall tau
5. Judges: Qwen3-4B (Mac, MLX) vs Qwen2.5-7B (Kaggle, vLLM): grade distributions, agreement, speed and
   GPU-hours per track
6. Next steps

The last cell compares each computed number with the claim on the slide. The notebook is committed with its
outputs, so it can be read on GitHub without running it.

`notebooks/kaggle_grade.ipynb` is the GPU grading pipeline (Kaggle, 2x T4, vLLM). It produced the Kaggle files in
`results/m2/kaggle/`.

## Results

`results/m2/` holds the raw result files behind the notebook. `results/m2/README.md` lists each file: what it is,
the command and commit that made it, and where the notebook uses it.

- `bankstats/`: bank-only analysis (repeats, invisible duplicates, the paper's baseline tau)
- `grades/`: every kiddie grade from both judges, plus the long-prompt speed test
- `kaggle/`: the Kaggle run summary (versions, timings, throughput, hours per track)
- `figures/`: the figures the notebook writes

## Source code

`src/adaptive_nuggets/` is our package. It has 8 command-line tools:

| Tool | What it does |
|---|---|
| `anb-grade` | grades every (answer, nugget) pair once with the paper's prompt and saves every grade (the only LLM step) |
| `anb-compare-grades` | agreement between two judges on the same pairs |
| `anb-redundancy` | text similarity of each nugget to earlier nuggets of its topic |
| `anb-bankstats` | bank-only analysis used in the notebook (repeats, duplicates, baseline tau) |
| `anb-saturation` | RQ1: ranking quality (Kendall tau) as the bank grows from 1 to 20 nuggets |
| `anb-adaptive` | RQ2/RQ3: per-topic bank sizes vs fixed sizes, and grading cost |
| `anb-export-leaderboard` | leaderboard for any nugget subset, for the official meta-evaluation service |
| `anb-bench` | grading throughput on long prompts |

`tests/` has 26 tests: grading end to end with a fake LLM, scoring and tau parity with the paper's code, and the
bank statistics.

## How to run

Set up (Python 3.13, tested on a Mac and on Kaggle):

```bash
uv venv --python 3.13 && source .venv/bin/activate
uv pip install -e ./prefnugget-starterkit -e ".[dev,embed,notebook]"
python -m nltk.downloader punkt punkt_tab stopwords
```

Run the tests and the notebook (offline, about 15 s):

```bash
pytest -q
HF_HUB_OFFLINE=1 jupyter nbconvert --to notebook --execute --inplace notebooks/m2_analysis.ipynb
```

The notebook reads `results/m2/`. Set `RECOMPUTE = True` in its first cell to rerun the bank analysis first
(about 30 s). That needs the `sentence-transformers/all-MiniLM-L6-v2` model in the local Hugging Face cache
(~90 MB). Set `RUN_TESTS = True` to run both test suites from the notebook.

Regrade the kiddie data with a local model (Mac, MLX):

```bash
uv pip install mlx-lm
mlx_lm.server --model mlx-community/Qwen3-4B-Instruct-2507-4bit --port 8080
anb-grade --track kiddie --banks tests/fixtures/kiddie.nuggets.jsonl \
  --responses prefnugget-starterkit/data/kiddie/runs/repgen \
  --llm-config configs/llm/mlx-local.yml --out outputs/grades/kiddie.qwen3-4b-mlx.grades.jsonl
```

On a GPU, run `notebooks/kaggle_grade.ipynb` on Kaggle (GPU T4 x2, internet on), with this repository attached
as a dataset. Its first cell has the settings.
