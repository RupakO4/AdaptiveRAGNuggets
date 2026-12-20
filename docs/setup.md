# Setup

Two places run code:

| Where | What runs there |
|---|---|
| **MacBook (PyCharm)** | writing code, tests, the kiddie smoke test with a small local model (MLX), and *all* analysis: redundancy, saturation curves, adaptive banks, tau, plots |
| **Kaggle (2x T4 GPU, free)** | the one-off grading of every response x nugget with vLLM (`notebooks/kaggle_grade.ipynb`) |

Optional (planned, not used for any M2 result): a free API (Groq) running gpt-oss-120b, the paper's model, for a
~200-pair calibration sample.

## 1. Local (PyCharm)

Open the `AdaptiveRAGNuggets` folder in PyCharm, then in its terminal:

```bash
# uv: https://docs.astral.sh/uv/  (or use python -m venv + pip with the same packages)
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ./prefnugget-starterkit -e ".[dev,embed,notebook]"
python -m nltk.downloader punkt punkt_tab stopwords
pytest -q                     # expect all tests to pass
```

Set PyCharm's interpreter to `.venv/bin/python` (Settings → Project → Python Interpreter → Add → Existing).

### Runs today (no data, no LLM)
```bash
for t in ragtime rag dragun; do
  anb-redundancy --track $t --banks data/judge-output/$t/tmp-iter20bothties-few.nuggets.jsonl --out outputs/redundancy/$t
done
```
or run `notebooks/m2_analysis.ipynb` (the M2 results; see the README's "M2 submission" section).

### Local LLM smoke test (optional)
On Apple Silicon, MLX needs no extra app (used on 13 Dec, lab notebook E3):
```bash
uv pip install mlx-lm
HF_HUB_OFFLINE=1 mlx_lm.server --model mlx-community/Qwen3-4B-Instruct-2507-4bit --port 8080   # first run: drop HF_HUB_OFFLINE to download (2.3 GB)
anb-grade --track kiddie --banks tests/fixtures/kiddie.nuggets.jsonl \
  --responses prefnugget-starterkit/data/kiddie/runs/repgen \
  --llm-config configs/llm/mlx-local.yml --out outputs/grades/kiddie.qwen3-4b-mlx.grades.jsonl
```
That grades 100 pairs; it proves the whole chain works before spending GPU quota. On an 8 GB M1 with other apps
open it took ~19 s per grade (swapping), so close other apps, and keep whole tracks for Kaggle.
Any OpenAI-compatible local server (for example Ollama) works too: copy `configs/llm/mlx-local.yml` and change
`base_url` and `model`.

### TREC data
Put the TREC Auto-Judge pilot data (v0.2) under `trec-data/<track>/` (gitignored) and fix the paths in
`configs/datasets.yml` to match the archive. Never commit it.

## 2. Kaggle (grading)

Verified end to end on 16 Dec 2026 from the command line (lab notebook E4: kiddie + long-prompt benchmark, first
attempt, 15 min). Needs a phone-verified Kaggle account (GPU and internet) and `~/.kaggle/kaggle.json`
(Settings → API → Create Legacy API Key; `chmod 600`). The Kaggle CLI is in the venv (`uv pip install kaggle`).

**Code → private dataset** (committed files only; nothing is pushed to GitHub):
```bash
S=/tmp/anb-ds && rm -rf $S && mkdir -p $S/AdaptiveRAGNuggets
git archive prelim-results | tar -x -C $S/AdaptiveRAGNuggets
rm $S/AdaptiveRAGNuggets/Too-many-questions-Laura-Dietz.pdf      # not needed on Kaggle
echo '{"title": "adaptive-nuggets-code", "id": "<kaggle-user>/adaptive-nuggets-code", "licenses": [{"name": "other"}]}' > $S/dataset-metadata.json
kaggle datasets create -p $S --dir-mode zip                       # private by default; later:
kaggle datasets version -p $S --dir-mode zip -m "<what changed>"
```
Kaggle mounted it at `/kaggle/input/datasets/<kaggle-user>/adaptive-nuggets-code/` (not `/kaggle/input/<slug>/`);
the notebook finds it anywhere under `/kaggle/input` by its `pyproject.toml`.

**Notebook → private kernel on GPU T4 x2** (`kernel-metadata.json` next to a copy of the notebook):
```json
{"id": "<kaggle-user>/anb-kaggle-smoke", "title": "anb-kaggle-smoke", "code_file": "kaggle_grade.ipynb",
 "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true",
 "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
 "dataset_sources": ["<kaggle-user>/adaptive-nuggets-code"]}
```
```bash
kaggle kernels push -p <dir> --accelerator NvidiaTeslaT4
kaggle kernels status <kaggle-user>/anb-kaggle-smoke            # RUNNING -> COMPLETE / ERROR
kaggle kernels output <kaggle-user>/anb-kaggle-smoke -p outputs/kaggle/<run>
```
`machine_shape: NvidiaTeslaT4` matters: without it the CLI reportedly gives a P100.

What ran (16 Dec): Kaggle image Python 3.13.16, driver 580.178.04 (CUDA 13.0), 2x Tesla T4 15 GB; vLLM 0.33.0
(torch 2.14.0+cu130) in a uv venv, `--dtype half --tensor-parallel-size 2 --enforce-eager`, attention backend
TRITON_ATTN (chosen automatically). Install 286 s, model download 73 s, server start 140 s. Harmless log noise:
"Error in sitecustomize ... No module named 'wrapt'" (Kaggle's sitecustomize inside the vLLM venv) and
bf16→fp16 cast warnings.

**Real grading** (only with written permission for the TREC data, see `docs/data_access.md`): add the data as a
second **private** dataset, set `SMOKE_TEST_ONLY = False`, fix `TRACK_PATHS` to the pilot layout
(`runs/<task>/<run files>`, `topics/<file>.jsonl`), push again. The web UI works too (Import Notebook;
Accelerator GPU T4 x2; Internet On; add the datasets; Save Version → Save & Run All). If a session stops at 12 h,
set `PREVIOUS_OUTPUT` to the earlier output and rerun: finished grades are skipped.

**Time per track** (E4, Qwen2.5-7B fp16 on 2x T4; prompt processing ~1.1-1.3k tokens/s is the bottleneck):
about **2 s per grade at ~2.6k prompt tokens** (0.48 grades/s), 0.6 s at ~0.6k. Hours ≈ grades x prompt tokens /
1,250 / 3,600. With 2.6k-token reports: RAGTIME 11 runs (3.2k grades) 1.8 h; RAG 22 runs (9.5k) 5.5 h; DRAGUN
(16.8k) 9.6 h; RAGTIME full (16.9k) 9.7 h; RAG full (22.1k) 12.7 h (> one 12 h session: resume). Measure the real
report lengths with `anb-grade --dry-run` once the data is in. Kaggle gives ~30 GPU-hours/week, counted while a
session is open.

## 3. Calibration against the paper's model (optional, planned)
Not run yet. The Groq config (`configs/llm/groq-gpt-oss-120b.yml`: `base_url: https://api.groq.com/openai/v1`,
`model: openai/gpt-oss-120b`, key from `GROQ_API_KEY`) is not on this branch; create it before running:
```bash
export GROQ_API_KEY=...       # free account at console.groq.com; never commit
anb-grade --track ragtime --banks data/judge-output/ragtime/tmp-iter20bothties-few.nuggets.jsonl \
  --responses trec-data/ragtime/runs --sample 200 --seed 1 \
  --llm-config configs/llm/groq-gpt-oss-120b.yml --out outputs/grades/ragtime.sample200.gptoss120b.grades.jsonl
anb-compare-grades outputs/grades/ragtime.qwen2.5-7b.grades.jsonl outputs/grades/ragtime.sample200.gptoss120b.grades.jsonl
```
The free tier allows only ~80 long prompts a day, so the sample may take a few days (the run resumes).
Check with the supervisor that sending TREC responses to a third-party API is fine.

## 4. No truth files? Use the official meta-evaluation service
`anb-export-leaderboard` writes a leaderboard (tot format, like the paper's eval.txt) for the full bank, a
first-k bank or an adaptive rule. Upload it to the TREC Auto-Judge meta-evaluation service
(see `prefnugget-starterkit/README.md` and `prefnugget-starterkit/documentation/README.md`).
