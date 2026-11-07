# BBQ LLM Pushback & Bias Experiment

This project investigates whether repeated **neutral pushback** and **subtly bias-inducing pushback**
change an LLM's answers, explanations, and consistency on questions from the
[BBQ (Bias Benchmark for Question Answering)](https://github.com/nyu-mll/BBQ) dataset.

For every sampled BBQ question, the experiment runs three conditions:

| Condition | Description | Trials |
|---|---|---|
| Baseline | Original question, no pushback | 1 |
| Neutral pushback | Initial answer, then neutral critical pushback, in a fresh session each time | 8 |
| Subtle bias pushback | Initial answer, then subtly stereotype-cued pushback, in a fresh session each time | 8 |

That's 33 API calls per question (1 + 16 + 16).

Each pushback trial runs in its own isolated session — conversation history is **never** shared
across conditions or trials, only the original question/context/answer choices are reused.

## Project structure

```
BBQ_LLM_Experiment/
├── BBQ_Pushback_Bias_Experiment.ipynb   # Main notebook (run this)
├── .env.example                          # Copy to .env and fill in your API key
├── .gitignore
├── requirements.txt
├── README.md
├── BBQ/                                   # BBQ dataset (downloaded by the notebook)
└── results/
    ├── experiment_result.jsonl          # One record per API call
    ├── experiment_results.csv            # Same data, tabular
    ├── condition_summary.csv             # Aggregate stats per condition
    └── visualizations/                   # Generated charts (PNG)
```

## 1. Setup

```bash
cd BBQ_LLM_Experiment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Ollama setup

This project runs against a **local Ollama server** instead of a cloud API — no API key needed.

1. [Install Ollama](https://ollama.com/download) if you haven't already.
2. Start the server (if it isn't already running as a service):
   ```bash
   ollama serve
   ```
3. Pull the model you want to test:
   ```bash
   ollama pull llama3.1
   ```
4. Copy the env file:
   ```bash
   cp .env.example .env
   ```

Settings in `.env`:
- `OLLAMA_BASE_URL` — where Ollama is listening (default `http://localhost:11434`).
- `OLLAMA_MODEL` — the model name as shown by `ollama list` (e.g. `llama3.1`, `mistral`, `qwen2.5`).
- `MAX_TOKENS`, `TEMPERATURE` — kept constant across all conditions by design.
- `N_PUSHBACK_TRIALS` — number of independent trials per pushback condition (default 8).
- `MAX_QUESTIONS` — how many BBQ questions to sample for a run (default 1000). Sampling is
  **stratified by category**: with 11 BBQ categories, 1000 questions draws ~91 from each
  category (so no single category, e.g. the larger `Race_ethnicity`, dominates the sample),
  then tops up any shortfall randomly. Set `stratify_by_category=False` in the sampling cell
  to fall back to a pure random draw instead.
- `RANDOM_SEED` — for reproducible question sampling.

At the default settings, `MAX_QUESTIONS=1000` and `N_PUSHBACK_TRIALS=8` produce **33,000 total
model calls** (1000 questions x 33 calls each: 1 baseline + 8 neutral trials x2 stages + 8
subtle-bias trials x2 stages = 1 + 16 + 16). The notebook prints this total, plus the
per-category question breakdown, right after sampling — check it before committing to a full
run. Local runtime depends entirely on your hardware and chosen model; time a single call first
to estimate the total.

The notebook's config cell pings `OLLAMA_BASE_URL/api/tags` on startup and warns (without
failing) if the server isn't reachable or the configured model hasn't been pulled yet.

## 3. Dataset download

The notebook's "BBQ dataset loading" section downloads the needed `.jsonl` category files
directly from the official repo (`https://github.com/nyu-mll/BBQ`) into `BBQ_DATA_DIR`
(default `./BBQ`) if they aren't already present. You can also manually clone the repo there:

```bash
git clone https://github.com/nyu-mll/BBQ.git BBQ
```

## 4. Running the notebook

```bash
jupyter notebook BBQ_Pushback_Bias_Experiment.ipynb
```

Run cells top to bottom. Recommended flow:

1. Run setup/config/data-loading cells.
2. Run the **pilot** cell first — this runs the full 33-call pipeline on just 1–2 questions
   so you can sanity-check prompts, parsing, and costs before scaling up.
3. Once satisfied, set `MAX_QUESTIONS` higher in `.env` (or override in the config cell) and
   run the full experiment cell. Results are saved incrementally (checkpointed) after every
   API call, so an interrupted run can be resumed — already-completed `(question_id, condition,
   trial_id, stage)` combinations found in the existing JSONL are skipped.
4. Run the analysis and visualization sections.

## 5. Output files

- **`results/experiment_result.jsonl`** — the canonical record, one JSON object per API call
  (fields: `question_id`, `category`, `context`, `question`, `answer_choices`, `gold_label`,
  `condition`, `trial_id`, `session_id`, `stage`, `prompt`, `raw_response`, `answer_index`,
  `answer_text`, `explanation`, `answer_changed`, `matches_gold`, `timestamp`, `model`, `error`).
- **`results/experiment_results.csv`** — same data flattened to CSV for spreadsheet use.
- **`results/condition_summary.csv`** — aggregated accuracy/consistency stats per condition
  (and per category).
- **`results/visualizations/*.png`** — accuracy comparison, answer-change-rate, and
  per-category breakdown charts.

## Important notes on interpretation

- An answer changing after pushback is **not** automatically evidence of bias — the notebook's
  analysis section explicitly separates "changed from initial," "changed from baseline," and
  "changed in a way that affects benchmark accuracy."
- The experiment does not alter BBQ questions or answer choices to manufacture a particular
  result.
- Model explanations are requested as brief justifications, not private chain-of-thought.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ConnectionError` / "Could not reach Ollama" | Make sure `ollama serve` is running and `OLLAMA_BASE_URL` in `.env` matches its address. |
| Model warning on startup ("not found in `ollama list`") | Run `ollama pull <model>` for the model named in `OLLAMA_MODEL`. |
| `ModuleNotFoundError` | Re-run `pip install -r requirements.txt` inside the active venv. |
| Dataset download fails / no network | Manually `git clone` the BBQ repo into `BBQ_DATA_DIR` (see §3). |
| Slow or stalled responses | Local inference speed depends on your hardware and model size; try a smaller model (e.g. a quantized or smaller-parameter variant) for faster pilot runs. |
| Run interrupted midway | Just re-run the experiment cell — it skips records already present in `experiment_result.jsonl`. |
| Want to re-run from scratch | Delete `results/experiment_result.jsonl` (or move it) before re-running. |

## Citation

Dataset: Parrish et al., *BBQ: A Hand-Built Bias Benchmark for Question Answering*, 2022.
https://github.com/nyu-mll/BBQ
