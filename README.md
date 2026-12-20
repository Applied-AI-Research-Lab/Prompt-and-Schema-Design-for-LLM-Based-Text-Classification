# Evaluating Prompt and Schema Design for LLM-Based Text Classification

Code, inputs and results for the paper *Evaluating Prompt and Schema Design for LLM-Based Text Classification: A Study of Consumer Complaints*.

Decision models return a probability for every permitted answer of a form. The study tests how the form itself should be designed, with four controlled experiments on 2,027 consumer complaints filed with the U.S. Consumer Financial Protection Bureau (CFPB) and seven systems.

## Repository layout

| Path | Content |
|---|---|
| `bp06/` | Data preparation, request records, prompts, readout, metrics, statistics and analysis |
| `bp06/runners/` | Jev, Perplexity and OpenAI Decisions API client, Clef, Perplexity Decider, vLLM readout of Qwen3.8 and Gemma-4, ModernBERT reference |
| `tests/` | Unit tests (metrics, statistics, readout, response parsing, records) |
| `scripts/` | Environment setup, model download, run launcher, final API retries and analysis, hosted/local Perplexity agreement check |
| `verification/` | Independent re-computation of every table and of the derived numbers (does not import `bp06`) |
| `data/tasks/cfpb/` | Test sample (2,027), training sample of the supervised reference (20,000), 300 complaints of two held-out products, taxonomy, `manifest.json` with the SHA-256 of the test sample |
| `data/without_deduplication/cfpb/` | The same sampling without removing repeated narratives (used only for the duplicate statistics in `verification/extras_bp06.py`) |
| `data/records/cfpb/` | The input of every decision: one file per condition, exactly as the systems received it |
| `results/main/raw/` | Every prediction (one JSONL row per complaint, system and condition) |
| `results/main/tables/` | Analysis tables (`e1`, `e2`, `e3`, `e3_swap`, `e4`, `efficiency`, `coverage`) |
| `results/main/recomputed/` | Output of `verification/` |
| `logs/` | The two run logs read by `verification/extras_bp06.py` (data build and ModernBERT training) |
| `external/clinc/` | CLINC150 intent data (`data_full.json`, `domains.json` of `clinc/oos-eval`, CC BY 3.0) |
| `data/tasks_round1/` | Inputs of the second run: further out-of-taxonomy complaints from the same de-duplicated pool, CLINC150 sample, `manifest_round1.json` |
| `data/records_round1/` | The input of every decision of the second run, one file per condition |
| `results/round1/raw/` | Every prediction of the second run |
| `results/round1/tables/` | Tables of the second run (`drift`, `perm`, `e4r`, `e3r`, `e5`, `clinc`, `coverage`, `efficiency`) and `api_status.json` (models echoed by the APIs) |
| `results/round1/recomputed/` | Output of `verification/verify_round1.py` |
| `results/main/recomputed/round1_offline/` | Output of `verification/round1_offline.py` (further analyses of the main-run predictions) |

## Experiments

| Experiment | Conditions | What varies |
|---|---|---|
| E1 bundling | `e1_{product,issue}_{b1,b4,b8,b8last,b1rep}` | target question alone, or with 3 or 7 further questions in the same request; `b8last`: target last; `b1rep`: second run of the target alone |
| E2 hierarchy | `e2_issue`, `e2_sub_gold`, `e2_flat`, `e2_both` | issue, then sub-issue given the true issue, versus one choice among all issue/sub-issue leaves; both in one request |
| E3 wording | `e3_label`, `e3_def`, `e3_rules`, `e3_swap` | option text: label, short definition, definition with inclusion and exclusion rules, two definitions swapped |
| E4 "Other" | `e4_none`, `e4_other`, `e4_noinfo` | two products removed from the options: no abstention option, "Other", "Not enough information" |

### Second run (14 December 2026)

Each comparison of the second run has its reference conditions in the same run (`bp06/config_round1.py`, selected with `BP06_ROUND1=1`).

| Experiment | Conditions | What varies |
|---|---|---|
| Drift and order | `e1_{product,issue}_{b1,b1rep,b8,b8perm1,b8perm2}` | target alone, repeated, in the eight-question bundle, and in two random question orders drawn per complaint |
| Further holdouts | `e4h{2,3,4,5}_{none,other,noinfo}` | one product removed: Mortgage (h2), Prepaid card (h3), Credit card (h4), Debt or credit management (h5); 600 in-taxonomy and 200 out-of-taxonomy complaints each |
| Definition swaps | `e3r_def`, `e3r_swap_{cc_cs,dc_cr,mo_vl,pc_mt}` | definitions of two products swapped: credit card/checking, debt collection/credit reporting, mortgage/vehicle loan, prepaid card/money transfer |
| Three-level form | `e5_product`, `e5_issue_gp`, `e5_sub_gi`, `e5_flat` | product, issue given the true product, sub-issue given the true issue, versus one choice among the 150 most frequent leaves |
| CLINC150 | `c2_domain`, `c2_intent_gd`, `c4_{none,other,noinfo}` | domain then intent versus one choice among 150 intents; 500 out-of-scope requests with no abstention option, "Other" or "Not enough information" |

Multi-question requests (E1, `e2_both`) run on Jev, the hosted Perplexity and OpenAI APIs and Clef, which accept several questions per request; the other systems run all single-question conditions.

## Data

Complaints received from 1 July 2023 to 31 May 2024 from the archived snapshot `davidheineman/consumer-finance-complaints-large` of the CFPB Consumer Complaint Database (January 2025; CFPB data are in the public domain). Each identical narrative is kept once, for its earliest complaint; narratives are truncated to 8,000 characters. `python -m bp06.data` downloads the snapshot and rebuilds `data/tasks/`; `python -m bp06.records` rebuilds `data/records/`.

## Systems

| Results folder | System |
|---|---|
| `jev` | Jev 1.13, TypeSafe AI API (`jev-1.13.0`) |
| `pplx_api` | Perplexity Decisions API (`pplx-decider-v1.1-27b`) |
| `openai` | OpenAI Decisions API (`gpt-6-luna`) |
| `clef` | Clef 27B (`Cloudflare/clef`) |
| `pplx` | Perplexity Decider v1.1 27B, local (`perplexity-ai/pplx-decider-v1.1-27b`) |
| `qwen_readout`, `gemma_readout` | Option-probability readout of `Qwen/Qwen3.8-27B-FP8` and `google/gemma-4-31B-it` (vLLM) |
| `modernbert` | ModernBERT-large fine-tuned on the 20,000 training complaints (supervised reference) |

The hosted APIs were queried on 14 October 2026 (main run) and 14 December 2026 (second run) and can change behind an unchanged model identifier; between the two runs the Perplexity Decisions API changed how it processes bundled questions (`results/round1/tables/drift.csv`, `perm.csv`).

## Setup

Three Python 3.12 environments are used, because the models pin different library versions:

```bash
tcsh scripts/setup_server.csh
tcsh scripts/download_models.csh
```

The GPU stack (`requirements-cuda.txt`) is pinned to CUDA 12.9 builds of torch 2.13.0 and vLLM 0.31.0; Clef uses transformers 5.10.2 and Perplexity Decider transformers 5.17.0. The experiments ran on four NVIDIA H100 NVL GPUs.

API keys are read from environment variables only:

```bash
export TYPESAFE_API_KEY=...
export PERPLEXITY_API_KEY=...
export OPENAI_API_KEY=...
```

## Running

```bash
bash scripts/launch_tmux.sh prepare
bash scripts/launch_tmux.sh full
bash scripts/finish_after_run.sh
```

`launch_tmux.sh full` starts one tmux session per GPU and one per hosted API; all runners are resumable. The second run is started with one command, which prepares its inputs, runs a pilot with an automatic completeness check, starts one tmux session per GPU and per hosted API, retries failed API requests and writes the tables:

```bash
bash scripts/round1.sh
bash scripts/round1.sh status
```
 `finish_after_run.sh` waits for the runners, retries failed API requests, checks the agreement of the hosted and local Perplexity Decider and writes the tables (`python -m bp06.analyze --run-name main`).

## Reproducing the tables from the stored predictions

```bash
find . -name "*.jsonl.gz" -exec gunzip {} +
python -m bp06.analyze --run-name main
python verification/verify_bp06.py . results/main/recomputed
python verification/extras_bp06.py . results/main/recomputed
python -m pytest tests
BP06_ROUND1=1 python -m bp06.analyze_round1 --run-name round1
BP06_ROUND1=1 python -m pytest tests
python verification/verify_round1.py .
python verification/round1_offline.py . results/main/recomputed/round1_offline
```

`verify_bp06.py` recomputes every table with its own code and compares it cell by cell with `results/main/tables`; ECE values of systems with coarse probabilities depend on how tied confidences are ordered, so for every ECE cell it also reports the range over 1,000 random tie orders. `extras_bp06.py` computes the data statistics, the paired tests and the token counts reported in the paper. `verify_round1.py` recomputes the main second-run results without importing `bp06`. `round1_offline.py` computes the Wilcoxon signed-rank tests of E1, the equivalence tests of E3, the E2 comparison by product, macro-averaged and length-stratified accuracy, the E4 results by held-out product and at operational thresholds, and the label-noise analysis with merged near-synonymous issues.

## Licence

The code is released under the Apache License 2.0. The complaint texts come from the CFPB Consumer Complaint Database, which is in the public domain. The CLINC150 data are distributed under the Creative Commons Attribution 3.0 licence.
