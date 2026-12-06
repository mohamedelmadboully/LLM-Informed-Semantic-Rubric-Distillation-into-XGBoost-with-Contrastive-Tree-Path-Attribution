# Windows Endpoint Triage — Research Artifact

**Canonical manuscript:** `paper/Endpoint_Triage.tex` and `paper/Endpoint_Triage.pdf` (IEEE conference format). This is a revised V1 research artifact, not a new V2 model or a claim of production readiness.

## Directory map

| Directory | Purpose |
|---|---|
| `paper/` | Single current IEEE manuscript and compiled PDF. |
| `datasets/` | Original frozen normalized Splunk and OTRF Parquet files, teacher cache, download manifests and third-corpus audit. |
| `models/` | Original three exported 660-tree models. SHA-256 locked; reruns do not modify them. |
| `ml_pipeline/` | Dataset preparation, teacher import, Stage 1 training and Stage 2 XAI benchmark. |
| `go_runtime/inference/` | Standalone Go inference and contrastive Saabas explanation CLI. |
| `go_runtime/extraction/` | Corrected standalone Go extractor with normalized JSONL input option. |
| `go_runtime/download/` | Corpus downloader; no download is performed by the smoke test. |
| `results/figures/` | Historical figure assets, including the Figure 4 scaling plot. |
| `results/historical/` | Archived summaries and follow-up evidence recovered from the author's files. |
| `results/validation/` | Actual synthetic regression test results from this revision. |
| `reproducibility/` | Verification, smoke tests, frozen-model corpus audit, and multi-seed rerun utility. |
| `studies/analyst_review/` | Private case preparation, blank analyst forms, author-review scoring, agreement analysis and study protocols. |
| `archive/` | Historical reference implementations and scripts; not active entry points. |

## Start here

Run these from the artifact root, with Python 3.12+ and Go 1.23+ installed.

```sh
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python reproducibility/verify_manifest.py
python reproducibility/runtime_smoke.py
go test ./...
```

`runtime_smoke.py` builds the two active Go commands and tests three frozen models on deterministic synthetic vectors; it additionally trains small synthetic hard- and soft-target native XGBoost models and verifies their exports. Results are written to `reruns/runtime_smoke.json`. No OTRF or Splunk accuracy claim follows from these tests.

### Frozen model demo

```sh
go run ./go_runtime/inference --model models/xgb_v1_soft_kd.json
```

Batch mode expects a JSON object with `samples` (an array of finite, 21-element numeric vectors in the model's `feature_names` order). `--bench-in` and `--bench-out` take file paths. The Go extractor accepts normalized event objects, one per line, using `go run ./go_runtime/extraction --normalized`. This command does not replace a validated live endpoint collector or Python's observable-event selection policy.

### Retrospective experiments (require Parquet support)

```sh
python reproducibility/corpus_audit.py
python reproducibility/rerun_seeds.py --seeds 42 123 456 789 2026
python reproducibility/rerun_seeds.py
python ml_pipeline/stage1_soft_distillation.py
python ml_pipeline/stage2_xai_benchmark.py
```

Reruns go under `reruns/`. Stage 2 retrains a new T=1.0 booster and is not a reconstruction of the historical frozen native booster. The 15-seed utility covers the basic training arms, including hard, soft and smoothing; it does not recreate every paper ablation or the historical seed logs. The original OTRF corpus was used for model-temperature selection: the evaluation is retrospective. The original `build_95k_datasets.py` needs raw sources and the author's external SentinelX labeling/rules dependency; use the supplied frozen normalized datasets for the listed audits instead. Historical raw replay, native C++ timing, and some original studies need additional omitted artifacts. No API key is needed for cached labels. Do not commit private case files or secrets.

### Build the paper

```sh
cd paper
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error Endpoint_Triage.tex
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error Endpoint_Triage.tex
```

Install a TeX distribution with IEEEtran, pgfplots, TikZ and the included document's packages. Keep `results/figures/` in the same relative position. The paper is anonymous for review. Adjust author details and page limit only after choosing the venue.

### Human studies

`studies/analyst_review/prepare_cases.py` prepares a private 120-case sample and coordinator key. Do not give the key, predictions, historical labels, or other analysts' decisions to reviewers. Two real independent raters must submit completed files before `agreement.py` can compute agreement. The single-author review is a historical pilot, not independent ground truth. Independent adjudication, a controlled SOC study, and independent rubric design remain future work. See `reproducibility/README.md` for scope and gaps.
