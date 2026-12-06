# Evidence, reproducibility and remaining work

## What was verified during this revision

- Python source syntax checks passed. All three active Go packages compiled with Go 1.23.2 (the package build check is not a claim of full unit-test coverage).
- `runtime_smoke.py` passed: 128 synthetic vectors for each of the three archived 660-tree models, 0 label mismatches against independent Python traversal, identical contrast deltas to numeric tolerance, maximum contrastive completeness residual 1.24345e-14 across all three. No invalid MITRE hints. Six normalized-extractor fixtures passed. Invalid vector dimension was rejected.
- Two new 36-tree synthetic XGBoost models (hard and soft objectives) each tested on 240 finite inputs: 0 native decision mismatches; probability error <1.4e-7 and approximate contrastive-attribution error <3.7e-7. These are implementation checks, not real-world model performance. The synthetic models were temporary and are not presented as new research models.
- Three frozen model SHA-256 hashes were preserved. The canonical soft artifact hash agrees with the supplied author-review summary. The exporter for NEW runs now uses native class intercepts, explicit yes/no child IDs and float32 split semantics; old artifacts retain their historical float64 comparison semantics. Go now computes the explicit contrast residual and emits a technique hint only for active positive contributors.
- Stage 1 and Stage 2 outputs were isolated from archived models and results. Stage 2 is explicitly a fresh T=1.0 training run. Historical extractor source and the legacy uniform-weight benchmark are archived rather than mixed with the active implementation.
- IEEE manuscript compiled successfully; the scaling image is included. Updated the manuscript's artifact paths, clarified the classwise versus contrastive error bound, and corrected selected bibliographic metadata.

## Historical versus new evidence

`results/historical/seed42_temperature_1_2_summary.json` reports an older T=1.2 run; it is not the canonical T=1.0 five-seed mean. `results/historical/followup/` contains recovered historical summaries (direct rubric comparison, feature discrepancies, ranking, operator evidence, native traversal and author review). The manuscript's historical 49,009-event normalized parity result is not newly reproduced by the synthetic extractor tests. Original per-seed logs for all historical 5/15-seed aggregates and some raw replay/third-source artifacts are not in this distribution. `archive/historical_study_scripts/` preserves historical source and notes as supplied, including original path references; it is not a fully standalone historical environment.

`results/validation/runtime_smoke.json` is new, generated during this revision. Re-running `runtime_smoke.py` produces a separate file in `reruns/`. Do not compare timing on this Linux environment to the paper's historical Windows measurements as if it were the same benchmark. Native XGBoost parity on the original frozen booster is not established by fresh synthetic exports; missing-value routing for the historical exporter is outside the supported finite-vector contract.

## Remaining limitations / future work

1. Install a compatible Parquet engine and rerun the corpus-level and 15-seed experiments. Parquet support was unavailable in the revision environment; installing pyarrow failed. Only synthetic training, Go execution, syntax checks and PDF compilation were executed here. There is no newly generated real-corpus seed result.
2. Recover original per-seed logs, raw telemetry, native C++ and replay inputs, and complete the remaining ablations. Public corpus download/weak labeling needs the original rule configuration and external SentinelX dependency. New reruns must not replace or be described as the original historical experiments.
3. Independently label an unseen, leakage-screened corpus; conduct multi-analyst adjudication, independent human-rubric comparison, and a controlled SOC usability study. The supplied author pilot used one author and 98/120 scorable cases. No independent analyst labels or SOC measurements are supplied. The raw review records/coordinator keys are not distributed.
4. Evaluate native missing-value routing, raw-event feature extraction with independent sources, live SIEM transport and adaptive adversarial robustness. The current event representation and inherited Saabas split-order bias limit interpretation.
5. Bibliography checks covered the targeted related-work references and corrected known metadata errors; every reference and every comparative claim has not received a full paper-by-paper verification. Review the selected venue's formatting, artifact and ethics requirements before submission.

## How to audit the package

Run `python reproducibility/verify_manifest.py` from any directory. This checks the SHA-256 hash of every listed file; the manifest excludes itself and future `reruns/` and private outputs. The historical SHA-256 file names the original project paths, not the reorganized paths. See `reference_audit.md` for the selected sources checked.
