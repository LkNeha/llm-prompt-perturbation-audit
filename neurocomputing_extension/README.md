# Re-analysis and extension study

Code and outputs for the re-analysis and extension study reported in the journal version of
"Sensitivity Is Not Fragility: Decomposing Prompt Effects in Instruction-Tuned and Base Language Models".

## Contents

- `scripts/run_ext.py`: new inference for the Qwen2.5 family. It rebuilds the prompts from
  `../hcnlp_experiment_data/perturbation_cache` and asserts that they match the cache exactly, and it checks
  that seed 42 reproduces the original typo instructions. Options: `--quant bf16|nf4`, `--hidden`
  (per-layer cosine drift at the scoring position), `--typo_seeds 1,2,3,4`, `--cf` (content-free
  calibration probes), `--extra` (MNLI 1,500 items, ARC full test split of 1,172 items).
- `scripts/run_all.sh`: the exact run queue (one RTX 3090, 24 GB).
- `scripts/analyze_orig.py`: re-analysis of the original item-level outputs, with no new inference: Holm
  within task, Benjamini-Hochberg, Cochran's Q, TOST at ±2 pp, decision-margin AUROC, Jensen-Shannon divergence,
  prompt ensembling and a cross-fitted model-matched baseline.
- `scripts/analyze_ext.py`: analysis of the extension runs: reproduction, NF4 vs bf16, scale ladder,
  hidden-state drift, typo seeds, calibration and enlarged samples.
- `scripts/fig15.py`: layer-drift figure.
- `results_ext/<model>/<task>[_extra].jsonl`: item-level outputs, one record per item and condition, with
  fields `idx, cond, gold, pred, correct, lp, margin, ntok`, plus `cos_drift` and `cf_lp` where enabled.
- `outputs/`: tables and summaries produced by the analysis scripts.

## Reproduce

```bash
cd neurocomputing_extension
python scripts/analyze_orig.py
python scripts/analyze_ext.py
python scripts/fig15.py
```

To rerun inference, copy `hcnlp_experiment_data/` to `~/hcnlp_ext/` (the paths at the top of `run_ext.py`),
then run `bash scripts/run_all.sh`. Requirements: `torch`, `transformers`, `bitsandbytes`, `nlpaug`, `numpy`,
`pandas`, `scipy` and `scikit-learn`.

The scripts were written with AI assistance (Claude, Anthropic) from the authors' specification, as disclosed
in the paper.
