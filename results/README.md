# Archived aggregate experiment results

These tables are unchanged copies of aggregate CSV/JSON files in the final research archive, renamed to disambiguate repeated basenames. No new training or testing was run.

| File | Scope |
|---|---|
| `final_benchmark.csv` | 36 rows: 19 random and 17 chronological test candidates; classification, ranking, and portfolio metrics |
| `final_statistical_tests.csv` | Paired monthly IC comparisons (HAC and circular block bootstrap) |
| `test_universe_audit.csv` | Monthly eligible, observed and missing outcome counts |
| `random_validation.csv`, `chronological_validation.csv` | 19 and 17 development benchmark rows |
| `vit_screening.csv`, `vit_confirmation.csv`, `vit_best_configs.json` | T0–T3 validation screening and five-seed confirmation |
| `dact_v1_validation.csv`, `dact_v1_paired_ic.csv` | Early DACT components used in the final ablation |
| `ensemble_exploration_validation.csv`, `validation_spearman_matrix.csv` | Exploratory 57-candidate ensemble comparison and score correlation |
| `random_attention_mean.csv`, `chronological_attention_mean.csv` | Mean temporal attention across eligible images and seeds |

## Identifiers

`temporal` denotes chronological development; both splits share the same test period. `JKX` = original CNN; `JKXTuned` = matched-training CNN; `Vanilla` = Standard ViT; `DayViT` = Day-aligned ViT; `DACT` = mean pooling; `DACTMLP` = token-wise MLP; `DACTResidual` = logit skip; `DACTFlat` = flatten; `DACTAttnPool` = proposed model; `DualBranch` and `DualBranchAux` = CNN–ViT fusion and auxiliary-loss variant. `Baseline3` and `Core4` are Ensemble-3 and Ensemble-4; `__PROB` and `__RANK` are P and R averaging. Some validation files use training-script-specific names.

`EW_hl_annual_return` and `VW_hl_annual_return` are annualized arithmetic spreads, stored as decimal fractions. Sharpe ratios are gross and omit separate risk-free adjustment. The full report documents the limitations, missing outcome treatment and inference protocol. Stock-level data and checkpoints are intentionally not included.
