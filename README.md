# DACT: Day-Aligned Convolutional Transformer for Image-Based Stock Return Prediction

**Hobeom Kim · FDS Lab**  
Computer Vision Term Project

[Final report (PDF)](docs/DACT_Final_Report.pdf) · [Full benchmark (CSV)](results/final_benchmark.csv) · [Statistical tests](results/final_statistical_tests.csv)

## Overview

Financial chart images have a fixed, ordered trading-day axis. DACT extends the image-based stock prediction framework of Jiang, Kelly, and Xiu (JKX, 2023) by combining convolutional features with day-aligned temporal self-attention. The proposed DACT-AttnPool learns an input-dependent temporal readout while keeping the parameter count comparable to the original JKX CNN.

- **Contextual day tokens:** a width-preserving CNN extracts local features; three horizontal columns form each trading-day token.
- **Temporal interaction:** two Transformer encoder layers model relations among the 20 historical tokens.
- **Adaptive temporal attention pooling:** one shared linear score per token and a temporal softmax aggregate the contextual features with only 65 additional nominal parameters over mean pooling.

## Architecture

![DACT-AttnPool architecture](figures/fig1_dact_architecture.png)

The input is a grayscale 20-day chart (1 × 64 × 60). Three JKX CNN blocks produce a 256 × 3 × 60 feature map. A 1 × 1 projection reduces it to 32 × 3 × 60, then day-aligned grouping and a shared linear projection create 20 tokens of dimension 64. Two pre-normalized Transformer layers, final normalization, adaptive pooling, and a binary classifier produce the upward-return score. Unlike direct Day-aligned ViT, the tokens contain CNN-derived neighboring context rather than only raw pixel strips.

## Data and experimental protocol

We use the released JKX monthly I20 chart images and `Ret_month` labels (I20/R20 setting). The development sample contains up to 400 stocks per market-cap quintile each month, or 2,000 candidates before filtering invalid targets. The future test universe is not subsampled.

| Development split | Train | Validation | Validation months |
|---|---:|---:|---:|
| Random (JKX-compatible, 70/30) | 130,554 | 55,953 | 94 |
| Chronological (time-ordered) | 141,031 | 43,504 | 22 |

Random development spans January 1993–October 2000. Chronological training ends November 1998, December 1998 is purged, and validation covers January 1999–October 2000. Both models are evaluated on the same future calendar: 227 months (January 2001–November 2019), 1,387,781 observed outcomes from 1,403,975 eligible images across 228 months. December 2019 has no valid outcomes. The two development splits differ in sample size and composition; their comparison does not isolate the effect of the splitting rule.

The classifier uses cross entropy with label `Ret_month > 0`. The primary metric is mean monthly cross-sectional Spearman rank IC; additional metrics include NDCG@10%, ICIR, AUROC, and gross equal-/value-weighted high-minus-low portfolios. Five seeds (42–46) are averaged at inference. Parameter counts in the table are per seed; total five-seed parameters are five times those counts.

## Results

DACT-AttnPool records the highest observed chronological test IC among 17 candidates (0.057784), a 50.9% improvement over JKX CNN with 0.44% more parameters. The prespecified random-split JKX comparison improves by 19.2% (Newey–West p = 0.000413); several alternatives remain stronger under that split.

| Model | Params per seed | Random IC | Chron. IC | Random NDCG@10% | Chron. NDCG@10% |
|---|---:|---:|---:|---:|---:|
| JKX CNN | 708,866 | 0.038914 | 0.038294 | 0.5413 | 0.5392 |
| JKX CNN (matched training) | 708,866 | 0.030575 | 0.040060 | 0.5368 | 0.5418 |
| Standard ViT | 710,786 | 0.039862 | 0.029337 | 0.5404 | 0.5294 |
| Day-aligned ViT | 721,538 | 0.050861 | 0.051185 | 0.5406 | 0.5405 |
| DACT (token MLP) | 711,778 | 0.042099 | — | 0.5387 | — |
| DACT (mean) | 711,906 | 0.045198 | 0.055850 | 0.5449 | 0.5481 |
| DACT (logit skip) | 804,068 | 0.033248 | — | 0.5376 | — |
| DACT (flatten) | 714,338 | 0.038438 | 0.037769 | 0.5404 | 0.5396 |
| CNN–ViT fusion | 1,558,414 | 0.047139 | 0.048756 | 0.5418 | 0.5443 |
| CNN–ViT fusion + aux. | 1,558,414 | 0.046321 | 0.048657 | 0.5412 | 0.5442 |
| CNN + ViT (P) | 1,419,652 | 0.044917 | 0.040461 | 0.5427 | 0.5393 |
| CNN + ViT (R) | 1,419,652 | 0.045716 | 0.040056 | 0.5427 | 0.5370 |
| CNN + DayViT (P) | 1,430,404 | 0.050604 | 0.049648 | 0.5446 | 0.5432 |
| CNN + DayViT (R) | 1,430,404 | 0.051971 | 0.051979 | 0.5449 | 0.5437 |
| Ensemble-3 (P) | 2,141,190 | 0.052185 | 0.049460 | 0.5448 | 0.5423 |
| Ensemble-3 (R) | 2,141,190 | 0.052515 | 0.048335 | 0.5446 | 0.5402 |
| Ensemble-4 (P) | 2,853,096 | 0.054048 | 0.055574 | 0.5467 | 0.5462 |
| Ensemble-4 (R) | 2,853,096 | **0.054324** | 0.054766 | 0.5458 | 0.5438 |
| **DACT-AttnPool (ours)** | 711,971 | 0.046384 | **0.057784** | 0.5455 | **0.5486** |

P = probability averaging; R = monthly percentile-rank averaging. Ensemble-3 combines JKX CNN, Standard ViT, and Day-aligned ViT; Ensemble-4 adds mean-pooled DACT. Dashes denote untested variants. The matched-training JKX is called `JKX CNN (tuned)` in the report; it reuses the ViT-selected configuration and is not independently optimized.

![Full test rank IC comparison](figures/fig2_rank_ic.png)

### Ablation and statistical evidence

Replacing token-wise MLP with self-attention improves random validation/test IC from 0.06804/0.04210 to 0.08176/0.04520. Attention pooling improves mean IC over mean pooling in all four validation/test settings. Its random-test HAC p-value is 0.050722 (borderline); the chronological comparison has positive HAC and bootstrap intervals. The primary random-split JKX comparison is significant. Other comparisons are exploratory, unadjusted, and conditional on the trained ensembles. See the [full report](docs/DACT_Final_Report.pdf), [validation results](results/random_validation.csv), and [paired tests](results/final_statistical_tests.csv).

### Economic performance and further analysis

![Cumulative equal-weighted H–L returns](figures/fig3_cumulative_hl_EW.png)

The chronological annualized arithmetic EW H–L mean is 18.28% (JKX: 11.62%). The plotted cumulative H–L is additive, not compounded wealth. Trading costs are omitted and risk-adjusted gains are mixed. These are research results, not investment recommendations.

![Market-cap quintiles and temporal pooling](figures/fig4_size_attention.png)

Chronological IC declines toward larger firms. The mean last-token pooling weight is approximately 8.5% / 8.7% (random / chronological), versus 5% under uniform pooling. The weights are descriptive, not causal importance.

## Repository structure

```text
CV_TermProject/
├── JKX_Replication/           # Original final research scripts
│   ├── build_jkx2000.py
│   ├── train_jkx.py
│   ├── evaluate_jkx.py
│   ├── train_vit_benchmark.py
│   ├── tune_vit.py
│   ├── train_dact.py
│   ├── analyze_complementarity.py
│   ├── train_dact_v2.py
│   ├── evaluate_final_test.py
│   ├── final_test_postprocess.py
│   └── regenerate_cvpr_figures.py
├── results/                   # Original aggregate results (no stock-level data)
├── figures/                   # Publication figures (PDF and PNG)
├── docs/                      # Final report
└── requirements.txt
```

## Installation

Python 3.11 and a CUDA-capable PyTorch environment are recommended. Install the PyTorch build appropriate for your hardware; final test inference explicitly requires CUDA. Example for CUDA 12.6:

```bash
conda create -n cv_termproject python=3.11 -y
conda activate cv_termproject
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

The requirements file lists direct scientific dependencies, not a verified exact environment lock. Training uses Adam, batch size 128, at most 50 epochs, and minimum validation cross-entropy checkpoint selection. Original JKX uses LR 1e-5, patience 2, head dropout 0.5. The selected T3 configuration uses LR 1e-4, patience 10, head dropout 0.1.

## Reproduction

Obtain the original yearly data files from the JKX replication materials for 1993–2019. The code expects the unmodified image/label pairs in `JKX_Replication/data/raw/monthly_20d/`:

```text
20d_month_has_vb_[20]_ma_{year}_images.dat
20d_month_has_vb_[20]_ma_{year}_labels_w_delay.feather
```

All commands below run from `JKX_Replication/` because the scripts use paths relative to the working directory. Run in order on a fresh output directory:

```bash
cd JKX_Replication
python build_jkx2000.py
python train_jkx.py --seeds 42 43 44 45 46
python evaluate_jkx.py --seeds 42 43 44 45 46
python train_vit_benchmark.py --seeds 42 43 44 45 46
python tune_vit.py --stage all
python train_dact.py
python analyze_complementarity.py
python train_dact_v2.py --split random
python train_dact_v2.py --split temporal
python evaluate_final_test.py --verify-only
python evaluate_final_test.py --split both
python final_test_postprocess.py
python regenerate_cvpr_figures.py
```

T0 screening reuses the original ViT benchmark. The final evaluation preflight verifies all 100 checkpoints from both splits. No test-time training or model selection is performed. `train_dact.py` and `evaluate_jkx.py` provide shared classes and functions required by later scripts; they are not obsolete code. Outputs are generated locally under `outputs/` and `cvpr_regenerated_figures/` within `JKX_Replication/`. Raw data, checkpoints, per-stock predictions, and intermediate output directories are intentionally excluded. The command order was checked against the source; full training has not been rerun as part of repository cleanup.

## Result files

See [results/README.md](results/README.md) for the mapping between raw experiment identifiers and report labels, and for the distinction between validation and final test outputs. The published figures and archived aggregate tables originate from the completed experiments, not a new run.

## Reference

J. Jiang, B. Kelly, and D. Xiu. [(Re-)Imag(in)ing Price Trends](https://doi.org/10.1111/jofi.13268). *Journal of Finance*, 78(6), 3193–3249, 2023.

This project is a restricted-data replication and architecture extension, not an exact reproduction of the original full-data study. Consult the original data provider's access and redistribution conditions.
