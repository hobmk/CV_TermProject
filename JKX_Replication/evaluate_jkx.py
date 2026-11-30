
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    log_loss,
    roc_auc_score,
    ndcg_score,
)

from train_jkx import (
    JKXCNN,
    load_images,
    classification_metrics,
)


# ============================================================
# 1. Configuration
# ============================================================

MODEL_DIR = Path(
    "outputs/jkx_cnn_i20_r20_monthly"
)

OUT_DIR = MODEL_DIR / "validation_evaluation"

TARGET = "Ret_month"

PERIODS_PER_YEAR = 12

EXPECTED_PARAMS = 708866

N_DECILES = 10


# ============================================================
# 2. Utility Functions
# ============================================================

def safe_ratio(a, b):

    if not np.isfinite(b) or b <= 0:
        return np.nan

    return float(a / b)


def annualized_stats(values):

    values = pd.Series(
        values, dtype=float
    ).dropna()

    mean = values.mean()
    std = values.std(ddof=1)

    annual_return = mean * PERIODS_PER_YEAR

    annual_vol = std * np.sqrt(
        PERIODS_PER_YEAR
    )

    return {
        "months": len(values),
        "monthly_mean": float(mean),
        "monthly_std": float(std),
        "annual_return": float(annual_return),
        "annual_vol": float(annual_vol),
        "sharpe": safe_ratio(
            annual_return,
            annual_vol,
        ),
    }


def rank_ic(scores, returns):

    scores = pd.Series(scores)
    returns = pd.Series(returns)

    if (
        len(scores) < 3
        or scores.nunique() < 2
        or returns.nunique() < 2
    ):
        return np.nan

    return float(
        scores.corr(
            returns,
            method="spearman",
        )
    )


def weighted_return(returns, weights):

    returns = np.asarray(
        returns, dtype=np.float64
    )

    weights = np.asarray(
        weights, dtype=np.float64
    )

    return float(
        np.dot(returns, weights)
        / weights.sum()
    )


# ============================================================
# 3. Load Validation Dataset Only
# ============================================================

def prepare_validation(batch_size, device):

    meta_path = (
        MODEL_DIR / "val_manifest.parquet"
    )

    meta = pd.read_parquet(meta_path)

    meta["Date"] = pd.to_datetime(
        meta["Date"]
    )

    meta = meta.reset_index(drop=True)

    required = {
        "Date",
        "StockID",
        "source_year",
        "source_row",
        "sample_id",
        "size_quintile",
        "MarketCap",
        "Ret_month",
        "label",
        "split",
    }

    missing = required - set(meta.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    assert meta["split"].eq("val").all()

    assert meta["Date"].dt.year.between(
        1993, 2000
    ).all()

    assert meta["Date"].max() < pd.Timestamp(
        "2000-11-01"
    )

    assert not meta.duplicated(
        ["Date", "StockID"]
    ).any()

    assert not meta["sample_id"].duplicated().any()

    returns = meta[TARGET].to_numpy(
        dtype=np.float64
    )

    assert np.isfinite(returns).all()
    assert (returns >= -1.0).all()

    expected_label = (
        returns > 0
    ).astype(np.int64)

    assert np.array_equal(
        expected_label,
        meta["label"].to_numpy(
            dtype=np.int64
        ),
    )

    meta["cap_abs"] = (
        meta["MarketCap"].abs()
    )

    assert np.isfinite(
        meta["cap_abs"]
    ).all()

    assert (meta["cap_abs"] > 0).all()

    with open(
        MODEL_DIR / "normalization.json",
        encoding="utf-8",
    ) as f:

        norm = json.load(f)

    assert norm["source"] == "training_only"
    assert norm["target"] == TARGET

    mean = float(norm["mean"])
    std = float(norm["std"])

    assert std > 0

    print("\n========== VALIDATION ==========")

    print(f"Samples: {len(meta):,}")
    print(f"Months: {meta['Date'].nunique()}")

    print(
        f"Start: {meta['Date'].min().date()}"
    )

    print(
        f"End: {meta['Date'].max().date()}"
    )

    print(
        f"True up ratio: "
        f"{expected_label.mean():.6f}"
    )

    print(
        f"Stocks/month: "
        f"{meta.groupby('Date').size().mean():.1f}"
    )

    print(f"Mean: {mean:.8f}")
    print(f"Std: {std:.8f}")

    images = load_images(meta, "VAL")

    x = torch.from_numpy(images)

    dataset = TensorDataset(x)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    return meta, loader, mean, std


# ============================================================
# 4. Checkpoint Inference
# ============================================================

def predict_checkpoint(
    seed,
    loader,
    mean,
    std,
    device,
):

    checkpoint_path = (
        MODEL_DIR
        / f"seed_{seed}"
        / "best_model.pt"
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            checkpoint_path
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["seed"] == seed

    assert checkpoint["target"] == TARGET

    assert checkpoint["params"] == (
        EXPECTED_PARAMS
    )

    assert checkpoint["split_seed"] == 42

    assert checkpoint["input_shape"] == [
        1, 64, 60
    ]

    assert np.isclose(
        checkpoint["mean"],
        mean,
        rtol=0,
        atol=1e-8,
    )

    assert np.isclose(
        checkpoint["std"],
        std,
        rtol=0,
        atol=1e-8,
    )

    model = JKXCNN().to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    probabilities = []

    start = time.perf_counter()

    with torch.inference_mode():

        for (images,) in loader:

            images = images.to(
                device,
                dtype=torch.float32,
                non_blocking=True,
            )

            images = (
                images / 255.0 - mean
            ) / std

            logits = model(images)

            prob = torch.softmax(
                logits, dim=1
            )[:, 1]

            probabilities.append(
                prob.cpu().numpy()
            )

    probabilities = np.concatenate(
        probabilities
    ).astype(np.float64)

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    print(
        f"[INFERENCE] seed={seed} "
        f"epoch={checkpoint['best_epoch']} "
        f"n={len(probabilities):,} "
        f"time={time.perf_counter()-start:.2f}s",
        flush=True,
    )

    del model

    return probabilities, checkpoint


# ============================================================
# 5. Classification Evaluation
# ============================================================

def evaluate_classification(
    meta,
    scores,
    model_name,
):

    labels = meta["label"].to_numpy(
        dtype=np.int64
    )

    result = classification_metrics(
        labels,
        scores,
    )

    result["loss"] = float(
        log_loss(
            labels,
            scores,
            labels=[0, 1],
        )
    )

    result["model"] = model_name

    return result


# ============================================================
# 6. Ranking Metrics
# ============================================================

def calculate_ndcg(scores, returns):

    n = len(returns)

    if n < 2:
        return np.nan

    if np.unique(returns).size < 2:
        return np.nan

    if np.unique(scores).size < 2:
        return np.nan

    k = max(
        1, int(np.ceil(n * 0.10))
    )

    # Non-negative relevance.
    # 0 = lowest return rank
    # 1 = highest return rank
    relevance = (
        pd.Series(returns)
        .rank(method="average")
        .to_numpy() - 1
    ) / (n - 1)

    return float(
        ndcg_score(
            relevance.reshape(1, -1),
            scores.reshape(1, -1),
            k=k,
            ignore_ties=False,
        )
    )


def evaluate_monthly_ranking(
    meta,
    scores,
    model_name,
):

    df = meta.copy()

    df["score"] = scores

    monthly_rows = []
    size_rows = []

    for date, group in df.groupby(
        "Date", sort=True
    ):

        scores_t = group["score"].to_numpy()

        returns_t = group[TARGET].to_numpy()

        labels_t = group["label"].to_numpy()

        monthly_auc = (
            roc_auc_score(
                labels_t,
                scores_t,
            )
            if np.unique(labels_t).size == 2
            else np.nan
        )

        monthly_rows.append({
            "model": model_name,
            "Date": date,
            "n": len(group),
            "rank_ic": rank_ic(
                scores_t,
                returns_t,
            ),
            "ndcg_10pct": calculate_ndcg(
                scores_t,
                returns_t,
            ),
            "monthly_auroc": monthly_auc,
            "score_mean": scores_t.mean(),
            "score_std": scores_t.std(),
        })

        # Size-group ranking diagnostics.
        for q, size_group in group.groupby(
            "size_quintile"
        ):

            size_rows.append({
                "model": model_name,
                "Date": date,
                "size_quintile": int(q),
                "n": len(size_group),
                "rank_ic": rank_ic(
                    size_group["score"],
                    size_group[TARGET],
                ),
            })

    return (
        pd.DataFrame(monthly_rows),
        pd.DataFrame(size_rows),
    )


# ============================================================
# 7. Official-Style Decile Portfolio
# ============================================================

def evaluate_portfolio(
    meta,
    scores,
    model_name,
):

    df = meta.copy()

    df["score"] = scores

    monthly_rows = []
    skipped_rows = []

    for date, group in df.groupby(
        "Date",
        sort=True,
    ):

        scores_t = group[
            "score"
        ].to_numpy()

        # Original JKX percentile boundaries.
        cuts = np.percentile(
            scores_t,
            np.arange(0, 101, 10),
        )

        if cuts[1] == cuts[-2]:

            skipped_rows.append({
                "model": model_name,
                "Date": date,
                "reason": "identical_10_90_cut",
            })

            continue

        groups = []

        for q in range(N_DECILES):

            lo = cuts[q]
            hi = cuts[q + 1]

            if q == 0:

                mask = (
                    (scores_t >= lo)
                    & (scores_t <= hi)
                )

            else:

                mask = (
                    (scores_t > lo)
                    & (scores_t <= hi)
                )

            groups.append(group.loc[mask])

        if any(len(g) == 0 for g in groups):

            skipped_rows.append({
                "model": model_name,
                "Date": date,
                "reason": "empty_decile",
            })

            continue

        assert sum(
            len(g) for g in groups
        ) == len(group)

        for weight_type in ["EW", "VW"]:

            if weight_type == "EW":

                market = float(
                    group[TARGET].mean()
                )

            else:

                market = weighted_return(
                    group[TARGET],
                    group["cap_abs"],
                )

            row = {
                "model": model_name,
                "Date": date,
                "weight": weight_type,
                "universe_n": len(group),
                "market": market,
            }

            for q, decile in enumerate(
                groups, start=1
            ):

                if weight_type == "EW":

                    ret = float(
                        decile[TARGET].mean()
                    )

                else:

                    ret = weighted_return(
                        decile[TARGET],
                        decile["cap_abs"],
                    )

                row[f"D{q}"] = ret

                row[f"N{q}"] = len(decile)

            row["bottom10"] = row["D1"]

            row["top10"] = row["D10"]

            row["top10_excess"] = (
                row["D10"] - market
            )

            row["H-L"] = (
                row["D10"] - row["D1"]
            )

            monthly_rows.append(row)

    return (
        pd.DataFrame(monthly_rows),
        pd.DataFrame(
            skipped_rows,
            columns=[
                "model",
                "Date",
                "reason",
            ],
        ),
    )


# ============================================================
# 8. Ranking Summary
# ============================================================

def summarize_ranking(monthly):

    rows = []

    for model_name, group in monthly.groupby(
        "model",
        sort=False,
    ):

        ic = group["rank_ic"].dropna()

        rows.append({
            "model": model_name,
            "months": len(group),
            "valid_ic_months": len(ic),
            "rank_ic": ic.mean(),
            "rank_ic_std": ic.std(ddof=1),
            "icir": safe_ratio(
                ic.mean(),
                ic.std(ddof=1),
            ),
            "positive_ic_ratio": (
                (ic > 0).mean()
                if len(ic)
                else np.nan
            ),
            "ndcg_10pct": (
                group["ndcg_10pct"].mean()
            ),
            "monthly_auroc": (
                group["monthly_auroc"].mean()
            ),
            "monthly_score_std": (
                group["score_std"].mean()
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# 9. Portfolio Summary
# ============================================================

def summarize_portfolio(monthly):

    summary_rows = []
    decile_rows = []

    return_columns = [
        f"D{i}" for i in range(1, 11)
    ] + [
        "market",
        "top10_excess",
        "H-L",
    ]

    for (
        model_name,
        weight,
    ), group in monthly.groupby(
        ["model", "weight"],
        sort=False,
    ):

        row = {
            "model": model_name,
            "weight": weight,
            "months": len(group),
            "top10_monthly": (
                group["D10"].mean()
            ),
            "bottom10_monthly": (
                group["D1"].mean()
            ),
            "market_monthly": (
                group["market"].mean()
            ),
            "top10_excess_monthly": (
                group["top10_excess"].mean()
            ),
            "hl_monthly": (
                group["H-L"].mean()
            ),
        }

        for prefix, column in [
            ("hl", "H-L"),
            ("top10", "D10"),
            ("market", "market"),
        ]:

            stats = annualized_stats(
                group[column]
            )

            row[f"{prefix}_annual_return"] = (
                stats["annual_return"]
            )

            row[f"{prefix}_annual_vol"] = (
                stats["annual_vol"]
            )

            row[f"{prefix}_sharpe"] = (
                stats["sharpe"]
            )

        summary_rows.append(row)

        for column in return_columns:

            decile_rows.append({
                "model": model_name,
                "weight": weight,
                "portfolio": column,
                **annualized_stats(
                    group[column]
                ),
            })

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(decile_rows),
    )


# ============================================================
# 10. Size Quintile Summary
# ============================================================

def summarize_size(size_monthly):

    return (
        size_monthly.groupby(
            ["model", "size_quintile"],
            sort=False,
        )
        .agg(
            months=("Date", "nunique"),
            mean_stocks=("n", "mean"),
            rank_ic=("rank_ic", "mean"),
            rank_ic_std=("rank_ic", "std"),
        )
        .reset_index()
    )


# ============================================================
# 11. Main
# ============================================================

def main(args):

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("\n========== ENVIRONMENT ==========")

    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {device}")

    if device.type == "cuda":

        print(
            f"GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

        torch.backends.cuda.matmul.allow_tf32 = (
            False
        )

        torch.backends.cudnn.allow_tf32 = (
            False
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    meta, loader, mean, std = (
        prepare_validation(
            args.batch_size,
            device,
        )
    )

    # --------------------------------------------------------
    # Individual predictions
    # --------------------------------------------------------

    predictions = {}

    classification_rows = []

    for seed in args.seeds:

        prob, checkpoint = predict_checkpoint(
            seed,
            loader,
            mean,
            std,
            device,
        )

        assert len(prob) == len(meta)

        model_name = f"JKX_seed{seed}"

        predictions[model_name] = prob

        result = evaluate_classification(
            meta,
            prob,
            model_name,
        )

        # Verify inference against saved validation results.
        saved = checkpoint["val_metrics"]

        for metric in [
            "accuracy",
            "auroc",
            "macro_f1",
            "mcc",
            "loss",
        ]:

            delta = abs(
                result[metric]
                - float(saved[metric])
            )

            if delta > 0.0002:

                raise RuntimeError(
                    f"{model_name}: "
                    f"{metric} mismatch "
                    f"saved={saved[metric]:.8f} "
                    f"current={result[metric]:.8f}"
                )

        print(
            f"[PASS] {model_name} "
            f"checkpoint reproduction"
        )

        classification_rows.append(result)

    # --------------------------------------------------------
    # Ensemble: mean of softmax probabilities
    # --------------------------------------------------------

    ensemble = np.stack(
        list(predictions.values()),
        axis=0,
    ).mean(axis=0)

    predictions["JKX_ensemble"] = ensemble

    classification_rows.append(
        evaluate_classification(
            meta,
            ensemble,
            "JKX_ensemble",
        )
    )

    # Constant 0.5 prediction baseline.
    classification_rows.append(
        evaluate_classification(
            meta,
            np.full(len(meta), 0.5),
            "Constant_0.5",
        )
    )

    classification_df = pd.DataFrame(
        classification_rows
    )

    # --------------------------------------------------------
    # Ranking and portfolio evaluation
    # --------------------------------------------------------

    monthly_results = []
    portfolio_results = []
    size_results = []
    skipped_results = []

    for model_name, scores in (
        predictions.items()
    ):

        print(
            f"\n[EVALUATE] {model_name}",
            flush=True,
        )

        monthly, size = (
            evaluate_monthly_ranking(
                meta,
                scores,
                model_name,
            )
        )

        portfolio, skipped = (
            evaluate_portfolio(
                meta,
                scores,
                model_name,
            )
        )

        monthly_results.append(monthly)
        size_results.append(size)
        portfolio_results.append(portfolio)
        skipped_results.append(skipped)

    monthly_df = pd.concat(
        monthly_results,
        ignore_index=True,
    )

    portfolio_df = pd.concat(
        portfolio_results,
        ignore_index=True,
    )

    size_df = pd.concat(
        size_results,
        ignore_index=True,
    )

    skipped_df = pd.concat(
        skipped_results,
        ignore_index=True,
    )

    ranking_summary = summarize_ranking(
        monthly_df
    )

    portfolio_summary, decile_summary = (
        summarize_portfolio(portfolio_df)
    )

    size_summary = summarize_size(
        size_df
    )

    # --------------------------------------------------------
    # Save predictions and metrics
    # --------------------------------------------------------

    prediction_df = meta[[
        "sample_id",
        "Date",
        "StockID",
        "size_quintile",
        "cap_abs",
        "Ret_month",
        "label",
    ]].copy()

    for model_name, scores in (
        predictions.items()
    ):

        prediction_df[model_name] = scores

    prediction_df.to_parquet(
        OUT_DIR / "predictions.parquet",
        index=False,
    )

    tables = {
        "classification_summary": (
            classification_df
        ),
        "ranking_summary": ranking_summary,
        "portfolio_summary": portfolio_summary,
        "decile_summary": decile_summary,
        "monthly_ranking": monthly_df,
        "monthly_portfolio": portfolio_df,
        "size_quintile_summary": size_summary,
        "size_quintile_monthly": size_df,
        "skipped_months": skipped_df,
    }

    for name, table in tables.items():

        table.to_csv(
            OUT_DIR / f"{name}.csv",
            index=False,
        )

    # --------------------------------------------------------
    # Print classification results
    # --------------------------------------------------------

    fmt = lambda x: f"{x:.6f}"

    print(
        "\n========== CLASSIFICATION =========="
    )

    class_columns = [
        "model",
        "loss",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "auroc",
        "mcc",
        "pred_up_ratio",
        "std_prob",
    ]

    print(
        classification_df[
            class_columns
        ].to_string(
            index=False,
            float_format=fmt,
        )
    )

    # --------------------------------------------------------
    # Print ranking results
    # --------------------------------------------------------

    print("\n========== RANKING ==========")

    print(
        ranking_summary.to_string(
            index=False,
            float_format=fmt,
        )
    )

    # --------------------------------------------------------
    # Print portfolio results
    # --------------------------------------------------------

    print("\n========== PORTFOLIO ==========")

    portfolio_columns = [
        "model",
        "weight",
        "months",
        "top10_monthly",
        "bottom10_monthly",
        "market_monthly",
        "top10_excess_monthly",
        "hl_monthly",
        "hl_annual_return",
        "hl_sharpe",
    ]

    print(
        portfolio_summary[
            portfolio_columns
        ].to_string(
            index=False,
            float_format=fmt,
        )
    )

    # --------------------------------------------------------
    # Ensemble decile performance
    # --------------------------------------------------------

    print(
        "\n========== ENSEMBLE DECILES =========="
    )

    ensemble_deciles = decile_summary.loc[
        decile_summary["model"]
        == "JKX_ensemble",
        [
            "weight",
            "portfolio",
            "monthly_mean",
            "annual_return",
            "annual_vol",
            "sharpe",
        ],
    ]

    print(
        ensemble_deciles.to_string(
            index=False,
            float_format=fmt,
        )
    )

    # --------------------------------------------------------
    # Size quintile results
    # --------------------------------------------------------

    print(
        "\n========== ENSEMBLE SIZE GROUPS =========="
    )

    print(
        size_summary.loc[
            size_summary["model"]
            == "JKX_ensemble"
        ].to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        f"\nSkipped portfolio months: "
        f"{len(skipped_df)}"
    )

    print(
        "[NOTE] Validation diagnostic only."
    )

    print(
        "[NOTE] Returns are decimal values."
    )

    print(
        "[NOTE] Gross returns, no transaction costs."
    )

    print(
        "[HOLDOUT] Test images not accessed."
    )

    print(
        f"[SAVED] {OUT_DIR.resolve()}"
    )


# ============================================================
# 12. Arguments
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44, 45, 46],
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    args = parser.parse_args()

    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate seeds")

    main(args)
