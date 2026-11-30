
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import train_vit_benchmark as b


# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(
    "outputs/vit_benchmark_i20_r20_monthly"
)

JKX_DIR = Path(
    "outputs/jkx_cnn_i20_r20_monthly"
)

TUNING_DIR = Path(
    "outputs/vit_tuning_i20_r20_monthly"
)

MODELS = [
    "vanilla_vit",
    "day_aligned_vit",
]

FINAL_SEEDS = [42, 43, 44, 45, 46]

SCREEN_SEED = 42

TRIALS = {
    "T0": {
        "lr": 1e-5,
        "patience": 2,
        "head_dropout": 0.5,
    },
    "T1": {
        "lr": 1e-5,
        "patience": 10,
        "head_dropout": 0.5,
    },
    "T2": {
        "lr": 1e-4,
        "patience": 10,
        "head_dropout": 0.5,
    },
    "T3": {
        "lr": 1e-4,
        "patience": 10,
        "head_dropout": 0.1,
    },
}

MAX_EPOCHS = 50
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256


# ============================================================
# 2. Utility
# ============================================================

def save_json(obj, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            obj,
            f,
            indent=2,
        )


def load_json(path):

    with open(
        path,
        encoding="utf-8",
    ) as f:

        return json.load(f)


def make_args(trial, seeds):

    config = TRIALS[trial]

    return argparse.Namespace(
        seeds=list(seeds),
        lr=config["lr"],
        patience=config["patience"],
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        eval_batch_size=EVAL_BATCH_SIZE,
        eval_only=False,
    )


def configure_trial(
    trial,
    model_name,
    data,
    seeds,
):

    # Reuse existing architecture with modified head dropout.
    b.HEAD_DROPOUT = TRIALS[trial][
        "head_dropout"
    ]

    # Keep original benchmark outputs unchanged.
    if trial == "T0":

        b.OUT_DIR = BASE_DIR

    else:

        b.OUT_DIR = TUNING_DIR / trial

    args = make_args(
        trial,
        seeds,
    )

    model_dir = b.check_config(
        model_name,
        data,
        args,
    )

    return model_dir, args


# ============================================================
# 3. Metric Extraction
# ============================================================

def build_result(
    model_name,
    trial,
    best_epoch,
    classification,
    ranking,
    portfolio,
    runtime,
):

    ew = portfolio.loc[
        portfolio["weight"] == "EW"
    ]

    vw = portfolio.loc[
        portfolio["weight"] == "VW"
    ]

    ew = (
        ew.iloc[0]
        if len(ew)
        else {}
    )

    vw = (
        vw.iloc[0]
        if len(vw)
        else {}
    )

    return {
        "model": model_name,
        "trial": trial,

        "lr": TRIALS[trial]["lr"],
        "patience": TRIALS[trial]["patience"],

        "head_dropout": TRIALS[trial][
            "head_dropout"
        ],

        "best_epoch": int(best_epoch),

        "loss": float(
            classification["loss"]
        ),

        "accuracy": float(
            classification["accuracy"]
        ),

        "macro_f1": float(
            classification["macro_f1"]
        ),

        "auroc": float(
            classification["auroc"]
        ),

        "mcc": float(
            classification["mcc"]
        ),

        "pred_up_ratio": float(
            classification["pred_up_ratio"]
        ),

        "std_prob": float(
            classification["std_prob"]
        ),

        "rank_ic": float(
            ranking["rank_ic"]
        ),

        "icir": float(
            ranking["icir"]
        ),

        "positive_ic_ratio": float(
            ranking["positive_ic_ratio"]
        ),

        "ndcg_10pct": float(
            ranking["ndcg_10pct"]
        ),

        "valid_ic_months": int(
            ranking["valid_ic_months"]
        ),

        "EW_top10_excess": float(
            ew.get(
                "top10_excess_monthly",
                np.nan,
            )
        ),

        "EW_hl_monthly": float(
            ew.get(
                "hl_monthly",
                np.nan,
            )
        ),

        "EW_hl_sharpe": float(
            ew.get(
                "hl_sharpe",
                np.nan,
            )
        ),

        "VW_top10_excess": float(
            vw.get(
                "top10_excess_monthly",
                np.nan,
            )
        ),

        "VW_hl_monthly": float(
            vw.get(
                "hl_monthly",
                np.nan,
            )
        ),

        "VW_hl_sharpe": float(
            vw.get(
                "hl_sharpe",
                np.nan,
            )
        ),

        "total_seconds": float(runtime),
    }


# ============================================================
# 4. Read Original T0 Result
# ============================================================

def read_original_result(
    model_name,
    data,
):

    model_dir = BASE_DIR / model_name

    eval_dir = (
        model_dir
        / "validation_evaluation"
    )

    eval_config = load_json(
        eval_dir / "evaluation_config.json"
    )

    assert (
        eval_config["val_hash"]
        == data["val_hash"]
    )

    assert sorted(
        eval_config["seeds"]
    ) == FINAL_SEEDS

    original_config = load_json(
        model_dir / "config.json"
    )

    assert (
        original_config["train_hash"]
        == data["train_hash"]
    )

    assert original_config["lr"] == 1e-5
    assert original_config["patience"] == 2
    assert original_config["head_dropout"] == 0.5

    name = (
        f"{model_name}_seed{SCREEN_SEED}"
    )

    class_df = pd.read_csv(
        eval_dir / "classification_summary.csv"
    )

    ranking_df = pd.read_csv(
        eval_dir / "ranking_summary.csv"
    )

    portfolio_df = pd.read_csv(
        eval_dir / "portfolio_summary.csv"
    )

    classification = class_df.loc[
        class_df["model"] == name
    ].iloc[0]

    ranking = ranking_df.loc[
        ranking_df["model"] == name
    ].iloc[0]

    portfolio = portfolio_df.loc[
        portfolio_df["model"] == name
    ]

    seed_result = load_json(
        model_dir
        / f"seed_{SCREEN_SEED}"
        / "result.json"
    )

    return build_result(
        model_name=model_name,
        trial="T0",
        best_epoch=seed_result[
            "best_epoch"
        ],
        classification=classification,
        ranking=ranking,
        portfolio=portfolio,
        runtime=seed_result[
            "total_seconds"
        ],
    )


# ============================================================
# 5. Screening Evaluation
# ============================================================

def evaluate_screening(
    model_name,
    trial,
    model_dir,
    data,
    args,
    device,
    train_result,
):

    screen_dir = (
        model_dir
        / "screening_evaluation"
    )

    screen_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    meta = data["val_meta"].copy()

    meta["cap_abs"] = (
        meta["MarketCap"].abs()
    )

    loader = b.make_loader(
        data["val_images"],
        meta,
        args.eval_batch_size,
        False,
        SCREEN_SEED,
    )

    scores = b.predict_seed(
        model_name,
        SCREEN_SEED,
        data,
        model_dir,
        loader,
        device,
    )

    name = (
        f"{model_name}_{trial}"
    )

    classification = (
        b.evaluate_classification(
            meta,
            scores,
            name,
        )
    )

    monthly, size = (
        b.evaluate_monthly_ranking(
            meta,
            scores,
            name,
        )
    )

    portfolio, skipped = (
        b.evaluate_portfolio(
            meta,
            scores,
            name,
        )
    )

    ranking_summary = (
        b.summarize_ranking(monthly)
    )

    size_summary = b.summarize_size(
        size
    )

    if portfolio.empty:

        portfolio_summary = pd.DataFrame(
            columns=["weight"]
        )

        decile_summary = pd.DataFrame()

    else:

        portfolio_summary, decile_summary = (
            b.summarize_portfolio(
                portfolio
            )
        )

    predictions = meta[[
        "sample_id",
        "Date",
        "StockID",
        "size_quintile",
        "cap_abs",
        "Ret_month",
        "label",
    ]].copy()

    predictions["score"] = scores

    predictions.to_parquet(
        screen_dir / "predictions.parquet",
        index=False,
    )

    tables = {
        "classification_summary": pd.DataFrame(
            [classification]
        ),
        "ranking_summary": ranking_summary,
        "portfolio_summary": portfolio_summary,
        "decile_summary": decile_summary,
        "monthly_ranking": monthly,
        "monthly_portfolio": portfolio,
        "size_quintile_summary": size_summary,
        "skipped_months": skipped,
    }

    for filename, table in tables.items():

        table.to_csv(
            screen_dir / f"{filename}.csv",
            index=False,
        )

    result = build_result(
        model_name=model_name,
        trial=trial,
        best_epoch=train_result[
            "best_epoch"
        ],
        classification=classification,
        ranking=ranking_summary.iloc[0],
        portfolio=portfolio_summary,
        runtime=train_result[
            "total_seconds"
        ],
    )

    pd.DataFrame([result]).to_csv(
        screen_dir / "screening_result.csv",
        index=False,
    )

    print("\n========== TRIAL RESULT ==========")

    print(
        pd.DataFrame([result]).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    return result


# ============================================================
# 6. Run One Trial
# ============================================================

def run_trial(
    model_name,
    trial,
    data,
    device,
):

    print("\n" + "=" * 70)

    print(
        f"[TRIAL] model={model_name} "
        f"trial={trial}"
    )

    print(json.dumps(
        TRIALS[trial],
        indent=2,
    ))

    print("=" * 70)

    if trial == "T0":

        print(
            "[REUSE] Original benchmark"
        )

        return read_original_result(
            model_name,
            data,
        )

    model_dir, args = configure_trial(
        trial,
        model_name,
        data,
        [SCREEN_SEED],
    )

    train_result = b.train_seed(
        model_name,
        SCREEN_SEED,
        data,
        model_dir,
        args,
        device,
    )

    return evaluate_screening(
        model_name,
        trial,
        model_dir,
        data,
        args,
        device,
        train_result,
    )


# ============================================================
# 7. Screening Stage
# ============================================================

def run_screening(
    data,
    device,
):

    rows = []

    for model_name in MODELS:

        for trial in TRIALS:

            result = run_trial(
                model_name,
                trial,
                data,
                device,
            )

            rows.append(result)

            # Save immediately after each trial.
            pd.DataFrame(rows).to_csv(
                TUNING_DIR / "screening_results.csv",
                index=False,
            )

    results = pd.DataFrame(rows)

    expected_months = (
        data["val_meta"]["Date"].nunique()
    )

    # Require complete monthly IC coverage.
    eligible = results.loc[
        results["valid_ic_months"].eq(
            expected_months
        )
        & np.isfinite(
            results["rank_ic"]
        )
        & np.isfinite(
            results["loss"]
        )
    ].copy()

    selected = {}

    for model_name in MODELS:

        candidates = eligible.loc[
            eligible["model"] == model_name
        ].copy()

        if candidates.empty:

            raise RuntimeError(
                f"No valid trials: {model_name}"
            )

        # Primary: highest Rank IC
        # Tie-break: lowest Validation Loss
        # Final tie-break: trial ID
        candidates = candidates.sort_values(
            ["rank_ic", "loss", "trial"],
            ascending=[False, True, True],
        )

        best = candidates.iloc[0]

        selected[model_name] = best[
            "trial"
        ]

    selection = {
        "criterion": "max_monthly_rank_ic",
        "tie_break": "min_validation_loss",
        "screen_seed": SCREEN_SEED,
        "expected_months": int(
            expected_months
        ),
        "train_hash": data["train_hash"],
        "val_hash": data["val_hash"],
        "selected": selected,
    }

    save_json(
        selection,
        TUNING_DIR / "best_configs.json",
    )

    print_screening_results(
        results,
        selected,
    )

    return selected


# ============================================================
# 8. Print Screening Results
# ============================================================

def print_screening_results(
    results,
    selected,
):

    fmt = lambda x: f"{x:.6f}"

    print(
        "\n========== SCREENING CLASSIFICATION =========="
    )

    print(
        results[[
            "model",
            "trial",
            "best_epoch",
            "loss",
            "accuracy",
            "macro_f1",
            "auroc",
            "mcc",
            "std_prob",
        ]].to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        "\n========== SCREENING RANKING =========="
    )

    print(
        results[[
            "model",
            "trial",
            "rank_ic",
            "icir",
            "positive_ic_ratio",
            "ndcg_10pct",
            "valid_ic_months",
        ]].to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        "\n========== SCREENING PORTFOLIO =========="
    )

    print(
        results[[
            "model",
            "trial",
            "EW_top10_excess",
            "EW_hl_monthly",
            "EW_hl_sharpe",
            "VW_top10_excess",
            "VW_hl_monthly",
            "VW_hl_sharpe",
        ]].to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        "\n========== SELECTED CONFIGURATIONS =========="
    )

    for model_name, trial in selected.items():

        row = results.loc[
            (results["model"] == model_name)
            & (results["trial"] == trial)
        ].iloc[0]

        print(
            f"[BEST] model={model_name} "
            f"trial={trial} "
            f"lr={TRIALS[trial]['lr']} "
            f"patience={TRIALS[trial]['patience']} "
            f"headDropout={TRIALS[trial]['head_dropout']} "
            f"RankIC={row['rank_ic']:.6f} "
            f"AUROC={row['auroc']:.6f}"
        )

    print(
        "\n[SAVED] "
        f"{TUNING_DIR / 'screening_results.csv'}"
    )


# ============================================================
# 9. Load Selected Configurations
# ============================================================

def load_selection(data):

    path = (
        TUNING_DIR
        / "best_configs.json"
    )

    if not path.exists():

        raise FileNotFoundError(
            "Run screening first."
        )

    selection = load_json(path)

    assert (
        selection["train_hash"]
        == data["train_hash"]
    )

    assert (
        selection["val_hash"]
        == data["val_hash"]
    )

    assert selection["screen_seed"] == 42

    selected = selection[
        "selected"
    ]

    assert set(selected) == set(MODELS)

    for trial in selected.values():

        assert trial in TRIALS

    return selected


# ============================================================
# 10. Five-Seed Confirmation
# ============================================================

def confirm_model(
    model_name,
    trial,
    data,
    device,
):

    print("\n" + "=" * 70)

    print(
        f"[CONFIRM] model={model_name} "
        f"trial={trial}"
    )

    print("=" * 70)

    if trial == "T0":

        print(
            "[REUSE] Original five-seed ensemble"
        )

        model_dir = BASE_DIR / model_name

        eval_dir = (
            model_dir
            / "validation_evaluation"
        )

        config = load_json(
            eval_dir
            / "evaluation_config.json"
        )

        assert (
            config["val_hash"]
            == data["val_hash"]
        )

        assert sorted(
            config["seeds"]
        ) == FINAL_SEEDS

        return eval_dir

    model_dir, args = configure_trial(
        trial,
        model_name,
        data,
        FINAL_SEEDS,
    )

    results = []

    for seed in FINAL_SEEDS:

        # Seed 42 is skipped if already completed.
        result = b.train_seed(
            model_name,
            seed,
            data,
            model_dir,
            args,
            device,
        )

        results.append(result)

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        model_dir / "seed_results.csv",
        index=False,
    )

    print(
        "\n========== SEED MEAN / STD =========="
    )

    print(
        result_df[[
            "best_epoch",
            "loss",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "auroc",
            "mcc",
            "pred_up_ratio",
            "std_prob",
        ]].agg(
            ["mean", "std"]
        ).to_string()
    )

    # Use the original common five-seed evaluation.
    b.evaluate_model(
        model_name,
        model_dir,
        data,
        args,
        device,
    )

    return (
        model_dir
        / "validation_evaluation"
    )


# ============================================================
# 11. Final Benchmark Comparison
# ============================================================

def final_comparison(
    selected,
    data,
    device,
):

    rows = []

    jkx_result = b.read_ensemble_result(
        "JKX_CNN",
        JKX_DIR / "validation_evaluation",
        "JKX_ensemble",
        708866,
        5,
    )

    jkx_result["trial"] = "Original"

    rows.append(jkx_result)

    for model_name in MODELS:

        params = b.MODEL_CONFIGS[
            model_name
        ]["expected_params"]

        original_dir = (
            BASE_DIR
            / model_name
            / "validation_evaluation"
        )

        original_config = load_json(
            original_dir
            / "evaluation_config.json"
        )

        assert (
            original_config["val_hash"]
            == data["val_hash"]
        )

        assert sorted(
            original_config["seeds"]
        ) == FINAL_SEEDS

        original_result = (
            b.read_ensemble_result(
                f"{model_name}_original",
                original_dir,
                f"{model_name}_ensemble",
                params,
                5,
            )
        )

        original_result["trial"] = "T0"

        rows.append(
            original_result
        )

        best_trial = selected[
            model_name
        ]

        eval_dir = confirm_model(
            model_name,
            best_trial,
            data,
            device,
        )

        tuned_result = (
            b.read_ensemble_result(
                f"{model_name}_tuned",
                eval_dir,
                f"{model_name}_ensemble",
                params,
                5,
            )
        )

        tuned_result["trial"] = (
            best_trial
        )

        rows.append(tuned_result)

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        TUNING_DIR / "final_comparison.csv",
        index=False,
    )

    fmt = lambda x: f"{x:.6f}"

    print(
        "\n========== FINAL CLASSIFICATION =========="
    )

    print(
        comparison[[
            "model",
            "trial",
            "params",
            "seeds",
            "loss",
            "accuracy",
            "macro_f1",
            "auroc",
            "mcc",
        ]].to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        "\n========== FINAL RANKING =========="
    )

    print(
        comparison[[
            "model",
            "trial",
            "rank_ic",
            "icir",
            "positive_ic_ratio",
            "ndcg_10pct",
            "monthly_auroc",
        ]].to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        "\n========== FINAL PORTFOLIO =========="
    )

    print(
        comparison[[
            "model",
            "trial",
            "EW_top10_excess",
            "EW_hl_monthly",
            "EW_hl_sharpe",
            "VW_top10_excess",
            "VW_hl_monthly",
            "VW_hl_sharpe",
        ]].to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        "\n========== TUNING IMPROVEMENT =========="
    )

    for model_name in MODELS:

        original = comparison.loc[
            comparison["model"]
            == f"{model_name}_original"
        ].iloc[0]

        tuned = comparison.loc[
            comparison["model"]
            == f"{model_name}_tuned"
        ].iloc[0]

        print(f"\n[{model_name}]")

        for metric in [
            "loss",
            "accuracy",
            "auroc",
            "rank_ic",
            "icir",
            "ndcg_10pct",
            "EW_top10_excess",
            "EW_hl_monthly",
            "EW_hl_sharpe",
            "VW_hl_sharpe",
        ]:

            delta = (
                tuned[metric]
                - original[metric]
            )

            print(
                f"{metric:22s} "
                f"{original[metric]:.6f} -> "
                f"{tuned[metric]:.6f} "
                f"delta={delta:+.6f}"
            )

    print(
        "\n[SAVED] "
        f"{TUNING_DIR / 'final_comparison.csv'}"
    )


# ============================================================
# 12. Main
# ============================================================

def main(args):

    start = time.perf_counter()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "\n========== VIT HYPERPARAMETER TUNING =========="
    )

    print(f"Stage: {args.stage}")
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

    TUNING_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    b.verify_architectures()

    # Same JKX train/validation manifests.
    data = b.prepare_data()

    if args.stage in ["screen", "all"]:

        selected = run_screening(
            data,
            device,
        )

    else:

        selected = load_selection(
            data
        )

    if args.stage in ["confirm", "all"]:

        final_comparison(
            selected,
            data,
            device,
        )

    elapsed = (
        time.perf_counter()
        - start
    )

    print(
        f"\n[TIME] Total: "
        f"{elapsed / 60:.2f} minutes"
    )

    print(
        "[NOTE] Hyperparameters selected on validation."
    )

    print(
        "[NOTE] Random validation is not temporal OOS."
    )

    print(
        "[NOTE] Original benchmark preserved."
    )

    print(
        "[HOLDOUT] Test images not accessed."
    )


# ============================================================
# 13. CLI
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=[
            "screen",
            "confirm",
            "all",
        ],
        default="screen",
    )

    args = parser.parse_args()

    main(args)
