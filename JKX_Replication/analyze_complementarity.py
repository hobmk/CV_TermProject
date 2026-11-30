
import time
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from evaluate_jkx import (
    evaluate_classification,
    evaluate_monthly_ranking,
    evaluate_portfolio,
    summarize_ranking,
    summarize_portfolio,
    summarize_size,
)


# ============================================================
# 1. Configuration
# ============================================================

JKX_DIR = Path(
    "outputs/jkx_cnn_i20_r20_monthly"
)

VIT_DIR = Path(
    "outputs/vit_tuning_i20_r20_monthly/T3"
)

DACT_DIR = Path(
    "outputs/dact_benchmark_i20_r20_monthly"
)

OUT_DIR = Path(
    "outputs/prediction_complementarity"
)

SEEDS = [42, 43, 44, 45, 46]

EXPECTED_SAMPLES = 55953
EXPECTED_MONTHS = 94

MODEL_SPECS = {
    "JKX": (
        JKX_DIR,
        "JKX",
    ),
    "Vanilla": (
        VIT_DIR / "vanilla_vit",
        "vanilla_vit",
    ),
    "DayViT": (
        VIT_DIR / "day_aligned_vit",
        "day_aligned_vit",
    ),
    "JKXTuned": (
        DACT_DIR / "jkx_tuned",
        "jkx_tuned",
    ),
    "DACTMLP": (
        DACT_DIR / "dact_mlp",
        "dact_mlp",
    ),
    "DACT": (
        DACT_DIR / "dact",
        "dact",
    ),
    "DACTResidual": (
        DACT_DIR / "dact_residual",
        "dact_residual",
    ),
}

MULTI_GROUPS = {
    "Baseline3": [
        "JKX",
        "Vanilla",
        "DayViT",
    ],
    "Core4": [
        "JKX",
        "Vanilla",
        "DayViT",
        "DACT",
    ],
    "CNN-DACT-DayViT": [
        "JKX",
        "DACT",
        "DayViT",
    ],
    "All7": list(MODEL_SPECS),
}

META_COLUMNS = [
    "sample_id",
    "Date",
    "StockID",
    "size_quintile",
    "cap_abs",
    "Ret_month",
    "label",
]


# ============================================================
# 2. Load and Align Existing Predictions
# ============================================================

def load_predictions():

    meta = pd.read_parquet(
        JKX_DIR / "val_manifest.parquet"
    )

    meta["Date"] = pd.to_datetime(
        meta["Date"]
    )

    meta["cap_abs"] = (
        meta["MarketCap"].abs()
    )

    assert meta["split"].eq("val").all()

    meta = meta[META_COLUMNS].copy()

    meta = meta.reset_index(drop=True)

    assert len(meta) == EXPECTED_SAMPLES

    assert (
        meta["Date"].nunique()
        == EXPECTED_MONTHS
    )

    assert (
        meta["Date"].max()
        < pd.Timestamp("2000-11-01")
    )

    assert not meta[
        "sample_id"
    ].duplicated().any()

    assert not meta.duplicated(
        ["Date", "StockID"]
    ).any()

    assert np.isfinite(
        meta["Ret_month"]
    ).all()

    assert np.isfinite(
        meta["cap_abs"]
    ).all()

    assert (
        meta["cap_abs"] > 0
    ).all()

    predictions = pd.DataFrame(
        index=meta.index
    )

    for name, (model_dir, prefix) in (
        MODEL_SPECS.items()
    ):

        path = (
            model_dir
            / "validation_evaluation"
            / "predictions.parquet"
        )

        df = pd.read_parquet(path)

        df["Date"] = pd.to_datetime(
            df["Date"]
        )

        assert len(df) == len(meta)

        assert not df[
            "sample_id"
        ].duplicated().any()

        assert set(
            df["sample_id"]
        ) == set(
            meta["sample_id"]
        )

        # Explicit alignment using unique sample IDs.
        df = (
            df.set_index("sample_id")
            .loc[meta["sample_id"]]
            .reset_index()
        )

        pd.testing.assert_frame_equal(
            df[META_COLUMNS],
            meta[META_COLUMNS],
            check_dtype=False,
            check_exact=True,
        )

        seed_columns = [
            f"{prefix}_seed{seed}"
            for seed in SEEDS
        ]

        ensemble_column = (
            f"{prefix}_ensemble"
        )

        seed_scores = df[
            seed_columns
        ].to_numpy(dtype=np.float64)

        scores = df[
            ensemble_column
        ].to_numpy(dtype=np.float64)

        assert np.isfinite(
            seed_scores
        ).all()

        assert np.isfinite(
            scores
        ).all()

        assert (
            (seed_scores >= 0)
            & (seed_scores <= 1)
        ).all()

        assert (
            (scores >= 0)
            & (scores <= 1)
        ).all()

        # Verify original five-seed ensemble.
        np.testing.assert_allclose(
            scores,
            seed_scores.mean(axis=1),
            rtol=1e-7,
            atol=1e-8,
        )

        predictions[name] = scores

        print(
            f"[PASS] {name:14s} "
            f"n={len(scores):,} "
            f"mean={scores.mean():.6f} "
            f"std={scores.std():.6f}"
        )

    print(
        f"[DATA] Samples: {len(meta):,}"
    )

    print(
        f"[DATA] Months: "
        f"{meta['Date'].nunique()}"
    )

    print(
        "[PASS] All sample IDs, labels, "
        "returns and dates aligned"
    )

    print(
        "[PASS] All five-seed ensembles verified"
    )

    return meta, predictions


# ============================================================
# 3. Monthly Cross-Sectional Rank Normalization
# ============================================================

def normalize_ranks(meta, predictions):

    dates = meta["Date"]

    ranks = predictions.groupby(
        dates, sort=False
    ).rank(
        method="average",
        ascending=True,
    )

    counts = predictions.groupby(
        dates, sort=False
    ).transform("size")

    normalized = ranks.sub(
        0.5
    ).div(
        counts,
        axis=0,
    )

    assert np.isfinite(
        normalized.to_numpy()
    ).all()

    assert (
        normalized.to_numpy() > 0
    ).all()

    assert (
        normalized.to_numpy() < 1
    ).all()

    return normalized


# ============================================================
# 4. Prediction Correlation Analysis
# ============================================================

def analyze_correlations(
    meta,
    predictions,
):

    names = list(predictions.columns)

    pairs = list(
        combinations(names, 2)
    )

    df = pd.concat(
        [
            meta[["Date", "size_quintile"]],
            predictions,
        ],
        axis=1,
    )

    monthly_rows = []

    def add_group(
        date,
        size_group,
        group,
    ):

        # Correlation is computed across stocks
        # within each month.
        spearman = group[names].corr(
            method="spearman"
        )

        pearson = group[names].corr(
            method="pearson"
        )

        for a, b in pairs:

            monthly_rows.append({
                "Date": date,
                "size_group": size_group,
                "model_a": a,
                "model_b": b,
                "n": len(group),
                "spearman": spearman.loc[a, b],
                "pearson": pearson.loc[a, b],
            })

    # All stocks.
    for date, group in df.groupby(
        "Date",
        sort=True,
    ):

        add_group(
            date,
            "ALL",
            group,
        )

    # Within each size quintile.
    for (
        date,
        q,
    ), group in df.groupby(
        ["Date", "size_quintile"],
        sort=True,
    ):

        add_group(
            date,
            f"Q{int(q)}",
            group,
        )

    monthly = pd.DataFrame(
        monthly_rows
    )

    summary = (
        monthly.groupby(
            [
                "size_group",
                "model_a",
                "model_b",
            ]
        )
        .agg(
            months=("Date", "nunique"),
            valid_months=("spearman", "count"),
            spearman=("spearman", "mean"),
            spearman_std=("spearman", "std"),
            pearson=("pearson", "mean"),
        )
        .reset_index()
    )

    monthly.to_csv(
        OUT_DIR / "monthly_correlations.csv",
        index=False,
    )

    summary.to_csv(
        OUT_DIR / "correlation_summary.csv",
        index=False,
    )

    matrix = pd.DataFrame(
        np.eye(len(names)),
        index=names,
        columns=names,
    )

    all_corr = summary.loc[
        summary["size_group"] == "ALL"
    ]

    for row in all_corr.itertuples():

        matrix.loc[
            row.model_a,
            row.model_b,
        ] = row.spearman

        matrix.loc[
            row.model_b,
            row.model_a,
        ] = row.spearman

    matrix.to_csv(
        OUT_DIR / "spearman_matrix.csv"
    )

    print(
        "\n========== MONTHLY SPEARMAN MATRIX =========="
    )

    print(
        matrix.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    return summary, matrix


# ============================================================
# 5. Build All Ensemble Candidates
# ============================================================

def build_candidates(
    predictions,
    ranks,
):

    candidates = []

    names = list(predictions.columns)

    # Individual models.
    for name in names:

        candidates.append({
            "name": name,
            "method": "Individual",
            "group": "Individual",
            "members": [name],
            "scores": predictions[
                name
            ].to_numpy(),
        })

    # All pairwise combinations.
    for a, b in combinations(
        names, 2
    ):

        members = [a, b]

        label = f"{a}+{b}"

        for method, frame in [
            ("PROB", predictions),
            ("RANK", ranks),
        ]:

            candidates.append({
                "name": f"{label}__{method}",
                "method": method,
                "group": "Pair",
                "members": members,
                "scores": frame[
                    members
                ].mean(axis=1).to_numpy(),
            })

    # Prespecified multi-model combinations.
    for label, members in (
        MULTI_GROUPS.items()
    ):

        for method, frame in [
            ("PROB", predictions),
            ("RANK", ranks),
        ]:

            candidates.append({
                "name": f"{label}__{method}",
                "method": method,
                "group": "Multi",
                "members": members,
                "scores": frame[
                    members
                ].mean(axis=1).to_numpy(),
            })

    assert len(candidates) == 57

    return candidates


# ============================================================
# 6. Common Metrics
# ============================================================

def evaluate_candidate(
    meta,
    candidate,
):

    name = candidate["name"]

    scores = candidate["scores"]

    method = candidate["method"]

    # Rank scores are not calibrated probabilities.
    # Classification metrics are only reported for
    # individual models and probability averaging.
    if method in [
        "Individual",
        "PROB",
    ]:

        classification = (
            evaluate_classification(
                meta,
                scores,
                name,
            )
        )

    else:

        classification = {
            "model": name,
            "loss": np.nan,
            "accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "macro_f1": np.nan,
            "auroc": np.nan,
            "mcc": np.nan,
        }

    monthly, size = (
        evaluate_monthly_ranking(
            meta,
            scores,
            name,
        )
    )

    portfolio, skipped = (
        evaluate_portfolio(
            meta,
            scores,
            name,
        )
    )

    ranking = (
        summarize_ranking(monthly)
        .iloc[0]
    )

    size_summary = (
        summarize_size(size)
    )

    if portfolio.empty:

        ew = {}
        vw = {}

        deciles = pd.DataFrame()

    else:

        p_summary, deciles = (
            summarize_portfolio(
                portfolio
            )
        )

        ew = (
            p_summary.loc[
                p_summary["weight"] == "EW"
            ].iloc[0]
        )

        vw = (
            p_summary.loc[
                p_summary["weight"] == "VW"
            ].iloc[0]
        )

    result = {
        "model": name,
        "method": method,
        "group": candidate["group"],
        "members": "+".join(
            candidate["members"]
        ),
        "n_models": len(
            candidate["members"]
        ),

        "loss": classification["loss"],
        "accuracy": classification["accuracy"],
        "macro_f1": classification["macro_f1"],
        "auroc": classification["auroc"],
        "mcc": classification["mcc"],

        "rank_ic": ranking["rank_ic"],
        "rank_ic_std": ranking["rank_ic_std"],
        "icir": ranking["icir"],

        "positive_ic_ratio": (
            ranking["positive_ic_ratio"]
        ),

        "ndcg_10pct": (
            ranking["ndcg_10pct"]
        ),

        "monthly_auroc": (
            ranking["monthly_auroc"]
        ),

        "valid_ic_months": int(
            ranking["valid_ic_months"]
        ),

        "EW_top10_excess": ew.get(
            "top10_excess_monthly",
            np.nan,
        ),

        "EW_hl_monthly": ew.get(
            "hl_monthly",
            np.nan,
        ),

        "EW_hl_annual_return": ew.get(
            "hl_annual_return",
            np.nan,
        ),

        "EW_hl_sharpe": ew.get(
            "hl_sharpe",
            np.nan,
        ),

        "VW_top10_excess": vw.get(
            "top10_excess_monthly",
            np.nan,
        ),

        "VW_hl_monthly": vw.get(
            "hl_monthly",
            np.nan,
        ),

        "VW_hl_annual_return": vw.get(
            "hl_annual_return",
            np.nan,
        ),

        "VW_hl_sharpe": vw.get(
            "hl_sharpe",
            np.nan,
        ),

        "EW_months": int(
            ew.get("months", 0)
        ),

        "VW_months": int(
            vw.get("months", 0)
        ),
    }

    return {
        "result": result,
        "monthly": monthly,
        "size": size,
        "size_summary": size_summary,
        "portfolio": portfolio,
        "deciles": deciles,
        "skipped": skipped,
    }


# ============================================================
# 7. Ensemble Gain over Strongest Individual Member
# ============================================================

def analyze_ensemble_gain(
    summary,
    monthly,
    candidates,
    matrix,
):

    indexed = summary.set_index(
        "model"
    )

    ic_pivot = monthly.pivot(
        index="Date",
        columns="model",
        values="rank_ic",
    )

    rows = []

    for candidate in candidates:

        if candidate["group"] == "Individual":
            continue

        name = candidate["name"]

        members = candidate[
            "members"
        ]

        individual = indexed.loc[
            members
        ]

        combined = indexed.loc[
            name
        ]

        best_ic_model = individual[
            "rank_ic"
        ].idxmax()

        best_ic = individual[
            "rank_ic"
        ].max()

        paired = ic_pivot[[
            name,
            best_ic_model,
        ]].dropna()

        delta = (
            paired[name]
            - paired[best_ic_model]
        )

        correlations = [
            matrix.loc[a, b]
            for a, b in combinations(
                members, 2
            )
        ]

        row = {
            "model": name,
            "method": candidate["method"],
            "group": candidate["group"],
            "members": "+".join(members),

            "mean_member_corr": (
                np.mean(correlations)
            ),

            "best_individual": (
                best_ic_model
            ),

            "best_individual_ic": (
                best_ic
            ),

            "ensemble_ic": (
                combined["rank_ic"]
            ),

            "ic_gain": delta.mean(),

            "ic_gain_pct": (
                100 * delta.mean() / best_ic
                if best_ic > 0
                and len(paired) == EXPECTED_MONTHS
                else np.nan
            ),

            "std_delta_ic": (
                delta.std(ddof=1)
            ),

            "paired_months": len(paired),

            "win_month_ratio": (
                (delta > 0).mean()
            ),
        }

        # Compare against the strongest member
        # separately for each metric.
        for metric in [
            "ndcg_10pct",
            "icir",
            "EW_top10_excess",
            "EW_hl_sharpe",
            "VW_top10_excess",
            "VW_hl_sharpe",
        ]:

            best = individual[
                metric
            ].max()

            valid = True

            if metric.startswith("EW"):

                valid = (
                    combined["EW_months"]
                    == EXPECTED_MONTHS
                    and individual[
                        "EW_months"
                    ].eq(EXPECTED_MONTHS).all()
                )

            elif metric.startswith("VW"):

                valid = (
                    combined["VW_months"]
                    == EXPECTED_MONTHS
                    and individual[
                        "VW_months"
                    ].eq(EXPECTED_MONTHS).all()
                )

            else:

                valid = (
                    combined["valid_ic_months"]
                    == EXPECTED_MONTHS
                    and individual[
                        "valid_ic_months"
                    ].eq(EXPECTED_MONTHS).all()
                )

            row[f"{metric}_gain"] = (
                combined[metric] - best
                if valid
                else np.nan
            )

        rows.append(row)

    gains = pd.DataFrame(rows)

    gains.to_csv(
        OUT_DIR / "ensemble_gain.csv",
        index=False,
    )

    return gains


# ============================================================
# 8. Size-Group Complementarity
# ============================================================

def analyze_size_gain(
    size_summary,
    size_monthly,
    candidates,
):

    pivot = size_summary.pivot(
        index="model",
        columns="size_quintile",
        values="rank_ic",
    )

    monthly_pivot = size_monthly.pivot(
        index=["Date", "size_quintile"],
        columns="model",
        values="rank_ic",
    )

    rows = []

    for candidate in candidates:

        if candidate["group"] == "Individual":
            continue

        name = candidate["name"]

        members = candidate["members"]

        for q in pivot.columns:

            individual = pivot.loc[
                members, q
            ]

            best_model = individual.idxmax()

            paired = monthly_pivot.xs(
                q,
                level="size_quintile",
            )[
                [name, best_model]
            ].dropna()

            delta = (
                paired[name]
                - paired[best_model]
            )

            rows.append({
                "model": name,
                "method": candidate["method"],
                "size_quintile": int(q),
                "rank_ic": pivot.loc[name, q],
                "best_individual": best_model,
                "best_individual_ic": individual.max(),
                "ic_gain": delta.mean(),
                "paired_months": len(paired),
                "win_month_ratio": (
                    (delta > 0).mean()
                ),
            })

    size_gain = pd.DataFrame(rows)

    size_gain.to_csv(
        OUT_DIR / "size_ensemble_gain.csv",
        index=False,
    )

    pivot.to_csv(
        OUT_DIR / "size_rank_ic_matrix.csv"
    )

    return pivot, size_gain


# ============================================================
# 9. Print Main Results
# ============================================================

def print_results(
    summary,
    gains,
    size_pivot,
):

    fmt = lambda x: f"{x:.6f}"

    complete = summary.loc[
        summary["valid_ic_months"].eq(
            EXPECTED_MONTHS
        )
        & summary["EW_months"].eq(
            EXPECTED_MONTHS
        )
        & summary["VW_months"].eq(
            EXPECTED_MONTHS
        )
    ].copy()

    columns = [
        "model",
        "rank_ic",
        "icir",
        "ndcg_10pct",
        "EW_top10_excess",
        "EW_hl_sharpe",
        "VW_hl_sharpe",
    ]

    print(
        "\n========== INDIVIDUAL BASELINES =========="
    )

    print(
        summary.loc[
            summary["method"] == "Individual",
            columns,
        ].to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        "\n========== TOP 10 BY RANK IC =========="
    )

    print(
        complete.nlargest(
            10, "rank_ic"
        )[columns].to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        "\n========== TOP 10 BY EW SHARPE =========="
    )

    print(
        complete.nlargest(
            10, "EW_hl_sharpe"
        )[columns].to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        "\n========== TOP 10 BY VW SHARPE =========="
    )

    print(
        complete.nlargest(
            10, "VW_hl_sharpe"
        )[columns].to_string(
            index=False,
            float_format=fmt,
        )
    )

    # Fixed core combinations.
    focus = [
        "JKX",
        "Vanilla",
        "DayViT",
        "DACT",
        "JKX+Vanilla__PROB",
        "JKX+Vanilla__RANK",
        "JKX+DayViT__PROB",
        "JKX+DayViT__RANK",
        "JKX+DACT__PROB",
        "JKX+DACT__RANK",
        "DayViT+DACT__PROB",
        "DayViT+DACT__RANK",
        "Baseline3__PROB",
        "Baseline3__RANK",
        "Core4__PROB",
        "Core4__RANK",
        "CNN-DACT-DayViT__PROB",
        "CNN-DACT-DayViT__RANK",
        "All7__PROB",
        "All7__RANK",
    ]

    indexed = summary.set_index(
        "model"
    )

    print(
        "\n========== CORE COMBINATIONS =========="
    )

    print(
        indexed.loc[
            focus,
            columns[1:],
        ].to_string(
            float_format=fmt
        )
    )

    valid_gains = gains.loc[
        gains["paired_months"].eq(
            EXPECTED_MONTHS
        )
    ]

    print(
        "\n========== BEST COMPLEMENTARITY =========="
    )

    print(
        valid_gains.nlargest(
            15, "ic_gain"
        )[[
            "model",
            "mean_member_corr",
            "best_individual",
            "best_individual_ic",
            "ensemble_ic",
            "ic_gain",
            "win_month_ratio",
            "EW_hl_sharpe_gain",
            "VW_hl_sharpe_gain",
        ]].to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        "\n========== SIZE QUINTILE RANK IC =========="
    )

    size_focus = [
        "JKX",
        "Vanilla",
        "DayViT",
        "DACT",
        "JKX+DayViT__RANK",
        "JKX+DACT__RANK",
        "DayViT+DACT__RANK",
        "Baseline3__RANK",
        "Core4__RANK",
    ]

    print(
        size_pivot.loc[
            size_focus
        ].to_string(
            float_format=fmt
        )
    )

    print(
        "\n========== PROBABILITY VS RANK =========="
    )

    blends = complete.loc[
        complete["method"] != "Individual"
    ].copy()

    blends["combination"] = (
        blends["model"]
        .str.rsplit("__", n=1)
        .str[0]
    )

    compare = blends.pivot(
        index="combination",
        columns="method",
        values=[
            "rank_ic",
            "EW_hl_sharpe",
            "VW_hl_sharpe",
        ],
    )

    if (
        "PROB" in compare.columns.get_level_values(1)
        and "RANK" in compare.columns.get_level_values(1)
    ):

        method_delta = pd.DataFrame({
            metric: (
                compare[(metric, "RANK")]
                - compare[(metric, "PROB")]
            )
            for metric in [
                "rank_ic",
                "EW_hl_sharpe",
                "VW_hl_sharpe",
            ]
        })

        method_delta.to_csv(
            OUT_DIR / "rank_vs_probability.csv"
        )

        print(
            "Mean difference: RANK - PROB"
        )

        print(
            method_delta.mean().to_string(
                float_format=fmt
            )
        )

        print(
            "Rank averaging IC win ratio: "
            f"{(method_delta['rank_ic'].dropna() > 0).mean():.4f}"
        )

    print(
        "\n========== COVERAGE =========="
    )

    print(
        f"Complete candidates: "
        f"{len(complete)}/{len(summary)}"
    )

    if len(complete) != len(summary):

        print(
            "[WARNING] Incomplete month coverage. "
            "Inspect skipped_months.csv."
        )


# ============================================================
# 10. Main
# ============================================================

def main():

    start = time.perf_counter()

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "\n========== COMPLEMENTARITY ANALYSIS =========="
    )

    meta, predictions = (
        load_predictions()
    )

    ranks = normalize_ranks(
        meta,
        predictions,
    )

    correlations, matrix = (
        analyze_correlations(
            meta,
            predictions,
        )
    )

    candidates = build_candidates(
        predictions,
        ranks,
    )

    results = []
    monthly_tables = []
    size_tables = []
    size_summary_tables = []
    portfolio_tables = []
    decile_tables = []
    skipped_tables = []

    prediction_output = {}

    for i, candidate in enumerate(
        candidates, start=1
    ):

        output = evaluate_candidate(
            meta,
            candidate,
        )

        result = output["result"]

        results.append(result)

        monthly_tables.append(
            output["monthly"]
        )

        size_tables.append(
            output["size"]
        )

        size_summary_tables.append(
            output["size_summary"]
        )

        portfolio_tables.append(
            output["portfolio"]
        )

        decile_tables.append(
            output["deciles"]
        )

        skipped_tables.append(
            output["skipped"]
        )

        prediction_output[
            candidate["name"]
        ] = candidate["scores"]

        print(
            f"[{i:02d}/{len(candidates)}] "
            f"{candidate['name']:32s} "
            f"IC={result['rank_ic']:+.6f} "
            f"EW_SR={result['EW_hl_sharpe']:.4f} "
            f"VW_SR={result['VW_hl_sharpe']:.4f}",
            flush=True,
        )

    summary = pd.DataFrame(
        results
    )

    monthly = pd.concat(
        monthly_tables,
        ignore_index=True,
    )

    size_monthly = pd.concat(
        size_tables,
        ignore_index=True,
    )

    size_summary = pd.concat(
        size_summary_tables,
        ignore_index=True,
    )

    tables = {
        "benchmark_comparison": summary,
        "monthly_ranking": monthly,
        "size_quintile_monthly": size_monthly,
        "size_quintile_summary": size_summary,

        "monthly_portfolio": pd.concat(
            portfolio_tables,
            ignore_index=True,
        ),

        "decile_summary": pd.concat(
            decile_tables,
            ignore_index=True,
        ),

        "skipped_months": pd.concat(
            skipped_tables,
            ignore_index=True,
        ),
    }

    for name, table in tables.items():

        table.to_csv(
            OUT_DIR / f"{name}.csv",
            index=False,
        )

    combined_predictions = pd.concat(
        [
            meta,
            pd.DataFrame(
                prediction_output
            ),
        ],
        axis=1,
    )

    combined_predictions.to_parquet(
        OUT_DIR / "combined_predictions.parquet",
        index=False,
    )

    gains = analyze_ensemble_gain(
        summary,
        monthly,
        candidates,
        matrix,
    )

    size_pivot, size_gain = (
        analyze_size_gain(
            size_summary,
            size_monthly,
            candidates,
        )
    )

    print_results(
        summary,
        gains,
        size_pivot,
    )

    elapsed = (
        time.perf_counter()
        - start
    )

    print(
        f"\n[TIME] Total: {elapsed:.2f}s"
    )

    print(
        "[NOTE] Equal-weight model combinations."
    )

    print(
        "[NOTE] No fitted ensemble weights."
    )

    print(
        "[NOTE] Rank scores are not probabilities."
    )

    print(
        "[NOTE] Exploratory validation analysis."
    )

    print(
        "[HOLDOUT] Test data not accessed."
    )

    print(
        "[TRAINING] No models trained."
    )

    print(
        f"[SAVED] {OUT_DIR.resolve()}"
    )


if __name__ == "__main__":

    main()
