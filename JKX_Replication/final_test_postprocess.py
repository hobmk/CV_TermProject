
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_final_test as ft


# ============================================================
# Configuration
# ============================================================

ROOT = Path(
    "outputs/final_test_i20_r20_monthly"
)

OUT = ROOT / "postprocessed"

SPLITS = [
    "random",
    "temporal",
]

EXPECTED_CALENDAR = pd.period_range(
    "2001-01",
    "2019-12",
    freq="M",
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 1. Check test universe
# ============================================================

audit = pd.read_csv(
    ROOT / "test_universe_audit.csv",
    parse_dates=["Date"],
)

audit["month"] = (
    audit["Date"].dt.to_period("M")
)

assert not audit["month"].duplicated().any()

assert set(audit["month"]) == set(
    EXPECTED_CALENDAR
)

print("\n========== TEST UNIVERSE ==========")

print(
    f"Eligible samples: "
    f"{audit['eligible'].sum():,}"
)

print(
    f"Observed returns: "
    f"{audit['valid'].sum():,}"
)

print(
    f"Missing returns: "
    f"{audit['missing'].sum():,}"
)

missing_months = audit.loc[
    audit["valid"] == 0
]

print(
    "\n========== MONTHS WITHOUT OBSERVED RETURNS =========="
)

print(
    missing_months.to_string(
        index=False
    )
)


# ============================================================
# 2. Load and validate evaluation results
# ============================================================

def load_tables(split):

    root = ROOT / split

    table_names = [
        "benchmark_comparison",
        "monthly_ranking",
        "monthly_portfolio",
        "yearly_ranking",
        "yearly_portfolio",
        "portfolio_summary",
        "decile_summary",
        "size_quintile_summary",
    ]

    tables = {}

    for name in table_names:

        tables[name] = pd.read_csv(
            root / f"{name}.csv"
        )

    for name in [
        "monthly_ranking",
        "monthly_portfolio",
    ]:

        tables[name]["Date"] = pd.to_datetime(
            tables[name]["Date"]
        )

    return tables


def check_coverage(split, tables):

    monthly = tables[
        "monthly_ranking"
    ].copy()

    portfolio = tables[
        "monthly_portfolio"
    ].copy()

    comparison = tables[
        "benchmark_comparison"
    ]

    expected_models = set(
        comparison["model"]
    )

    monthly["month"] = (
        monthly["Date"].dt.to_period("M")
    )

    portfolio["month"] = (
        portfolio["Date"].dt.to_period("M")
    )

    valid_ic = monthly.loc[
        np.isfinite(monthly["rank_ic"])
    ].copy()

    assert not valid_ic.duplicated(
        ["model", "month"]
    ).any()

    assert not portfolio.duplicated(
        ["model", "weight", "month"]
    ).any()

    assert set(valid_ic["model"]) == expected_models
    assert set(portfolio["model"]) == expected_models

    assert np.isfinite(
        portfolio["hl"]
    ).all()

    calendar_sets = []

    for name in sorted(expected_models):

        ic_months = set(
            valid_ic.loc[
                valid_ic["model"] == name,
                "month",
            ]
        )

        calendar_sets.append(ic_months)

        for weight in ["EW", "VW"]:

            portfolio_months = set(
                portfolio.loc[
                    (portfolio["model"] == name)
                    & (portfolio["weight"] == weight),
                    "month",
                ]
            )

            calendar_sets.append(
                portfolio_months
            )

    common = set.intersection(
        *calendar_sets
    )

    union = set.union(
        *calendar_sets
    )

    excluded = sorted(
        set(EXPECTED_CALENDAR) - common
    )

    print(
        f"\n========== {split.upper()} COVERAGE =========="
    )

    print(
        f"Common months: {len(common)}"
    )

    print(
        f"Union months: {len(union)}"
    )

    print(
        f"Excluded months: "
        f"{[str(m) for m in excluded]}"
    )

    excluded_audit = audit.loc[
        audit["month"].isin(excluded)
    ]

    print(
        excluded_audit.to_string(
            index=False
        )
    )

    # All models must have identical coverage.
    if common != union:

        raise RuntimeError(
            "Models have different evaluation months."
        )

    # Exclude months only if no outcomes exist.
    if not excluded_audit["valid"].eq(0).all():

        raise RuntimeError(
            "Excluded months contain observed returns. "
            "Investigate before computing statistics."
        )

    calendar = pd.PeriodIndex(
        sorted(common),
        freq="M",
    )

    # Preserve genuine monthly spacing for HAC
    # and circular block bootstrap.
    contiguous = pd.period_range(
        calendar.min(),
        calendar.max(),
        freq="M",
    )

    if not calendar.equals(contiguous):

        raise RuntimeError(
            "Internal calendar gap detected. "
            "Do not compress missing months for HAC."
        )

    tables["monthly_ranking"] = (
        valid_ic.drop(columns="month")
        .reset_index(drop=True)
    )

    tables["monthly_portfolio"] = (
        portfolio.drop(columns="month")
        .reset_index(drop=True)
    )

    print(
        f"[PASS] Common calendar: "
        f"{calendar.min()} ~ {calendar.max()}"
    )

    print(
        f"[PASS] All models evaluated on "
        f"{len(calendar)} identical months"
    )

    excluded_audit.to_csv(
        OUT / f"{split}_excluded_months.csv",
        index=False,
    )

    return calendar


# ============================================================
# 3. Verify both experiments before postprocessing
# ============================================================

all_tables = {}
calendars = {}

for split in SPLITS:

    tables = load_tables(split)

    calendars[split] = check_coverage(
        split,
        tables,
    )

    all_tables[split] = tables

assert calendars["random"].equals(
    calendars["temporal"]
), "Random and temporal calendars differ."

valid_months = len(
    calendars["random"]
)

print(
    f"\n[PASS] Final valid months: "
    f"{valid_months}"
)


# ============================================================
# 4. Reuse original statistical / plotting functions
# ============================================================

# In-memory override only.
# Original script and frozen protocol remain unchanged.
ft.EXPECTED_MONTHS = valid_months
ft.OUT_DIR = OUT

all_stats = []

for split in SPLITS:

    out = OUT / split

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    tables = all_tables[split]

    # Recompute statistics from saved monthly IC.
    stats = ft.statistical_analysis(
        split,
        tables["monthly_ranking"],
    )

    all_stats.append(stats)

    # Regenerate figures without GPU inference.
    attention = pd.read_csv(
        ROOT
        / split
        / "attention_by_year_seed.csv"
    )

    mean_attention = pd.read_csv(
        ROOT
        / split
        / "attention_mean.csv"
    )

    ft.make_figures(
        split,
        tables,
        attention,
        mean_attention,
    )

    print(
        f"\n========== {split.upper()} STATISTICAL TESTS =========="
    )

    columns = [
        "baseline",
        "months",
        "proposed_ic",
        "baseline_ic",
        "mean_delta_ic",
        "win_month_ratio",
        "nw_p",
        "nw_ci_low",
        "nw_ci_high",
        "bootstrap_ci_low",
        "bootstrap_ci_high",
    ]

    print(
        stats[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # Print full benchmark again.
    comparison = tables[
        "benchmark_comparison"
    ]

    print(
        f"\n========== {split.upper()} FINAL BENCHMARK =========="
    )

    print(
        comparison[[
            "model",
            "params",
            "auroc",
            "rank_ic",
            "icir",
            "ndcg_10pct",
            "EW_hl_annual_return",
            "EW_hl_sharpe",
            "VW_hl_annual_return",
            "VW_hl_sharpe",
        ]].sort_values(
            "rank_ic",
            ascending=False,
        ).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )


# ============================================================
# 5. Combined results
# ============================================================

combined = pd.concat(
    all_stats,
    ignore_index=True,
)

combined.to_csv(
    OUT / "final_statistical_tests.csv",
    index=False,
)

primary = combined.loc[
    combined["primary_comparison"]
]

print(
    "\n========== PRIMARY HYPOTHESIS TEST =========="
)

print(
    primary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print(
    "\n[PASS] Postprocessing complete"
)

print(
    "[NOTE] Original protocol unchanged"
)

print(
    "[NOTE] No models trained"
)

print(
    "[NOTE] No image inference performed"
)

print(
    f"[SAVED] {OUT.resolve()}"
)
