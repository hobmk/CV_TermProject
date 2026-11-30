from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

FIRST_YEAR = 1993
LAST_YEAR = 2019
DEV_END_YEAR = 2000

HEIGHT = 64
WIDTH = 60
PIXELS = HEIGHT * WIDTH

N_QUINTILES = 5
STOCKS_PER_QUINTILE = 400
STOCKS_PER_MONTH = N_QUINTILES * STOCKS_PER_QUINTILE

REQUIRED_COLUMNS = [
    "Date",
    "StockID",
    "MarketCap",
    "Ret_5d",
    "Ret_20d",
    "Ret_60d",
    "Ret_month",
    "EWMA_vol",
]


# ============================================================
# 2. Utility Functions
# ============================================================

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def valid_return(series):
    values = pd.to_numeric(
        series, errors="coerce"
    ).to_numpy(dtype=np.float64)

    return np.isfinite(values) & (values >= -1.0)


def source_paths(root, year):
    prefix = f"20d_month_has_vb_[20]_ma_{year}"

    label_path = root / f"{prefix}_labels_w_delay.feather"
    image_path = root / f"{prefix}_images.dat"

    if not label_path.is_file():
        raise FileNotFoundError(label_path)

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    return label_path, image_path


# ============================================================
# 3. Load and Validate Original Data
# ============================================================

def load_year(root, year):

    label_path, image_path = source_paths(root, year)

    df = pd.read_feather(label_path)

    missing = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"{year}: missing columns {sorted(missing)}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    # Preserve original image-to-label mapping.
    df["source_row"] = np.arange(
        len(df), dtype=np.int64
    )

    df["source_year"] = year
    df["source_file"] = image_path.name

    # Validate image count.
    actual_bytes = image_path.stat().st_size
    expected_bytes = len(df) * PIXELS

    if actual_bytes != expected_bytes:
        raise ValueError(
            f"{year}: image/label mismatch "
            f"actual={actual_bytes:,}, "
            f"expected={expected_bytes:,}"
        )

    # Memory-mapped access: no full image loading.
    images = np.memmap(
        image_path,
        dtype=np.uint8,
        mode="r",
        shape=(len(df), HEIGHT, WIDTH),
    )

    # Check sampled image values.
    rng = np.random.default_rng(year)

    sample_idx = rng.choice(
        len(df),
        size=min(256, len(df)),
        replace=False,
    )

    sample_pixels = images[sample_idx]

    if not np.isin(sample_pixels, [0, 255]).all():
        raise ValueError(
            f"{year}: unexpected image pixel values"
        )

    del sample_pixels
    del images

    # Validate dates and identifiers.
    df["Date"] = pd.to_datetime(
        df["Date"], errors="raise"
    )

    if df["Date"].isna().any():
        raise ValueError(f"{year}: missing Date")

    if df["StockID"].isna().any():
        raise ValueError(f"{year}: missing StockID")

    df["StockID"] = df["StockID"].astype(str)

    if df.duplicated(["Date", "StockID"]).any():
        raise ValueError(
            f"{year}: duplicated Date/StockID"
        )

    dates = df["Date"].drop_duplicates().sort_values()

    if (
        len(dates) != 12
        or set(dates.dt.month) != set(range(1, 13))
        or not dates.dt.year.eq(year).all()
    ):
        raise ValueError(
            f"{year}: invalid monthly date structure"
        )

    # Preserve original signed market capitalization.
    df["MarketCap"] = pd.to_numeric(
        df["MarketCap"], errors="coerce"
    )

    # Explicit CRSP signed-price convention.
    df["cap_abs"] = df["MarketCap"].abs()

    # Eligibility uses only contemporaneous information.
    df["eligible"] = (
        np.isfinite(df["cap_abs"])
        & (df["cap_abs"] > 0)
    )

    return df


# ============================================================
# 4. Point-in-Time Size Quintiles
# ============================================================

def assign_quintiles(group):

    eligible = group.loc[
        group["eligible"]
    ].copy()

    eligible = eligible.sort_values(
        ["cap_abs", "StockID"],
        kind="stable",
    ).reset_index(drop=True)

    if len(eligible) < STOCKS_PER_MONTH:
        raise ValueError(
            f"{group['Date'].iloc[0]}: "
            f"only {len(eligible):,} eligible stocks"
        )

    eligible["size_quintile"] = 0

    blocks = np.array_split(
        np.arange(len(eligible)),
        N_QUINTILES,
    )

    for q, idx in enumerate(blocks, start=1):

        if len(idx) < STOCKS_PER_QUINTILE:
            raise ValueError(
                f"Insufficient stocks in quintile {q}"
            )

        eligible.loc[idx, "size_quintile"] = q

    return eligible


# ============================================================
# 5. Stratified Sampling
# ============================================================

def select_month(group, date, seed, development):

    eligible = assign_quintiles(group)

    selected_blocks = []
    audit_rows = []

    for q in range(1, N_QUINTILES + 1):

        stratum = eligible.loc[
            eligible["size_quintile"] == q
        ].copy()

        if development:

            # Reproducible independent RNG by month/quintile.
            rng = np.random.default_rng(
                np.random.SeedSequence([
                    seed,
                    int(date.strftime("%Y%m%d")),
                    q,
                ])
            )

            chosen = rng.permutation(len(stratum))[
                :STOCKS_PER_QUINTILE
            ]

            selected = stratum.iloc[
                np.sort(chosen)
            ].copy()

        else:

            # Keep every eligible test stock.
            selected = stratum.copy()

        selected_blocks.append(selected)

        audit_rows.append({
            "Date": date,
            "period": (
                "development" if development else "test"
            ),
            "size_quintile": q,
            "eligible_n": len(stratum),
            "selected_n": len(selected),
            "universe_cap_min": float(
                stratum["cap_abs"].min()
            ),
            "universe_cap_median": float(
                stratum["cap_abs"].median()
            ),
            "universe_cap_max": float(
                stratum["cap_abs"].max()
            ),
            "selected_cap_min": float(
                selected["cap_abs"].min()
            ),
            "selected_cap_median": float(
                selected["cap_abs"].median()
            ),
            "selected_cap_max": float(
                selected["cap_abs"].max()
            ),
            "negative_cap_n": int(
                (selected["MarketCap"] < 0).sum()
            ),
        })

    selected = pd.concat(
        selected_blocks,
        ignore_index=True,
    )

    if development:

        if len(selected) != STOCKS_PER_MONTH:
            raise RuntimeError(
                f"{date}: sampling count mismatch"
            )

        counts = selected.groupby(
            "size_quintile"
        ).size()

        if not counts.eq(STOCKS_PER_QUINTILE).all():
            raise RuntimeError(
                f"{date}: quintile count mismatch"
            )

    else:

        if len(selected) != len(eligible):
            raise RuntimeError(
                f"{date}: incomplete test universe"
            )

    return selected, audit_rows


# ============================================================
# 6. Construct Train / Validation / Test Split
# ============================================================

def make_splits(meta, split_seed):

    # Return validity is checked AFTER universe selection.
    meta["valid_R5"] = valid_return(meta["Ret_5d"])
    meta["valid_R20"] = valid_return(meta["Ret_20d"])
    meta["valid_R60"] = valid_return(meta["Ret_60d"])
    meta["valid_month"] = valid_return(meta["Ret_month"])

    meta["label_R20"] = (
        meta["Ret_20d"] > 0
    ).astype("Int8").where(meta["valid_R20"])

    development = (
        meta["source_year"] <= DEV_END_YEAR
    )

    # Conservative purge near the train/test boundary.
    # Exact target end dates are unavailable in the source.
    meta["boundary_excluded"] = (
        (meta["source_year"] == DEV_END_YEAR)
        & (meta["Date"].dt.month >= 11)
    )

    meta["split"] = "test"

    meta.loc[development, "split"] = "excluded"

    dev_valid = (
        development
        & ~meta["boundary_excluded"]
        & meta["valid_R20"]
    )

    dev_idx = meta.index[
        dev_valid
    ].to_numpy(dtype=np.int64)

    rng = np.random.default_rng(split_seed)
    dev_idx = rng.permutation(dev_idx)

    n_train = int(len(dev_idx) * 0.70)

    train_idx = dev_idx[:n_train]
    val_idx = dev_idx[n_train:]

    meta.loc[train_idx, "split"] = "train"
    meta.loc[val_idx, "split"] = "val"

    # Leakage and split validation.
    train = meta.loc[meta["split"] == "train"]
    val = meta.loc[meta["split"] == "val"]
    test = meta.loc[meta["split"] == "test"]

    assert train["valid_R20"].all()
    assert val["valid_R20"].all()

    assert train["Date"].max() < test["Date"].min()
    assert val["Date"].max() < test["Date"].min()

    assert not set(train.index).intersection(val.index)
    assert not set(train.index).intersection(test.index)
    assert not set(val.index).intersection(test.index)

    return meta


# ============================================================
# 7. Main Dataset Construction
# ============================================================

def build(root, out, sampling_seed, split_seed):

    print("\n========== JKX STRATIFIED 2000 ==========")
    print(f"Source: {root.resolve()}")
    print(f"Output: {out.resolve()}")
    print(f"Sampling seed: {sampling_seed}")
    print(f"Split seed: {split_seed}")
    print(f"Stocks per month: {STOCKS_PER_MONTH:,}")
    print(f"Stocks per quintile: {STOCKS_PER_QUINTILE}")
    print("Test universe: ALL ELIGIBLE")
    print("Image storage: ORIGINAL MEMMAP")
    print("")

    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            f"Output directory already contains files: {out}"
        )

    all_rows = []
    all_audit = []
    yearly_audit = []

    for year in range(FIRST_YEAR, LAST_YEAR + 1):

        df = load_year(root, year)

        development = year <= DEV_END_YEAR

        year_blocks = []

        for date, group in df.groupby(
            "Date", sort=True
        ):

            selected, audit = select_month(
                group=group,
                date=date,
                seed=sampling_seed,
                development=development,
            )

            selected["period"] = (
                "development" if development else "test"
            )

            year_blocks.append(selected)
            all_audit.extend(audit)

        year_meta = pd.concat(
            year_blocks,
            ignore_index=True,
        )

        all_rows.append(year_meta)

        yearly_audit.append({
            "year": year,
            "period": (
                "development" if development else "test"
            ),
            "raw_rows": len(df),
            "eligible_rows": int(df["eligible"].sum()),
            "ineligible_rows": int(
                (~df["eligible"]).sum()
            ),
            "selected_rows": len(year_meta),
            "unique_stocks": int(
                year_meta["StockID"].nunique()
            ),
            "negative_cap_raw": int(
                (df["MarketCap"] < 0).sum()
            ),
        })

        print(
            f"[OK] {year} "
            f"raw={len(df):,} "
            f"eligible={int(df['eligible'].sum()):,} "
            f"selected={len(year_meta):,} "
            f"period={'DEV' if development else 'TEST'}",
            flush=True,
        )

        del df
        del year_meta

    # Consolidate metadata only.
    meta = pd.concat(
        all_rows,
        ignore_index=True,
    )

    del all_rows

    meta = meta.sort_values(
        ["Date", "StockID"],
        kind="stable",
    ).reset_index(drop=True)

    meta["sample_id"] = np.arange(
        len(meta), dtype=np.int64
    )

    if meta.duplicated(["Date", "StockID"]).any():
        raise RuntimeError(
            "Duplicate selected Date/StockID"
        )

    if meta.duplicated(
        ["source_year", "source_row"]
    ).any():
        raise RuntimeError(
            "Duplicate original image reference"
        )

    # Verify expected development sample counts.
    dev = meta.loc[
        meta["period"] == "development"
    ]

    expected_dev = (
        (DEV_END_YEAR - FIRST_YEAR + 1)
        * 12
        * STOCKS_PER_MONTH
    )

    assert len(dev) == expected_dev

    assert dev.groupby("Date").size().eq(
        STOCKS_PER_MONTH
    ).all()

    assert dev.groupby(
        ["Date", "size_quintile"]
    ).size().eq(STOCKS_PER_QUINTILE).all()

    meta = make_splits(meta, split_seed)

    # Verify every source index is within its original file.
    for year, group in meta.groupby("source_year"):

        _, image_path = source_paths(root, int(year))

        n_original = image_path.stat().st_size // PIXELS

        assert group["source_row"].min() >= 0
        assert group["source_row"].max() < n_original

    # Save manifests.
    out.mkdir(parents=True, exist_ok=True)

    meta_path = out / "metadata.parquet"

    meta.to_parquet(
        meta_path,
        index=False,
        compression="snappy",
    )

    pd.DataFrame(all_audit).to_csv(
        out / "monthly_audit.csv",
        index=False,
    )

    pd.DataFrame(yearly_audit).to_csv(
        out / "yearly_audit.csv",
        index=False,
    )

    # Compact split-specific manifests.
    for split in ["train", "val", "test", "excluded"]:

        part = meta.loc[
            meta["split"] == split
        ].copy()

        part.to_parquet(
            out / f"{split}.parquet",
            index=False,
            compression="snappy",
        )

    # Summary statistics.
    train = meta.loc[meta["split"] == "train"]
    val = meta.loc[meta["split"] == "val"]
    test = meta.loc[meta["split"] == "test"]

    excluded = meta.loc[
        meta["split"] == "excluded"
    ]

    summary = {
        "dataset": "JKX-Stratified-2000",
        "source": str(root),
        "first_year": FIRST_YEAR,
        "last_year": LAST_YEAR,
        "sampling_seed": sampling_seed,
        "split_seed": split_seed,
        "stocks_per_month_dev": STOCKS_PER_MONTH,
        "stocks_per_quintile_dev": STOCKS_PER_QUINTILE,
        "test_universe": "all_eligible",
        "image_shape": [1, HEIGHT, WIDTH],
        "image_dtype": "uint8",
        "image_storage": "original_dat_memmap",
        "market_cap_policy": "absolute_signed_cap",
        "training_target": "Ret_20d",
        "portfolio_target": "Ret_month",
        "split_method": "random_70_30",
        "boundary_purge": "2000-11 and 2000-12",
        "original_rows": int(
            sum(x["raw_rows"] for x in yearly_audit)
        ),
        "selected_rows": len(meta),
        "development_selected": expected_dev,
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test),
        "excluded_dev_rows": len(excluded),
        "boundary_excluded_rows": int(
            meta["boundary_excluded"].sum()
        ),
        "train_positive_ratio": float(
            train["label_R20"].mean()
        ),
        "val_positive_ratio": float(
            val["label_R20"].mean()
        ),
        "train_unique_stocks": int(
            train["StockID"].nunique()
        ),
        "test_unique_stocks": int(
            test["StockID"].nunique()
        ),
        "test_valid_R20": int(
            test["valid_R20"].sum()
        ),
        "test_valid_month": int(
            test["valid_month"].sum()
        ),
        "test_invalid_month": int(
            (~test["valid_month"]).sum()
        ),
        "test_months": int(
            test["Date"].nunique()
        ),
        "test_min_stocks_per_month": int(
            test.groupby("Date").size().min()
        ),
        "test_max_stocks_per_month": int(
            test.groupby("Date").size().max()
        ),
        "negative_cap_selected": int(
            (meta["MarketCap"] < 0).sum()
        ),
        "metadata_sha256": sha256_file(meta_path),
    }

    with open(
        out / "summary.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n========== DATASET SUMMARY ==========")
    print(json.dumps(summary, indent=2))

    print("\n========== SPLIT SUMMARY ==========")

    for name, part in [
        ("TRAIN", train),
        ("VAL", val),
        ("TEST", test),
        ("EXCLUDED", excluded),
    ]:

        print(
            f"{name:10s} "
            f"rows={len(part):,} "
            f"stocks={part['StockID'].nunique():,} "
            f"dates={part['Date'].nunique():,}"
        )

    print("\n[PASS] Image/label count verification")
    print("[PASS] Point-in-time universe selection")
    print("[PASS] Development quintile balance")
    print("[PASS] Full eligible test universe")
    print("[PASS] No duplicate sample references")
    print("[PASS] Train/test date separation")
    print("[PASS] Source image index verification")
    print(f"\n[SAVED] {out.resolve()}")


# ============================================================
# 8. CLI
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/raw/monthly_20d"),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "data/processed/jkx_stratified2000"
        ),
    )

    parser.add_argument(
        "--sampling-seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    build(
        root=args.root,
        out=args.out,
        sampling_seed=args.sampling_seed,
        split_seed=args.split_seed,
    )
