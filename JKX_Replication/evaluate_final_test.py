
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

import train_jkx as jkx
import evaluate_jkx as ev
import train_vit_benchmark as b
import train_dact as d
import train_dact_v2 as v2


# ============================================================
# 1. Frozen experiment configuration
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

V2_DIR = Path(
    "outputs/dact_v2_benchmark"
)

META_PATH = Path(
    "data/processed/jkx_stratified2000/metadata.parquet"
)

OUT_DIR = Path(
    "outputs/final_test_i20_r20_monthly"
)

SEEDS = [42, 43, 44, 45, 46]

YEARS = list(range(2001, 2020))
SPLITS = ["random", "temporal"]

TARGET = "Ret_month"

BATCH_SIZE = 256
EXPECTED_ROWS = 1403975
EXPECTED_MONTHS = 228

PRIMARY_MODEL = "DACTAttnPool"
PRIMARY_BASELINE = "JKX"

NW_LAGS = 3
BOOTSTRAP_BLOCK = 6
BOOTSTRAP_REPEATS = 5000
BOOTSTRAP_SEED = 2026

RANDOM_SPECS = {
    "JKX": (
        "jkx_original", JKX_DIR
    ),
    "JKXTuned": (
        "jkx_tuned", DACT_DIR / "jkx_tuned"
    ),
    "Vanilla": (
        "vanilla_vit", VIT_DIR / "vanilla_vit"
    ),
    "DayViT": (
        "day_aligned_vit", VIT_DIR / "day_aligned_vit"
    ),
    "DACTMLP": (
        "dact_mlp", DACT_DIR / "dact_mlp"
    ),
    "DACT": (
        "dact", DACT_DIR / "dact"
    ),
    "DACTResidual": (
        "dact_residual", DACT_DIR / "dact_residual"
    ),
    "DACTFlat": (
        "dact_flat", V2_DIR / "random/dact_flat"
    ),
    "DACTAttnPool": (
        "dact_attnpool", V2_DIR / "random/dact_attnpool"
    ),
    "DualBranch": (
        "dual_branch", V2_DIR / "random/dual_branch"
    ),
    "DualBranchAux": (
        "dual_branch_aux", V2_DIR / "random/dual_branch_aux"
    ),
}

TEMPORAL_SPECS = {
    name: (
        arch,
        V2_DIR / "temporal" / arch,
    )
    for name, (arch, _) in RANDOM_SPECS.items()
    if name not in [
        "DACTMLP",
        "DACTResidual",
    ]
}

SPECS = {
    "random": RANDOM_SPECS,
    "temporal": TEMPORAL_SPECS,
}

ENSEMBLE_GROUPS = {
    "JKX+Vanilla": [
        "JKX", "Vanilla"
    ],
    "JKX+DayViT": [
        "JKX", "DayViT"
    ],
    "Baseline3": [
        "JKX", "Vanilla", "DayViT"
    ],
    "Core4": [
        "JKX", "Vanilla", "DayViT", "DACT"
    ],
}

STAT_COMPARISONS = [
    "JKX",
    "JKXTuned",
    "Vanilla",
    "DayViT",
    "DACT",
    "DACTMLP",
    "DACTFlat",
    "DACTResidual",
    "DualBranch",
    "DualBranchAux",
    "JKX+DayViT__PROB",
    "Baseline3__PROB",
    "Core4__PROB",
    "Core4__RANK",
]

MAIN_PLOT_MODELS = [
    "JKX",
    "JKXTuned",
    "Vanilla",
    "DayViT",
    "DACT",
    "DACTAttnPool",
    "DualBranch",
    "Baseline3__PROB",
    "Core4__PROB",
]


# ============================================================
# 2. File utilities
# ============================================================

def file_hash(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def save_json(obj, path):

    path = Path(path)
    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    tmp = path.with_suffix(".tmp")

    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(
            obj, f,
            indent=2,
            allow_nan=False,
        )

    tmp.replace(path)


def load_json(path):

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_parquet(df, path):

    path = Path(path)
    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    tmp = path.with_suffix(".tmp.parquet")

    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def checkpoint_path(split, name, seed):

    _, model_dir = SPECS[split][name]

    return (
        model_dir
        / f"seed_{seed}"
        / "best_model.pt"
    )


def load_checkpoint(path):

    return torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )


# ============================================================
# 3. Development split verification
# ============================================================

def development_info(split):

    if split == "random":
        root = JKX_DIR
    else:
        root = V2_DIR / "temporal/dataset"

    norm = load_json(
        root / "normalization.json"
    )

    assert norm["target"] == TARGET
    assert norm["std"] > 0

    train_path = (
        root / "train_manifest.parquet"
    )

    val_path = (
        root / "val_manifest.parquet"
    )

    train = pd.read_parquet(
        train_path,
        columns=["Date", "sample_id"],
    )

    val = pd.read_parquet(
        val_path,
        columns=["Date", "sample_id"],
    )

    train["Date"] = pd.to_datetime(
        train["Date"]
    )

    val["Date"] = pd.to_datetime(
        val["Date"]
    )

    assert not set(
        train["sample_id"]
    ).intersection(
        val["sample_id"]
    )

    assert (
        train["Date"].max()
        < pd.Timestamp("2000-11-01")
    )

    assert (
        val["Date"].max()
        < pd.Timestamp("2000-11-01")
    )

    if split == "temporal":

        assert (
            train["Date"].max()
            < pd.Timestamp("1998-12-01")
        )

        assert (
            val["Date"].min()
            >= pd.Timestamp("1999-01-01")
        )

    return {
        "mean": float(norm["mean"]),
        "std": float(norm["std"]),
        "train_hash": file_hash(train_path),
        "val_hash": file_hash(val_path),
        "train_rows": len(train),
        "val_rows": len(val),
        "train_start": str(
            train["Date"].min().date()
        ),
        "train_end": str(
            train["Date"].max().date()
        ),
        "val_start": str(
            val["Date"].min().date()
        ),
        "val_end": str(
            val["Date"].max().date()
        ),
    }


# ============================================================
# 4. Verify checkpoints and freeze protocol
# ============================================================

def verify_checkpoint(
    checkpoint,
    split,
    name,
    seed,
    dev,
):

    arch, _ = SPECS[split][name]

    assert checkpoint["seed"] == seed
    assert checkpoint["target"] == TARGET

    expected_params = v2.MODEL_PARAMS[arch]

    assert (
        checkpoint["params"] == expected_params
    )

    assert math.isclose(
        checkpoint["mean"],
        dev["mean"],
        rel_tol=0,
        abs_tol=1e-8,
    )

    assert math.isclose(
        checkpoint["std"],
        dev["std"],
        rel_tol=0,
        abs_tol=1e-8,
    )

    # Original JKX checkpoint uses a different
    # metadata format from the later models.
    if split == "random" and name == "JKX":

        assert checkpoint["split_seed"] == 42

        assert list(
            checkpoint["input_shape"]
        ) == [1, 64, 60]

    else:

        assert checkpoint["model"] == arch

        assert (
            checkpoint["train_hash"]
            == dev["train_hash"]
        )

        assert (
            checkpoint["val_hash"]
            == dev["val_hash"]
        )

    assert 1 <= checkpoint["best_epoch"] <= 50

    assert "model_state_dict" in checkpoint


def freeze_protocol():

    print(
        "\n========== PRE-FLIGHT =========="
    )

    b.HEAD_DROPOUT = 0.1

    dev_infos = {}
    checkpoints = {}

    for split in SPLITS:

        dev = development_info(split)
        dev_infos[split] = dev

        for name, (arch, _) in SPECS[split].items():

            # Verify architecture using actual local code.
            model, params = v2.create_model(arch)

            model.eval()

            with torch.inference_mode():

                logits = model(
                    torch.zeros(1, 1, 64, 60)
                )

            assert logits.shape == (1, 2)
            assert torch.isfinite(logits).all()

            for seed in SEEDS:

                path = checkpoint_path(
                    split, name, seed
                )

                checkpoint = load_checkpoint(path)

                verify_checkpoint(
                    checkpoint,
                    split,
                    name,
                    seed,
                    dev,
                )

                # Strict architecture/weight verification.
                model.load_state_dict(
                    checkpoint["model_state_dict"],
                    strict=True,
                )

                key = f"{split}/{name}/{seed}"

                checkpoints[key] = {
                    "path": str(path),
                    "sha256": file_hash(path),
                    "params": params,
                    "best_epoch": int(
                        checkpoint["best_epoch"]
                    ),
                }

                del checkpoint

            del model

            print(
                f"[PASS] {split:8s} "
                f"{name:18s} "
                f"seeds=5 params={params:,}"
            )

    assert len(checkpoints) == 100

    code_hashes = {
        str(Path(module.__file__).name):
        file_hash(module.__file__)
        for module in [jkx, ev, b, d, v2]
    }

    code_hashes[
        Path(__file__).name
    ] = file_hash(__file__)

    protocol = {
        "version": "final_test_v1",
        "primary_split": "random",
        "robustness_split": "temporal",
        "primary_model": PRIMARY_MODEL,
        "primary_baseline": PRIMARY_BASELINE,
        "primary_metric": "monthly_spearman_ic",
        "years": YEARS,
        "seeds": SEEDS,
        "target": TARGET,
        "batch_size": BATCH_SIZE,
        "training": False,
        "data_scaling": False,
        "transaction_cost": 0.0,
        "ensemble_groups": ENSEMBLE_GROUPS,
        "ensemble_methods": ["PROB", "RANK"],
        "missing_returns": (
            "rank_full_universe_then_evaluate_observed"
        ),
        "newey_west_lags": NW_LAGS,
        "bootstrap_block": BOOTSTRAP_BLOCK,
        "bootstrap_repeats": BOOTSTRAP_REPEATS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "stat_comparisons": STAT_COMPARISONS,
        "metadata_sha256": file_hash(META_PATH),
        "development": dev_infos,
        "checkpoints": checkpoints,
        "code_sha256": code_hashes,
        "torch_version": str(torch.__version__),
    }

    path = OUT_DIR / "frozen_protocol.json"

    if path.exists():

        if load_json(path) != protocol:

            raise RuntimeError(
                "Frozen protocol mismatch. "
                "Do not overwrite previous test results."
            )

    else:

        save_json(protocol, path)

    print(
        "[PASS] All 100 checkpoints verified"
    )

    print(
        "[PASS] Evaluation protocol frozen"
    )

    print(
        f"[SAVED] {path}"
    )

    return protocol


# ============================================================
# 5. Load full eligible test universe
# ============================================================

def load_test_metadata():

    print(
        "\n========== TEST DATASET =========="
    )

    meta = pd.read_parquet(
        META_PATH,
        filters=[
            ("period", "==", "test")
        ],
    )

    meta["Date"] = pd.to_datetime(
        meta["Date"]
    )

    meta = meta.sort_values(
        ["Date", "StockID"],
        kind="stable",
    ).reset_index(drop=True)

    assert len(meta) == EXPECTED_ROWS, (
        f"Unexpected test size: {len(meta):,}"
    )

    assert (
        meta["Date"].nunique()
        == EXPECTED_MONTHS
    )

    assert sorted(
        meta["Date"].dt.year.unique()
    ) == YEARS

    assert (
        meta["source_year"]
        == meta["Date"].dt.year
    ).all()

    assert not meta[
        "sample_id"
    ].duplicated().any()

    assert not meta.duplicated(
        ["Date", "StockID"]
    ).any()

    meta["cap_abs"] = (
        meta["MarketCap"].abs()
    )

    assert np.isfinite(
        meta["cap_abs"]
    ).all()

    assert meta["cap_abs"].gt(0).all()

    assert meta[
        "size_quintile"
    ].isin([1, 2, 3, 4, 5]).all()

    returns = meta[TARGET].to_numpy(
        dtype=np.float64
    )

    # IMPORTANT:
    # Keep invalid-return stocks in inference universe.
    valid = (
        np.isfinite(returns)
        & (returns >= -1.0)
    )

    meta["valid_return"] = valid

    meta["label"] = np.where(
        valid,
        (returns > 0).astype(np.int64),
        -1,
    )

    audit = (
        meta.groupby("Date")
        .agg(
            eligible=("sample_id", "size"),
            valid=("valid_return", "sum"),
        )
        .reset_index()
    )

    audit["missing"] = (
        audit["eligible"] - audit["valid"]
    )

    audit["missing_ratio"] = (
        audit["missing"] / audit["eligible"]
    )

    audit.to_csv(
        OUT_DIR / "test_universe_audit.csv",
        index=False,
    )

    print(
        f"Period: {meta['Date'].min().date()} "
        f"~ {meta['Date'].max().date()}"
    )

    print(
        f"All eligible: {len(meta):,}"
    )

    print(
        f"Valid outcomes: {valid.sum():,}"
    )

    print(
        f"Missing outcomes: {(~valid).sum():,}"
    )

    print(
        f"Months: {meta['Date'].nunique()}"
    )

    print(
        "[PASS] No future-return filter "
        "applied to inference universe"
    )

    return meta


# ============================================================
# 6. Inference for one seed
# ============================================================

@torch.inference_mode()
def predict_seed(
    split,
    name,
    seed,
    images,
    protocol,
    device,
):

    arch, _ = SPECS[split][name]

    path = checkpoint_path(
        split, name, seed
    )

    checkpoint = load_checkpoint(path)

    dev = protocol["development"][split]

    verify_checkpoint(
        checkpoint,
        split,
        name,
        seed,
        dev,
    )

    model, _ = v2.create_model(arch)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device)
    model.eval()

    mean = float(checkpoint["mean"])
    std = float(checkpoint["std"])

    n = len(images)

    scores = np.empty(
        n, dtype=np.float32
    )

    attention_sum = None
    attention_count = 0
    handle = None

    # Collect actual learned temporal pooling weights.
    if name == PRIMARY_MODEL:

        attention_sum = torch.zeros(
            20,
            device=device,
            dtype=torch.float64,
        )

        def attention_hook(
            module, inputs, output
        ):

            nonlocal attention_count

            weights = torch.softmax(
                output.squeeze(-1),
                dim=1,
            )

            attention_sum.add_(
                weights.sum(
                    dim=0,
                    dtype=torch.float64,
                )
            )

            attention_count += weights.shape[0]

        handle = model.attn_pool.register_forward_hook(
            attention_hook
        )

    # Time includes batch transfer, normalization,
    # forward and transfer of probabilities to CPU.
    torch.cuda.synchronize()
    start = time.perf_counter()

    try:

        for lo in range(0, n, BATCH_SIZE):

            hi = min(
                lo + BATCH_SIZE, n
            )

            x = torch.from_numpy(
                images[lo:hi]
            )

            x = x.to(
                device=device,
                dtype=torch.float32,
            )

            x = (
                x / 255.0 - mean
            ) / std

            logits = model(x)

            prob = torch.softmax(
                logits,
                dim=1,
            )[:, 1]

            scores[lo:hi] = (
                prob.cpu().numpy()
            )

        torch.cuda.synchronize()

        elapsed = (
            time.perf_counter() - start
        )

    finally:

        if handle is not None:
            handle.remove()

    assert np.isfinite(scores).all()

    assert (
        (scores >= 0) & (scores <= 1)
    ).all()

    attention = None

    if attention_sum is not None:

        assert attention_count == n

        attention = (
            attention_sum.cpu().numpy()
            / attention_count
        )

        np.testing.assert_allclose(
            attention.sum(),
            1.0,
            atol=1e-6,
        )

        attention = attention.tolist()

    info = {
        "split": split,
        "model": name,
        "seed": seed,
        "samples": n,
        "seconds": float(elapsed),
        "ms_per_image": (
            1000 * elapsed / n
        ),
        "attention": attention,
    }

    del model
    del checkpoint

    return scores, info


# ============================================================
# 7. Yearly prediction cache
# ============================================================

def cache_paths(split, year):

    root = (
        OUT_DIR / split / "yearly_predictions"
    )

    return (
        root / f"{year}.parquet",
        root / f"{year}_inference.json",
    )


def validate_cache(
    split,
    year,
    year_meta,
):

    path, info_path = cache_paths(
        split, year
    )

    if not (
        path.exists() and info_path.exists()
    ):
        return False

    frame = pd.read_parquet(path)
    info = load_json(info_path)

    assert info["year"] == year
    assert info["split"] == split

    assert (
        info["parquet_sha256"]
        == file_hash(path)
    )

    assert (
        len(info["timings"])
        == len(SPECS[split]) * len(SEEDS)
    )

    np.testing.assert_array_equal(
        frame["sample_id"].to_numpy(),
        year_meta["sample_id"].to_numpy(),
    )

    for name in SPECS[split]:

        seed_columns = [
            f"{name}_seed{s}"
            for s in SEEDS
        ]

        seeds = frame[
            seed_columns
        ].to_numpy(dtype=np.float64)

        scores = frame[
            name
        ].to_numpy(dtype=np.float64)

        assert np.isfinite(seeds).all()

        assert (
            (seeds >= 0) & (seeds <= 1)
        ).all()

        np.testing.assert_allclose(
            scores,
            seeds.mean(axis=1),
            atol=1e-8,
            rtol=1e-7,
        )

    return True


def infer_year(
    split,
    year,
    year_meta,
    images,
    protocol,
    device,
):

    print(
        f"\n========== INFERENCE "
        f"{split.upper()} {year} =========="
    )

    columns = {
        "sample_id": (
            year_meta["sample_id"].to_numpy()
        ),
    }

    timings = []

    for name in SPECS[split]:

        seed_predictions = []

        for seed in SEEDS:

            scores, info = predict_seed(
                split,
                name,
                seed,
                images,
                protocol,
                device,
            )

            columns[
                f"{name}_seed{seed}"
            ] = scores

            seed_predictions.append(
                scores.astype(np.float64)
            )

            timings.append(info)

            print(
                f"[INFER] year={year} "
                f"split={split} "
                f"model={name} "
                f"seed={seed} "
                f"n={len(scores):,} "
                f"time={info['seconds']:.2f}s",
                flush=True,
            )

        columns[name] = np.mean(
            seed_predictions,
            axis=0,
        )

    frame = pd.DataFrame(columns)

    path, info_path = cache_paths(
        split, year
    )

    save_parquet(frame, path)

    save_json({
        "split": split,
        "year": year,
        "parquet_sha256": file_hash(path),
        "timings": timings,
    }, info_path)

    print(
        f"[COMPLETE] {split} {year} "
        f"models={len(SPECS[split])}"
    )

    print(f"[SAVED] {path}")


def run_inference(
    meta,
    protocol,
    device,
    splits,
):

    for year in YEARS:

        year_meta = meta.loc[
            meta["Date"].dt.year == year
        ].reset_index(drop=True)

        pending = []

        for split in splits:

            if validate_cache(
                split, year, year_meta
            ):

                print(
                    f"[SKIP] {split} {year} "
                    "cached predictions verified"
                )

            else:

                pending.append(split)

        if not pending:
            continue

        # Load only one year's images.
        images = jkx.load_images(
            year_meta,
            f"TEST {year}",
        )

        assert images.shape == (
            len(year_meta), 1, 64, 60
        )

        assert images.dtype == np.uint8

        for split in pending:

            infer_year(
                split,
                year,
                year_meta,
                images,
                protocol,
                device,
            )

        del images

        torch.cuda.empty_cache()


# ============================================================
# 8. Load completed test predictions
# ============================================================

def load_predictions(split, meta):

    frames = []
    timings = []

    for year in YEARS:

        year_meta = meta.loc[
            meta["Date"].dt.year == year
        ].reset_index(drop=True)

        if not validate_cache(
            split, year, year_meta
        ):

            raise RuntimeError(
                f"Inference not complete: "
                f"{split} {year}"
            )

        path, info_path = cache_paths(
            split, year
        )

        # Keep seed scores in yearly files.
        # Load only the ensemble columns for evaluation.
        frame = pd.read_parquet(
            path,
            columns=[
                "sample_id",
                *SPECS[split].keys(),
            ],
        )

        frames.append(frame)

        for info in load_json(
            info_path
        )["timings"]:

            info["year"] = year
            timings.append(info)

    predictions = pd.concat(
        frames,
        ignore_index=True,
    )

    np.testing.assert_array_equal(
        predictions["sample_id"].to_numpy(),
        meta["sample_id"].to_numpy(),
    )

    predictions = predictions.drop(
        columns="sample_id"
    )

    assert len(predictions) == len(meta)

    return predictions, timings


# ============================================================
# 9. Prespecified ensemble candidates
# ============================================================

def build_candidates(
    split,
    meta,
    predictions,
):

    candidates = {}

    for name in predictions:

        candidates[name] = {
            "scores": predictions[
                name
            ].to_numpy(),
            "members": [name],
            "method": "Individual",
        }

    # Ranking must use the full eligible universe,
    # including stocks with unavailable future returns.
    dates = meta["Date"]

    ranks = predictions.groupby(
        dates,
        sort=False,
    ).rank(method="average")

    counts = meta.groupby(
        "Date",
        sort=False,
    )["sample_id"].transform("size")

    ranks = ranks.sub(0.5).div(
        counts,
        axis=0,
    )

    for group, members in ENSEMBLE_GROUPS.items():

        for method, frame in [
            ("PROB", predictions),
            ("RANK", ranks),
        ]:

            name = f"{group}__{method}"

            candidates[name] = {
                "scores": frame[
                    members
                ].mean(axis=1).to_numpy(),
                "members": members,
                "method": method,
            }

    expected = (
        19 if split == "random" else 17
    )

    assert len(candidates) == expected

    return candidates


# ============================================================
# 10. Portfolio formation with missing outcomes
# ============================================================

def weighted_return(
    returns,
    caps,
    valid,
    mask,
    weight,
):

    selected = mask & valid

    if not selected.any():
        return np.nan

    if weight == "EW":

        return float(
            returns[selected].mean()
        )

    return float(
        np.average(
            returns[selected],
            weights=caps[selected],
        )
    )


def evaluate_full_universe_portfolio(
    meta,
    scores,
    name,
):

    rows = []
    audit_rows = []
    skipped = []

    # Index positions remain aligned with full scores.
    for date, positions in meta.groupby(
        "Date", sort=True
    ).indices.items():

        group = meta.iloc[positions]

        p = scores[positions]

        returns = group[TARGET].to_numpy(
            dtype=np.float64
        )

        caps = group["cap_abs"].to_numpy(
            dtype=np.float64
        )

        valid = group[
            "valid_return"
        ].to_numpy(dtype=bool)

        n = len(group)

        # Decile cutpoints determined BEFORE
        # using valid future outcome information.
        cuts = np.percentile(
            p,
            np.arange(0, 101, 10),
        )

        if cuts[1] == cuts[-2]:

            skipped.append({
                "model": name,
                "Date": date,
                "reason": "degenerate_cutpoints",
            })

            continue

        # D1: [min, p10]
        # Other deciles: (lower, upper]
        decile = np.searchsorted(
            cuts[1:-1],
            p,
            side="left",
        ) + 1

        masks = [
            decile == q
            for q in range(1, 11)
        ]

        for q, mask in enumerate(
            masks, start=1
        ):

            total = int(mask.sum())

            observed = int(
                (mask & valid).sum()
            )

            audit_rows.append({
                "model": name,
                "Date": date,
                "decile": q,
                "selected": total,
                "observed": observed,
                "missing": total - observed,
                "coverage": (
                    observed / total
                    if total else np.nan
                ),
                "selected_cap": float(
                    caps[mask].sum()
                ),
                "observed_cap": float(
                    caps[mask & valid].sum()
                ),
            })

        if any(
            not (m & valid).any()
            for m in masks
        ):

            skipped.append({
                "model": name,
                "Date": date,
                "reason": "empty_or_unobserved_decile",
            })

            continue

        for weight in ["EW", "VW"]:

            decile_returns = [
                weighted_return(
                    returns,
                    caps,
                    valid,
                    mask,
                    weight,
                )
                for mask in masks
            ]

            market = weighted_return(
                returns,
                caps,
                valid,
                np.ones(n, dtype=bool),
                weight,
            )

            bottom = decile_returns[0]
            top = decile_returns[-1]

            row = {
                "model": name,
                "Date": date,
                "weight": weight,
                "n_eligible": n,
                "n_observed": int(valid.sum()),
                "market": market,
                "top10": top,
                "bottom10": bottom,
                "top10_excess": top - market,
                "hl": top - bottom,
            }

            for q, value in enumerate(
                decile_returns, start=1
            ):

                row[f"D{q}"] = value

            rows.append(row)

    return (
        pd.DataFrame(rows),
        pd.DataFrame(audit_rows),
        pd.DataFrame(skipped),
    )


# ============================================================
# 11. Portfolio summary and risk metrics
# ============================================================

def annual_stats(values):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    annual_return = (
        values.mean() * 12
    )

    annual_vol = (
        values.std(ddof=1) * np.sqrt(12)
        if len(values) > 1 else np.nan
    )

    sharpe = (
        annual_return / annual_vol
        if annual_vol > 0 else np.nan
    )

    return (
        annual_return,
        annual_vol,
        sharpe,
    )


def max_drawdown(values):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    # Synthetic compounded return index.
    # Undefined if wealth reaches zero or below.
    if np.any(1 + values <= 0):
        return np.nan

    wealth = np.r_[
        1.0,
        np.cumprod(1 + values),
    ]

    peak = np.maximum.accumulate(
        wealth
    )

    drawdown = (
        wealth / peak - 1.0
    )

    return float(
        drawdown.min()
    )


def summarize_portfolio(portfolio):

    summary_rows = []
    decile_rows = []

    for (name, weight), group in portfolio.groupby(
        ["model", "weight"]
    ):

        group = group.sort_values("Date")

        ann_ret, ann_vol, sharpe = annual_stats(
            group["hl"]
        )

        summary_rows.append({
            "model": name,
            "weight": weight,
            "months": len(group),

            "top10_monthly": group["top10"].mean(),
            "bottom10_monthly": group["bottom10"].mean(),
            "market_monthly": group["market"].mean(),

            "top10_excess_monthly": (
                group["top10_excess"].mean()
            ),

            "hl_monthly": group["hl"].mean(),
            "hl_annual_return": ann_ret,
            "hl_annual_vol": ann_vol,
            "hl_sharpe": sharpe,

            "top10_max_drawdown": max_drawdown(
                group["top10"]
            ),

            "market_max_drawdown": max_drawdown(
                group["market"]
            ),

            "hl_synthetic_max_drawdown": max_drawdown(
                group["hl"]
            ) if len(group) == EXPECTED_MONTHS else np.nan,
        })

        for q in range(1, 11):

            values = group[f"D{q}"]

            r, v, sr = annual_stats(
                values
            )

            decile_rows.append({
                "model": name,
                "weight": weight,
                "decile": q,
                "monthly_mean": values.mean(),
                "annual_return": r,
                "annual_vol": v,
                "sharpe": sr,
            })

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(decile_rows),
    )


# ============================================================
# 12. Evaluate all candidates
# ============================================================

def evaluate_split(
    split,
    meta,
    candidates,
):

    out = OUT_DIR / split

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Classification and observed-outcome ranking.
    # Do not use this subset for portfolio formation.
    valid = meta[
        "valid_return"
    ].to_numpy(dtype=bool)

    observed_meta = meta.loc[
        valid
    ].reset_index(drop=True)

    rows = []
    monthly_tables = []
    size_tables = []
    portfolio_tables = []
    audit_tables = []
    skipped_tables = []

    for name, candidate in candidates.items():

        scores = candidate["scores"]

        observed_scores = scores[valid]

        method = candidate["method"]

        if method == "RANK":

            classification = {
                "model": name,
                "loss": np.nan,
                "accuracy": np.nan,
                "balanced_accuracy": np.nan,
                "macro_f1": np.nan,
                "auroc": np.nan,
                "mcc": np.nan,
            }

        else:

            classification = (
                ev.evaluate_classification(
                    observed_meta,
                    observed_scores,
                    name,
                )
            )

        monthly, size = (
            ev.evaluate_monthly_ranking(
                observed_meta,
                observed_scores,
                name,
            )
        )

        ranking = ev.summarize_ranking(
            monthly
        ).iloc[0]

        portfolio, audit, skipped = (
            evaluate_full_universe_portfolio(
                meta,
                scores,
                name,
            )
        )

        members = candidate["members"]

        params = sum(
            v2.MODEL_PARAMS[
                SPECS[split][m][0]
            ]
            for m in members
        )

        row = dict(classification)

        row.update(
            ranking.to_dict()
        )

        row.update({
            "model": name,
            "split": split,
            "method": method,
            "members": "+".join(members),
            "params": params,
            "inference_params_5seed": (
                params * len(SEEDS)
            ),
            "n_eligible": len(meta),
            "n_observed": len(observed_meta),
        })

        rows.append(row)
        monthly_tables.append(monthly)
        size_tables.append(size)
        portfolio_tables.append(portfolio)
        audit_tables.append(audit)
        skipped_tables.append(skipped)

        print(
            f"[EVAL] {split:8s} "
            f"{name:25s} "
            f"IC={ranking['rank_ic']:+.6f} "
            f"NDCG={ranking['ndcg_10pct']:.6f}"
        )

    comparison = pd.DataFrame(rows)

    monthly = pd.concat(
        monthly_tables,
        ignore_index=True,
    )

    size = pd.concat(
        size_tables,
        ignore_index=True,
    )

    portfolio = pd.concat(
        portfolio_tables,
        ignore_index=True,
    )

    audit = pd.concat(
        audit_tables,
        ignore_index=True,
    )

    skipped = pd.concat(
        skipped_tables,
        ignore_index=True,
    )

    p_summary, deciles = summarize_portfolio(
        portfolio
    )

    # Merge portfolio performance into benchmark.
    for weight in ["EW", "VW"]:

        p = p_summary.loc[
            p_summary["weight"] == weight
        ].drop(columns="weight")

        p = p.rename(columns={
            c: f"{weight}_{c}"
            for c in p.columns
            if c != "model"
        })

        comparison = comparison.merge(
            p,
            on="model",
            how="left",
            validate="one_to_one",
        )

    size_summary = ev.summarize_size(
        size
    )

    monthly["Date"] = pd.to_datetime(
        monthly["Date"]
    )

    portfolio["Date"] = pd.to_datetime(
        portfolio["Date"]
    )

    yearly_ic = (
        monthly.assign(
            year=monthly["Date"].dt.year
        )
        .groupby(["model", "year"])
        .agg(
            months=("rank_ic", "count"),
            rank_ic=("rank_ic", "mean"),
            rank_ic_std=("rank_ic", "std"),
            ndcg_10pct=("ndcg_10pct", "mean"),
        )
        .reset_index()
    )

    yearly_portfolio = (
        portfolio.assign(
            year=portfolio["Date"].dt.year
        )
        .groupby(
            ["model", "weight", "year"]
        )
        .agg(
            months=("hl", "size"),
            hl_monthly=("hl", "mean"),
            hl_std=("hl", "std"),
            top10_excess=("top10_excess", "mean"),
        )
        .reset_index()
    )

    yearly_portfolio["hl_sharpe"] = (
        np.sqrt(12)
        * yearly_portfolio["hl_monthly"]
        / yearly_portfolio["hl_std"].replace(
            0, np.nan
        )
    )

    tables = {
        "benchmark_comparison": comparison,
        "monthly_ranking": monthly,
        "monthly_portfolio": portfolio,
        "portfolio_summary": p_summary,
        "decile_summary": deciles,
        "yearly_ranking": yearly_ic,
        "yearly_portfolio": yearly_portfolio,
        "size_quintile_summary": size_summary,
        "size_quintile_monthly": size,
        "portfolio_coverage": audit,
        "skipped_months": skipped,
    }

    for name, frame in tables.items():

        frame.to_csv(
            out / f"{name}.csv",
            index=False,
        )

    return tables


# ============================================================
# 13. Statistical tests
# ============================================================

def newey_west_mean_test(
    values,
    lags=NW_LAGS,
):

    x = np.asarray(
        values,
        dtype=np.float64,
    )

    n = len(x)

    mean = x.mean()
    centered = x - mean

    long_run_var = (
        np.dot(centered, centered) / n
    )

    for lag in range(
        1, min(lags, n - 1) + 1
    ):

        weight = (
            1 - lag / (lags + 1)
        )

        gamma = np.dot(
            centered[lag:],
            centered[:-lag],
        ) / n

        long_run_var += (
            2 * weight * gamma
        )

    variance = max(
        long_run_var, 0.0
    ) / n

    se = np.sqrt(variance)

    if se <= 0:

        return {
            "nw_se": np.nan,
            "nw_z": np.nan,
            "nw_p": np.nan,
            "nw_ci_low": np.nan,
            "nw_ci_high": np.nan,
        }

    z = mean / se

    p = math.erfc(
        abs(z) / np.sqrt(2)
    )

    return {
        "nw_se": se,
        "nw_z": z,
        "nw_p": p,
        "nw_ci_low": mean - 1.96 * se,
        "nw_ci_high": mean + 1.96 * se,
    }


def circular_block_bootstrap(values):

    x = np.asarray(
        values,
        dtype=np.float64,
    )

    n = len(x)

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    n_blocks = math.ceil(
        n / BOOTSTRAP_BLOCK
    )

    starts = rng.integers(
        0,
        n,
        size=(
            BOOTSTRAP_REPEATS,
            n_blocks,
        ),
    )

    offsets = np.arange(
        BOOTSTRAP_BLOCK
    )

    indices = (
        starts[..., None] + offsets
    ) % n

    indices = indices.reshape(
        BOOTSTRAP_REPEATS,
        -1,
    )[:, :n]

    means = x[indices].mean(
        axis=1
    )

    low, high = np.percentile(
        means,
        [2.5, 97.5],
    )

    return {
        "bootstrap_ci_low": low,
        "bootstrap_ci_high": high,
    }


def statistical_analysis(
    split,
    monthly,
):

    pivot = monthly.pivot(
        index="Date",
        columns="model",
        values="rank_ic",
    ).sort_index()

    rows = []

    for baseline in STAT_COMPARISONS:

        if baseline not in pivot:
            continue

        paired = pivot[[
            PRIMARY_MODEL,
            baseline,
        ]].dropna()

        delta = (
            paired[PRIMARY_MODEL]
            - paired[baseline]
        ).to_numpy()

        row = {
            "split": split,
            "proposed": PRIMARY_MODEL,
            "baseline": baseline,
            "months": len(delta),

            "primary_comparison": (
                split == "random"
                and baseline == PRIMARY_BASELINE
            ),

            "proposed_ic": (
                paired[PRIMARY_MODEL].mean()
            ),

            "baseline_ic": (
                paired[baseline].mean()
            ),

            "mean_delta_ic": delta.mean(),

            "win_month_ratio": (
                (delta > 0).mean()
            ),
        }

        # Use complete monthly series for
        # HAC and circular block bootstrap.
        if len(delta) == EXPECTED_MONTHS:

            row.update(
                newey_west_mean_test(delta)
            )

            row.update(
                circular_block_bootstrap(delta)
            )

        else:

            print(
                f"[WARNING] Incomplete IC series: "
                f"{split}/{baseline}"
            )

        rows.append(row)

    result = pd.DataFrame(rows)

    result.to_csv(
        OUT_DIR / split / "statistical_tests.csv",
        index=False,
    )

    return result


# ============================================================
# 14. Inference speed and attention analysis
# ============================================================

def analyze_inference(
    split,
    timings,
):

    rows = []
    attention_rows = []

    for info in timings:

        attention = info["attention"]

        row = {
            k: value
            for k, value in info.items()
            if k != "attention"
        }

        rows.append(row)

        if attention is not None:

            for day, value in enumerate(
                attention,
                start=1,
            ):

                attention_rows.append({
                    "year": info["year"],
                    "seed": info["seed"],
                    "day": day,
                    "samples": info["samples"],
                    "attention": value,
                })

    frame = pd.DataFrame(rows)

    frame.to_csv(
        OUT_DIR / split / "inference_timings.csv",
        index=False,
    )

    speed = (
        frame.groupby("model")
        .agg(
            seconds=("seconds", "sum"),
            processed_images=("samples", "sum"),
        )
        .reset_index()
    )

    speed["ms_per_image_per_seed"] = (
        1000
        * speed["seconds"]
        / speed["processed_images"]
    )

    speed["ms_per_image_5seed"] = (
        5 * speed["ms_per_image_per_seed"]
    )

    speed.to_csv(
        OUT_DIR / split / "inference_summary.csv",
        index=False,
    )

    attention = pd.DataFrame(
        attention_rows
    )

    attention["weighted_attention"] = (
        attention["attention"]
        * attention["samples"]
    )

    mean_attention = (
        attention.groupby("day")
        .agg(
            weight_sum=(
                "weighted_attention", "sum"
            ),
            samples=("samples", "sum"),
        )
        .reset_index()
    )

    mean_attention["attention"] = (
        mean_attention["weight_sum"]
        / mean_attention["samples"]
    )

    attention.to_csv(
        OUT_DIR / split / "attention_by_year_seed.csv",
        index=False,
    )

    mean_attention.to_csv(
        OUT_DIR / split / "attention_mean.csv",
        index=False,
    )

    return speed, attention, mean_attention


# ============================================================
# 15. Publication-ready figures
# ============================================================

def make_figures(
    split,
    tables,
    attention,
    mean_attention,
):

    fig_dir = OUT_DIR / split / "figures"

    fig_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 120,
    })

    comparison = tables[
        "benchmark_comparison"
    ]

    monthly = tables[
        "monthly_ranking"
    ]

    portfolio = tables[
        "monthly_portfolio"
    ]

    yearly = tables[
        "yearly_ranking"
    ]

    deciles = tables[
        "decile_summary"
    ]

    size = tables[
        "size_quintile_summary"
    ]

    models = [
        m for m in MAIN_PLOT_MODELS
        if m in comparison["model"].values
    ]

    def finish(fig, name):

        fig.tight_layout()

        fig.savefig(
            fig_dir / f"{name}.png",
            dpi=300,
            bbox_inches="tight",
        )

        fig.savefig(
            fig_dir / f"{name}.pdf",
            bbox_inches="tight",
        )

        plt.close(fig)

    # --------------------------------------------------------
    # Figure 1: Rank IC benchmark
    # --------------------------------------------------------

    plot_df = comparison.sort_values(
        "rank_ic"
    )

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    colors = [
        "#287c69"
        if name == PRIMARY_MODEL
        else "#7a96b6"
        for name in plot_df["model"]
    ]

    ax.barh(
        plot_df["model"],
        plot_df["rank_ic"],
        color=colors,
    )

    ax.axvline(
        0, color="black", lw=0.7
    )

    ax.set_xlabel("Mean monthly Rank IC")
    ax.set_title("Out-of-Sample Ranking Performance")

    finish(fig, "01_rank_ic_benchmark")

    # --------------------------------------------------------
    # Figure 2: Annual Rank IC
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    for name in models:

        group = yearly.loc[
            yearly["model"] == name
        ].sort_values("year")

        ax.plot(
            group["year"],
            group["rank_ic"],
            marker="o",
            markersize=3,
            label=name,
            linewidth=(
                2.7 if name == PRIMARY_MODEL
                else 1.2
            ),
        )

    ax.axhline(
        0, color="black", lw=0.7
    )

    ax.set_xlabel("Year")
    ax.set_ylabel("Mean Rank IC")

    ax.legend(
        fontsize=8,
        ncol=3,
    )

    finish(fig, "02_yearly_rank_ic")

    # --------------------------------------------------------
    # Figure 3/4: Cumulative additive H-L returns
    # --------------------------------------------------------

    for weight in ["EW", "VW"]:

        fig, ax = plt.subplots(
            figsize=(11, 5)
        )

        for name in models:

            group = portfolio.loc[
                (portfolio["model"] == name)
                & (portfolio["weight"] == weight)
            ].sort_values("Date")

            if len(group) != EXPECTED_MONTHS:
                continue

            ax.plot(
                group["Date"],
                group["hl"].cumsum(),
                label=name,
                linewidth=(
                    2.7 if name == PRIMARY_MODEL
                    else 1.2
                ),
            )

        ax.set_ylabel(
            "Cumulative additive H-L return"
        )

        ax.set_xlabel("Date")

        ax.legend(
            fontsize=8,
            ncol=3,
        )

        finish(
            fig,
            f"03_cumulative_hl_{weight}",
        )

    # --------------------------------------------------------
    # Figure 5/6: Decile portfolio returns
    # --------------------------------------------------------

    decile_models = [
        "JKX",
        "DayViT",
        "DACT",
        PRIMARY_MODEL,
    ]

    for weight in ["EW", "VW"]:

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        for name in decile_models:

            group = deciles.loc[
                (deciles["model"] == name)
                & (deciles["weight"] == weight)
            ].sort_values("decile")

            if group.empty:
                continue

            ax.plot(
                group["decile"],
                group["annual_return"] * 100,
                marker="o",
                label=name,
                linewidth=(
                    2.7 if name == PRIMARY_MODEL
                    else 1.4
                ),
            )

        ax.axhline(
            0, color="black", lw=0.7
        )

        ax.set_xticks(range(1, 11))
        ax.set_xlabel("Prediction decile")
        ax.set_ylabel("Annualized mean return (%)")
        ax.legend()

        finish(
            fig,
            f"04_decile_returns_{weight}",
        )

    # --------------------------------------------------------
    # Figure 7: Size quintile analysis
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    for name in decile_models:

        group = size.loc[
            size["model"] == name
        ].sort_values("size_quintile")

        ax.plot(
            group["size_quintile"],
            group["rank_ic"],
            marker="o",
            label=name,
            linewidth=(
                2.7 if name == PRIMARY_MODEL
                else 1.4
            ),
        )

    ax.set_xticks(
        [1, 2, 3, 4, 5],
        ["Q1", "Q2", "Q3", "Q4", "Q5"],
    )

    ax.set_xlabel("Market capitalization quintile")
    ax.set_ylabel("Rank IC")
    ax.legend()

    finish(fig, "05_size_quintile_rank_ic")

    # --------------------------------------------------------
    # Figure 8: Performance vs parameter count
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    selected = comparison.loc[
        comparison["model"].isin(models)
    ]

    for row in selected.itertuples():

        x = row.params / 1e6
        y = row.rank_ic

        color = (
            "#287c69"
            if row.model == PRIMARY_MODEL
            else "#7a96b6"
        )

        ax.scatter(
            x, y,
            color=color,
            s=75,
        )

        ax.annotate(
            row.model,
            (x, y),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
        )

    ax.set_xlabel(
        "Parameters per seed (Million)"
    )

    ax.set_ylabel("Rank IC")

    finish(fig, "06_parameter_efficiency")

    # --------------------------------------------------------
    # Figure 9: Mean temporal attention
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 4)
    )

    ax.bar(
        mean_attention["day"],
        mean_attention["attention"],
        color="#287c69",
    )

    ax.axhline(
        1 / 20,
        linestyle="--",
        color="gray",
        label="Uniform pooling",
    )

    ax.set_xticks(range(1, 21))
    ax.set_xlabel("Trading day (oldest to newest)")
    ax.set_ylabel("Mean attention weight")
    ax.legend()

    finish(fig, "07_temporal_attention_mean")

    # --------------------------------------------------------
    # Figure 10: Yearly attention heatmap
    # --------------------------------------------------------

    heatmap = attention.pivot_table(
        index="year",
        columns="day",
        values="attention",
        aggfunc="mean",
    )

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    im = ax.imshow(
        heatmap.to_numpy(),
        aspect="auto",
        cmap="viridis",
    )

    ax.set_xticks(
        np.arange(20),
        np.arange(1, 21),
    )

    ax.set_yticks(
        np.arange(len(heatmap)),
        heatmap.index,
    )

    ax.set_xlabel("Trading day")
    ax.set_ylabel("Test year")

    fig.colorbar(
        im,
        ax=ax,
        label="Attention weight",
    )

    finish(fig, "08_temporal_attention_heatmap")

    # --------------------------------------------------------
    # Figure 11: Cumulative paired Rank IC gain
    # --------------------------------------------------------

    pivot = monthly.pivot(
        index="Date",
        columns="model",
        values="rank_ic",
    ).sort_index()

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    for name in ["JKX", "DayViT", "DACT"]:

        paired = pivot[[
            PRIMARY_MODEL, name
        ]].dropna()

        if len(paired) != EXPECTED_MONTHS:
            continue

        delta = (
            paired[PRIMARY_MODEL]
            - paired[name]
        )

        ax.plot(
            delta.index,
            delta.cumsum(),
            label=f"Proposed - {name}",
        )

    ax.axhline(
        0, color="black", lw=0.7
    )

    ax.set_ylabel("Cumulative paired Rank IC gain")
    ax.set_xlabel("Date")
    ax.legend()

    finish(fig, "09_cumulative_ic_gain")


# ============================================================
# 16. Print final report
# ============================================================

def print_report(
    split,
    tables,
    stats,
):

    result = tables[
        "benchmark_comparison"
    ]

    fmt = lambda x: f"{x:.6f}"

    print(
        f"\n========== {split.upper()} "
        "TEST CLASSIFICATION =========="
    )

    print(
        result[[
            "model",
            "params",
            "loss",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "auroc",
            "mcc",
        ]].to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        f"\n========== {split.upper()} "
        "TEST RANKING =========="
    )

    print(
        result[[
            "model",
            "rank_ic",
            "icir",
            "positive_ic_ratio",
            "ndcg_10pct",
            "monthly_auroc",
            "valid_ic_months",
        ]].sort_values(
            "rank_ic",
            ascending=False,
        ).to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        f"\n========== {split.upper()} "
        "TEST PORTFOLIO =========="
    )

    print(
        result[[
            "model",
            "EW_top10_excess_monthly",
            "EW_hl_annual_return",
            "EW_hl_sharpe",
            "VW_top10_excess_monthly",
            "VW_hl_annual_return",
            "VW_hl_sharpe",
        ]].to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        "\n========== PAIRED IC TESTS =========="
    )

    print(
        stats.to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        "\n========== SIZE QUINTILE =========="
    )

    print(
        tables[
            "size_quintile_summary"
        ].pivot(
            index="model",
            columns="size_quintile",
            values="rank_ic",
        ).to_string(
            float_format=fmt
        )
    )

    print(
        "\n========== COVERAGE =========="
    )

    coverage = result[[
        "model",
        "valid_ic_months",
        "EW_months",
        "VW_months",
    ]]

    print(
        coverage.to_string(index=False)
    )

    complete = coverage.iloc[:, 1:].eq(
        EXPECTED_MONTHS
    ).all(axis=1)

    print(
        f"[COVERAGE] "
        f"{complete.sum()}/{len(complete)}"
    )

    if not complete.all():

        print(
            "[WARNING] Incomplete monthly coverage. "
            "Use common-month portfolio comparison "
            "before interpreting Sharpe differences."
        )


# ============================================================
# 17. Main
# ============================================================

def main(args):

    start = time.perf_counter()

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.set_num_threads(
        min(4, torch.get_num_threads())
    )

    b.HEAD_DROPOUT = 0.1

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    protocol = freeze_protocol()

    if args.verify_only:

        print(
            "[PASS] Pre-flight complete"
        )

        print(
            "[HOLDOUT] Test images not accessed"
        )

        return

    splits = (
        SPLITS
        if args.split == "both"
        else [args.split]
    )

    meta = load_test_metadata()

    if not args.eval_only:

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA is required for final inference."
            )

        device = torch.device("cuda")

        print(
            f"[GPU] "
            f"{torch.cuda.get_device_name(0)}"
        )

        run_inference(
            meta,
            protocol,
            device,
            splits,
        )

    for split in splits:

        print(
            f"\n========== EVALUATION "
            f"{split.upper()} =========="
        )

        predictions, timings = load_predictions(
            split,
            meta,
        )

        candidates = build_candidates(
            split,
            meta,
            predictions,
        )

        tables = evaluate_split(
            split,
            meta,
            candidates,
        )

        stats = statistical_analysis(
            split,
            tables["monthly_ranking"],
        )

        speed, attention, mean_attention = (
            analyze_inference(
                split,
                timings,
            )
        )

        make_figures(
            split,
            tables,
            attention,
            mean_attention,
        )

        print_report(
            split,
            tables,
            stats,
        )

        del predictions
        del candidates
        del tables

    combined = []

    for split in SPLITS:

        path = (
            OUT_DIR
            / split
            / "benchmark_comparison.csv"
        )

        if path.exists():

            combined.append(
                pd.read_csv(path)
            )

    if combined:

        pd.concat(
            combined,
            ignore_index=True,
        ).to_csv(
            OUT_DIR / "final_benchmark.csv",
            index=False,
        )

    elapsed = (
        time.perf_counter() - start
    )

    print(
        f"\n[TIME] "
        f"{elapsed / 60:.2f} minutes"
    )

    print(
        "[NOTE] Primary experiment: random checkpoint"
    )

    print(
        "[NOTE] Primary metric: monthly Rank IC"
    )

    print(
        "[NOTE] Primary comparison: "
        "DACTAttnPool vs JKX"
    )

    print(
        "[NOTE] Observed-outcome classification/ranking"
    )

    print(
        "[NOTE] Portfolio formed on full eligible universe"
    )

    print(
        "[NOTE] Gross returns, no transaction costs"
    )

    print(
        "[NOTE] No model or hyperparameter selection "
        "performed on test results"
    )

    print("[TRAINING] No models trained")
    print("[SCALING] Not performed")

    print(
        f"[SAVED] {OUT_DIR.resolve()}"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=[
            "random",
            "temporal",
            "both",
        ],
        default="both",
    )

    parser.add_argument(
        "--verify-only",
        action="store_true",
    )

    parser.add_argument(
        "--eval-only",
        action="store_true",
    )

    args = parser.parse_args()

    main(args)
