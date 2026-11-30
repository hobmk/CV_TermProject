
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from train_jkx import (
    set_seed,
    load_images,
    calculate_mean_std,
    run_epoch,
)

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

OUT_DIR = Path(
    "outputs/vit_benchmark_i20_r20_monthly"
)

HEIGHT = 64
WIDTH = 60

MODEL_CONFIGS = {
    "vanilla_vit": {
        "patch_size": (8, 6),
        "expected_params": 710786,
    },
    "day_aligned_vit": {
        "patch_size": (64, 3),
        "expected_params": 721538,
    },
}

EMBED_DIM = 128
DEPTH = 3
NUM_HEADS = 4
FFN_DIM = 640
DROPOUT = 0.1
HEAD_DROPOUT = 0.5

TARGET = "Ret_month"


# ============================================================
# 2. Utility
# ============================================================

def save_json(obj, path):

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path):

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def file_hash(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


# ============================================================
# 3. ViT Architecture
# ============================================================

class StockViT(nn.Module):

    def __init__(self, model_name):

        super().__init__()

        config = MODEL_CONFIGS[model_name]

        patch_h, patch_w = config["patch_size"]

        assert HEIGHT % patch_h == 0
        assert WIDTH % patch_w == 0

        self.num_patches = (
            HEIGHT // patch_h
        ) * (
            WIDTH // patch_w
        )

        # Vanilla ViT:
        # 8x6 patch -> 80 tokens
        #
        # Day-Aligned ViT:
        # 64x3 patch -> 20 tokens

        self.patch_embed = nn.Conv2d(
            in_channels=1,
            out_channels=EMBED_DIM,
            kernel_size=(patch_h, patch_w),
            stride=(patch_h, patch_w),
        )

        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, EMBED_DIM)
        )

        self.pos_embed = nn.Parameter(
            torch.zeros(
                1,
                self.num_patches + 1,
                EMBED_DIM,
            )
        )

        self.embedding_dropout = nn.Dropout(
            DROPOUT
        )

        self.blocks = nn.ModuleList([

            nn.TransformerEncoderLayer(
                d_model=EMBED_DIM,
                nhead=NUM_HEADS,
                dim_feedforward=FFN_DIM,
                dropout=DROPOUT,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )

            for _ in range(DEPTH)
        ])

        self.norm = nn.LayerNorm(EMBED_DIM)

        self.head_dropout = nn.Dropout(
            HEAD_DROPOUT
        )

        self.head = nn.Linear(
            EMBED_DIM, 2
        )

        self.apply(self.init_weights)

        nn.init.trunc_normal_(
            self.cls_token, std=0.02
        )

        nn.init.trunc_normal_(
            self.pos_embed, std=0.02
        )

        # Initialize attention projection weights.
        for block in self.blocks:

            nn.init.xavier_uniform_(
                block.self_attn.in_proj_weight
            )

            if block.self_attn.in_proj_bias is not None:

                nn.init.zeros_(
                    block.self_attn.in_proj_bias
                )

    @staticmethod
    def init_weights(module):

        if isinstance(
            module, (nn.Linear, nn.Conv2d)
        ):

            nn.init.xavier_uniform_(
                module.weight
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.LayerNorm):

            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x):

        batch_size = x.shape[0]

        # [B, D, H', W']
        x = self.patch_embed(x)

        # [B, N, D]
        x = x.flatten(2).transpose(1, 2)

        cls = self.cls_token.expand(
            batch_size, -1, -1
        )

        # [B, N+1, D]
        x = torch.cat(
            [cls, x], dim=1
        )

        x = self.embedding_dropout(
            x + self.pos_embed
        )

        for block in self.blocks:
            x = block(x)

        x = self.norm(x[:, 0])

        x = self.head_dropout(x)

        return self.head(x)


def create_model(model_name):

    model = StockViT(model_name)

    params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    expected = MODEL_CONFIGS[
        model_name
    ]["expected_params"]

    assert params == expected, (
        f"{model_name}: "
        f"params={params:,}, "
        f"expected={expected:,}"
    )

    return model, params


# ============================================================
# 4. Reuse Exact JKX Dataset
# ============================================================

def prepare_data():

    print("\n========== DATASET ==========")

    train_path = (
        JKX_DIR / "train_manifest.parquet"
    )

    val_path = (
        JKX_DIR / "val_manifest.parquet"
    )

    train_meta = pd.read_parquet(
        train_path
    ).reset_index(drop=True)

    val_meta = pd.read_parquet(
        val_path
    ).reset_index(drop=True)

    assert len(train_meta) == 130554
    assert len(val_meta) == 55953

    for meta, split in [
        (train_meta, "train"),
        (val_meta, "val"),
    ]:

        meta["Date"] = pd.to_datetime(
            meta["Date"]
        )

        assert meta["split"].eq(split).all()

        assert meta["Date"].max() < pd.Timestamp(
            "2000-11-01"
        )

        assert not meta["sample_id"].duplicated().any()

        assert not meta.duplicated(
            ["Date", "StockID"]
        ).any()

        returns = meta[TARGET].to_numpy(
            dtype=np.float64
        )

        assert np.isfinite(returns).all()
        assert (returns >= -1.0).all()

        assert np.array_equal(
            (returns > 0).astype(np.int64),
            meta["label"].to_numpy(
                dtype=np.int64
            ),
        )

    assert not set(
        train_meta["sample_id"]
    ).intersection(
        val_meta["sample_id"]
    )

    norm = load_json(
        JKX_DIR / "normalization.json"
    )

    assert norm["source"] == "training_only"
    assert norm["target"] == TARGET

    mean = float(norm["mean"])
    std = float(norm["std"])

    train_images = load_images(
        train_meta, "TRAIN"
    )

    val_images = load_images(
        val_meta, "VAL"
    )

    # Verify normalization against exact JKX training data.
    check_mean, check_std = (
        calculate_mean_std(train_images)
    )

    assert np.isclose(
        mean, check_mean,
        rtol=0, atol=1e-8
    )

    assert np.isclose(
        std, check_std,
        rtol=0, atol=1e-8
    )

    print(f"Train: {len(train_meta):,}")
    print(f"Val:   {len(val_meta):,}")

    print(
        f"Train up ratio: "
        f"{train_meta['label'].mean():.6f}"
    )

    print(
        f"Val up ratio: "
        f"{val_meta['label'].mean():.6f}"
    )

    print(f"Mean: {mean:.8f}")
    print(f"Std:  {std:.8f}")

    print("[PASS] Exact JKX dataset")
    print("[PASS] Exact JKX normalization")
    print("[PASS] No sample overlap")
    print("[HOLDOUT] Test data not loaded")

    return {
        "train_meta": train_meta,
        "val_meta": val_meta,
        "train_images": train_images,
        "val_images": val_images,
        "mean": mean,
        "std": std,
        "train_hash": file_hash(train_path),
        "val_hash": file_hash(val_path),
    }


# ============================================================
# 5. DataLoader
# ============================================================

def make_loader(
    images,
    meta,
    batch_size,
    shuffle,
    seed,
):

    x = torch.from_numpy(images)

    # copy=True prevents the previous read-only warning.
    y = torch.from_numpy(
        meta["label"].to_numpy(
            dtype=np.int64,
            copy=True,
        )
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        TensorDataset(x, y),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
    )


# ============================================================
# 6. Run Configuration
# ============================================================

def check_config(model_name, data, args):

    model_dir = OUT_DIR / model_name

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = {
        "model": model_name,
        "patch_size": list(
            MODEL_CONFIGS[model_name]["patch_size"]
        ),
        "embed_dim": EMBED_DIM,
        "depth": DEPTH,
        "heads": NUM_HEADS,
        "ffn_dim": FFN_DIM,
        "dropout": DROPOUT,
        "head_dropout": HEAD_DROPOUT,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "epochs": args.epochs,
        "patience": args.patience,
        "optimizer": "Adam",
        "weight_decay": 0.0,
        "target": TARGET,
        "mean": data["mean"],
        "std": data["std"],
        "train_hash": data["train_hash"],
        "val_hash": data["val_hash"],
    }

    path = model_dir / "config.json"

    if path.exists():

        previous = load_json(path)

        if previous != config:

            raise RuntimeError(
                f"{model_dir}: existing configuration "
                "does not match the current run. "
                "Use a separate output directory."
            )

    else:

        save_json(config, path)

    return model_dir


# ============================================================
# 7. Train One Model / Seed
# ============================================================

def train_seed(
    model_name,
    seed,
    data,
    model_dir,
    args,
    device,
):

    seed_dir = model_dir / f"seed_{seed}"

    seed_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        seed_dir / "best_model.pt"
    )

    result_path = seed_dir / "result.json"

    # Skip completed runs.
    if (
        checkpoint_path.exists()
        and result_path.exists()
    ):

        print(
            f"[SKIP] {model_name} "
            f"seed={seed}: already completed"
        )

        return load_json(result_path)

    if checkpoint_path.exists():

        print(
            f"[RESTART] {model_name} seed={seed}: "
            "incomplete run will restart from epoch 1"
        )

    set_seed(seed)

    train_loader = make_loader(
        data["train_images"],
        data["train_meta"],
        args.batch_size,
        True,
        seed,
    )

    val_loader = make_loader(
        data["val_images"],
        data["val_meta"],
        args.batch_size,
        False,
        seed,
    )

    model, params = create_model(model_name)

    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.0,
    )

    criterion = nn.CrossEntropyLoss()

    best_loss = float("inf")
    best_epoch = 0
    stale = 0

    history = []

    start = time.perf_counter()

    if device.type == "cuda":

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats()

    print("\n========== TRAINING ==========")
    print(f"Model: {model_name}")
    print(f"Seed: {seed}")
    print(f"Parameters: {params:,}")
    print(f"Image tokens: {model.num_patches}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")

    for epoch in range(1, args.epochs + 1):

        epoch_start = time.perf_counter()

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            data["mean"],
            data["std"],
            optimizer,
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            data["mean"],
            data["std"],
        )

        if not np.isfinite(
            val_metrics["loss"]
        ):

            raise RuntimeError(
                "Non-finite validation loss"
            )

        if val_metrics["loss"] < best_loss:

            best_loss = val_metrics["loss"]
            best_epoch = epoch
            stale = 0

            checkpoint = {
                "model": model_name,
                "model_state_dict": {
                    k: v.detach().cpu()
                    for k, v in
                    model.state_dict().items()
                },
                "seed": seed,
                "best_epoch": best_epoch,
                "params": params,
                "mean": data["mean"],
                "std": data["std"],
                "target": TARGET,
                "val_metrics": val_metrics,
                "train_hash": data["train_hash"],
                "val_hash": data["val_hash"],
            }

            torch.save(
                checkpoint,
                checkpoint_path,
            )

        else:

            stale += 1

        elapsed = (
            time.perf_counter()
            - epoch_start
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            **{
                f"val_{k}": v
                for k, v in val_metrics.items()
            },
            "best_epoch": best_epoch,
            "stale": stale,
            "epoch_seconds": elapsed,
        })

        pd.DataFrame(history).to_csv(
            seed_dir / "history.csv",
            index=False,
        )

        print(
            f"[EPOCH] "
            f"model={model_name} "
            f"seed={seed} "
            f"ep={epoch:02d}/{args.epochs} "
            f"trainLoss={train_metrics['loss']:.5f} "
            f"trainAcc={train_metrics['accuracy']:.4f} "
            f"valLoss={val_metrics['loss']:.5f} "
            f"valAcc={val_metrics['accuracy']:.4f} "
            f"valAUC={val_metrics['auroc']:.4f} "
            f"valF1={val_metrics['macro_f1']:.4f} "
            f"valMCC={val_metrics['mcc']:+.4f} "
            f"upRatio={val_metrics['pred_up_ratio']:.4f} "
            f"probStd={val_metrics['std_prob']:.5f} "
            f"best={best_epoch} "
            f"stale={stale}/{args.patience} "
            f"time={elapsed:.1f}s",
            flush=True,
        )

        if stale >= args.patience:

            print(
                f"[EARLY STOP] "
                f"epoch={epoch} "
                f"best_epoch={best_epoch}"
            )

            break

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    result = {
        "model": model_name,
        "seed": seed,
        "params": params,
        "best_epoch": best_epoch,
        "total_seconds": (
            time.perf_counter() - start
        ),
        **checkpoint["val_metrics"],
    }

    if device.type == "cuda":

        result["peak_gpu_memory_gib"] = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

    save_json(result, result_path)

    print("\n========== BEST RESULT ==========")
    print(json.dumps(result, indent=2))

    del model
    del optimizer
    del train_loader
    del val_loader
    del checkpoint

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


# ============================================================
# 8. Best Checkpoint Inference
# ============================================================

def predict_seed(
    model_name,
    seed,
    data,
    model_dir,
    loader,
    device,
):

    path = (
        model_dir
        / f"seed_{seed}"
        / "best_model.pt"
    )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["model"] == model_name
    assert checkpoint["seed"] == seed
    assert checkpoint["target"] == TARGET

    assert checkpoint["train_hash"] == data["train_hash"]
    assert checkpoint["val_hash"] == data["val_hash"]

    assert checkpoint["mean"] == data["mean"]
    assert checkpoint["std"] == data["std"]

    model, params = create_model(model_name)

    assert checkpoint["params"] == params

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device)
    model.eval()

    scores = []

    start = time.perf_counter()

    with torch.inference_mode():

        for images, _ in loader:

            images = images.to(
                device,
                dtype=torch.float32,
                non_blocking=True,
            )

            images = (
                images / 255.0
                - data["mean"]
            ) / data["std"]

            logits = model(images)

            probabilities = torch.softmax(
                logits, dim=1
            )[:, 1]

            scores.append(
                probabilities.cpu().numpy()
            )

    scores = np.concatenate(
        scores
    ).astype(np.float64)

    assert len(scores) == len(
        data["val_meta"]
    )

    assert np.isfinite(scores).all()

    name = f"{model_name}_seed{seed}"

    metrics = evaluate_classification(
        data["val_meta"],
        scores,
        name,
    )

    saved = checkpoint["val_metrics"]

    # Allow tiny differences from GPU inference.
    for metric in [
        "loss",
        "accuracy",
        "auroc",
        "macro_f1",
        "mcc",
    ]:

        delta = abs(
            metrics[metric]
            - float(saved[metric])
        )

        if delta > 0.0002:

            raise RuntimeError(
                f"{name}: {metric} mismatch "
                f"saved={saved[metric]:.8f}, "
                f"current={metrics[metric]:.8f}"
            )

    print(
        f"[INFERENCE] {name} "
        f"bestEpoch={checkpoint['best_epoch']} "
        f"n={len(scores):,} "
        f"time={time.perf_counter()-start:.2f}s"
    )

    print(f"[PASS] {name} checkpoint reproduction")

    del model

    return scores


# ============================================================
# 9. Common Evaluation
# ============================================================

def evaluate_model(
    model_name,
    model_dir,
    data,
    args,
    device,
):

    eval_dir = model_dir / "validation_evaluation"

    eval_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    meta = data["val_meta"].copy()

    meta["cap_abs"] = meta["MarketCap"].abs()

    loader = make_loader(
        data["val_images"],
        meta,
        args.eval_batch_size,
        False,
        42,
    )

    predictions = {}

    for seed in args.seeds:

        name = f"{model_name}_seed{seed}"

        predictions[name] = predict_seed(
            model_name,
            seed,
            data,
            model_dir,
            loader,
            device,
        )

    ensemble_name = f"{model_name}_ensemble"

    predictions[ensemble_name] = np.stack(
        list(predictions.values()),
        axis=0,
    ).mean(axis=0)

    classification_rows = []
    ranking_rows = []
    size_rows = []
    portfolio_rows = []
    skipped_rows = []

    for name, scores in predictions.items():

        print(f"[EVALUATE] {name}")

        classification_rows.append(
            evaluate_classification(
                meta,
                scores,
                name,
            )
        )

        ranking, size = (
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

        ranking_rows.append(ranking)
        size_rows.append(size)
        portfolio_rows.append(portfolio)
        skipped_rows.append(skipped)

    classification_df = pd.DataFrame(
        classification_rows
    )

    ranking_df = pd.concat(
        ranking_rows,
        ignore_index=True,
    )

    size_df = pd.concat(
        size_rows,
        ignore_index=True,
    )

    portfolio_df = pd.concat(
        portfolio_rows,
        ignore_index=True,
    )

    skipped_df = pd.concat(
        skipped_rows,
        ignore_index=True,
    )

    ranking_summary = summarize_ranking(
        ranking_df
    )

    if portfolio_df.empty:

        raise RuntimeError(
            f"{model_name}: no valid decile portfolios"
        )

    portfolio_summary, decile_summary = (
        summarize_portfolio(
            portfolio_df
        )
    )

    size_summary = summarize_size(
        size_df
    )

    tables = {
        "classification_summary": classification_df,
        "ranking_summary": ranking_summary,
        "portfolio_summary": portfolio_summary,
        "decile_summary": decile_summary,
        "monthly_ranking": ranking_df,
        "monthly_portfolio": portfolio_df,
        "size_quintile_summary": size_summary,
        "size_quintile_monthly": size_df,
        "skipped_months": skipped_df,
    }

    for filename, table in tables.items():

        table.to_csv(
            eval_dir / f"{filename}.csv",
            index=False,
        )

    prediction_df = meta[[
        "sample_id",
        "Date",
        "StockID",
        "size_quintile",
        "cap_abs",
        "Ret_month",
        "label",
    ]].copy()

    for name, scores in predictions.items():
        prediction_df[name] = scores

    prediction_df.to_parquet(
        eval_dir / "predictions.parquet",
        index=False,
    )

    save_json({
        "seeds": args.seeds,
        "ensemble_size": len(args.seeds),
        "target": TARGET,
        "val_hash": data["val_hash"],
    }, eval_dir / "evaluation_config.json")

    print(
        f"\n========== {model_name.upper()} "
        "CLASSIFICATION =========="
    )

    print(
        classification_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n========== RANKING ==========")

    print(
        ranking_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n========== PORTFOLIO ==========")

    print(
        portfolio_summary[[
            "model",
            "weight",
            "months",
            "top10_monthly",
            "bottom10_monthly",
            "top10_excess_monthly",
            "hl_monthly",
            "hl_annual_return",
            "hl_sharpe",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n========== ENSEMBLE SIZE GROUPS ==========")

    print(
        size_summary.loc[
            size_summary["model"] == ensemble_name
        ].to_string(index=False)
    )

    print(
        f"Skipped portfolio months: "
        f"{len(skipped_df)}"
    )

    print(f"[SAVED] {eval_dir}")


# ============================================================
# 10. Compare with Existing JKX CNN
# ============================================================

def read_ensemble_result(
    name,
    eval_dir,
    ensemble_name,
    params,
    seeds,
):

    classification = pd.read_csv(
        eval_dir / "classification_summary.csv"
    )

    ranking = pd.read_csv(
        eval_dir / "ranking_summary.csv"
    )

    portfolio = pd.read_csv(
        eval_dir / "portfolio_summary.csv"
    )

    c = classification.loc[
        classification["model"] == ensemble_name
    ].iloc[0]

    r = ranking.loc[
        ranking["model"] == ensemble_name
    ].iloc[0]

    ew = portfolio.loc[
        (portfolio["model"] == ensemble_name)
        & (portfolio["weight"] == "EW")
    ].iloc[0]

    vw = portfolio.loc[
        (portfolio["model"] == ensemble_name)
        & (portfolio["weight"] == "VW")
    ].iloc[0]

    return {
        "model": name,
        "params": params,
        "seeds": seeds,
        "loss": c["loss"],
        "accuracy": c["accuracy"],
        "balanced_accuracy": c["balanced_accuracy"],
        "macro_f1": c["macro_f1"],
        "auroc": c["auroc"],
        "mcc": c["mcc"],
        "pred_up_ratio": c["pred_up_ratio"],
        "rank_ic": r["rank_ic"],
        "icir": r["icir"],
        "positive_ic_ratio": r["positive_ic_ratio"],
        "ndcg_10pct": r["ndcg_10pct"],
        "monthly_auroc": r["monthly_auroc"],
        "EW_top10_excess": ew["top10_excess_monthly"],
        "EW_hl_monthly": ew["hl_monthly"],
        "EW_hl_annual_return": ew["hl_annual_return"],
        "EW_hl_sharpe": ew["hl_sharpe"],
        "VW_top10_excess": vw["top10_excess_monthly"],
        "VW_hl_monthly": vw["hl_monthly"],
        "VW_hl_annual_return": vw["hl_annual_return"],
        "VW_hl_sharpe": vw["hl_sharpe"],
    }


def compare_all(data):

    rows = []

    jkx_eval = JKX_DIR / "validation_evaluation"

    if (
        jkx_eval / "portfolio_summary.csv"
    ).exists():

        rows.append(
            read_ensemble_result(
                "JKX_CNN",
                jkx_eval,
                "JKX_ensemble",
                708866,
                5,
            )
        )

    for model_name, config in MODEL_CONFIGS.items():

        eval_dir = (
            OUT_DIR
            / model_name
            / "validation_evaluation"
        )

        config_path = (
            eval_dir / "evaluation_config.json"
        )

        if not config_path.exists():
            continue

        eval_config = load_json(config_path)

        assert (
            eval_config["val_hash"]
            == data["val_hash"]
        )

        rows.append(
            read_ensemble_result(
                model_name,
                eval_dir,
                f"{model_name}_ensemble",
                config["expected_params"],
                eval_config["ensemble_size"],
            )
        )

    if not rows:
        return

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        OUT_DIR / "benchmark_comparison.csv",
        index=False,
    )

    print("\n========== BENCHMARK CLASSIFICATION ==========")

    print(
        comparison[[
            "model",
            "params",
            "seeds",
            "loss",
            "accuracy",
            "macro_f1",
            "auroc",
            "mcc",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n========== BENCHMARK RANKING ==========")

    print(
        comparison[[
            "model",
            "rank_ic",
            "icir",
            "positive_ic_ratio",
            "ndcg_10pct",
            "monthly_auroc",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n========== BENCHMARK PORTFOLIO ==========")

    print(
        comparison[[
            "model",
            "EW_top10_excess",
            "EW_hl_monthly",
            "EW_hl_sharpe",
            "VW_top10_excess",
            "VW_hl_monthly",
            "VW_hl_sharpe",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    if not comparison["seeds"].eq(5).all():

        print(
            "[WARNING] Different ensemble sizes. "
            "Final comparison requires five seeds."
        )

    print(
        "\n[SAVED] "
        f"{OUT_DIR / 'benchmark_comparison.csv'}"
    )


# ============================================================
# 11. Architecture Verification
# ============================================================

def verify_architectures():

    print("\n========== ARCHITECTURE ==========")

    for model_name in MODEL_CONFIGS:

        model, params = create_model(
            model_name
        )

        model.eval()

        with torch.no_grad():

            dummy = torch.zeros(
                2, 1, HEIGHT, WIDTH
            )

            patches = model.patch_embed(
                dummy
            )

            output = model(dummy)

        print(
            f"[MODEL] {model_name} "
            f"patch={MODEL_CONFIGS[model_name]['patch_size']} "
            f"patchOutput={tuple(patches.shape)} "
            f"tokens={model.num_patches} "
            f"output={tuple(output.shape)} "
            f"params={params:,}"
        )

        assert output.shape == (2, 2)

        del model


# ============================================================
# 12. Main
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
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

        # Same FP32 settings as JKX baseline.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    verify_architectures()

    data = prepare_data()

    for model_name in args.models:

        model_dir = check_config(
            model_name,
            data,
            args,
        )

        if not args.eval_only:

            for seed in args.seeds:

                train_seed(
                    model_name,
                    seed,
                    data,
                    model_dir,
                    args,
                    device,
                )

            results = []

            for path in sorted(
                model_dir.glob(
                    "seed_*/result.json"
                )
            ):

                results.append(
                    load_json(path)
                )

            result_df = pd.DataFrame(
                results
            )

            result_df.to_csv(
                model_dir / "seed_results.csv",
                index=False,
            )

            metric_columns = [
                "best_epoch",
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
                f"\n========== {model_name.upper()} "
                "SEED MEAN / STD =========="
            )

            print(
                result_df[
                    metric_columns
                ].agg(
                    ["mean", "std"]
                ).to_string()
            )

        evaluate_model(
            model_name,
            model_dir,
            data,
            args,
            device,
        )

        compare_all(data)

    print(
        "\n[NOTE] Validation diagnostic only."
    )

    print(
        "[NOTE] Gross returns without transaction costs."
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
        "--models",
        nargs="+",
        choices=list(MODEL_CONFIGS),
        default=list(MODEL_CONFIGS),
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44, 45, 46],
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--eval-only",
        action="store_true",
    )

    args = parser.parse_args()

    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate seeds")

    if len(set(args.models)) != len(args.models):
        raise ValueError("Duplicate models")

    main(args)
