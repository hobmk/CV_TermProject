
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import train_vit_benchmark as b

from train_jkx import JKXCNN


# ============================================================
# 1. Configuration
# ============================================================

JKX_DIR = Path(
    "outputs/jkx_cnn_i20_r20_monthly"
)

VIT_DIR = Path(
    "outputs/vit_tuning_i20_r20_monthly"
)

OUT_DIR = Path(
    "outputs/dact_benchmark_i20_r20_monthly"
)

SELECTION_PATH = (
    VIT_DIR / "best_configs.json"
)

MODEL_CONFIGS = {
    "jkx_tuned": {
        "params": 708866,
        "tokens": 0,
    },
    "dact_mlp": {
        "params": 711778,
        "tokens": 20,
    },
    "dact": {
        "params": 711906,
        "tokens": 20,
    },
    "dact_residual": {
        "params": 804068,
        "tokens": 20,
    },
}

SEEDS = [42, 43, 44, 45, 46]

HEIGHT = 64
WIDTH = 60

NUM_DAYS = 20
PIXELS_PER_DAY = 3

PROJ_CHANNELS = 32
FEATURE_HEIGHT = 3

EMBED_DIM = 64
DEPTH = 2
NUM_HEADS = 4
FFN_DIM = 128

DROPOUT = 0.1
HEAD_DROPOUT = 0.1

BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256

LR = 1e-4
MAX_EPOCHS = 50
PATIENCE = 10

TARGET = "Ret_month"


# ============================================================
# 2. Utilities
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


def count_params(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ============================================================
# 3. Attention-Free MLP Block
# ============================================================

class TokenMLPBlock(nn.Module):

    """
    Parameter-matched attention-free block.

    Replaces the attention sublayer with
    an additional token-wise MLP.

    Input/output: [B, 20, 64]
    """

    def __init__(self):

        super().__init__()

        self.norm1 = nn.LayerNorm(
            EMBED_DIM
        )

        self.norm2 = nn.LayerNorm(
            EMBED_DIM
        )

        self.mlp1 = self.make_mlp()
        self.mlp2 = self.make_mlp()

    @staticmethod
    def make_mlp():

        return nn.Sequential(

            nn.Linear(
                EMBED_DIM,
                FFN_DIM,
            ),

            nn.GELU(),

            nn.Dropout(DROPOUT),

            nn.Linear(
                FFN_DIM,
                EMBED_DIM,
            ),

            nn.Dropout(DROPOUT),
        )

    def forward(self, x):

        x = x + self.mlp1(
            self.norm1(x)
        )

        x = x + self.mlp2(
            self.norm2(x)
        )

        return x


# ============================================================
# 4. DACT Architecture
# ============================================================

class DACT(nn.Module):

    def __init__(self, mode="dact"):

        super().__init__()

        if mode not in [
            "dact_mlp",
            "dact",
            "dact_residual",
        ]:

            raise ValueError(mode)

        self.mode = mode

        # Required by the common training function.
        self.num_patches = NUM_DAYS

        # ----------------------------------------------------
        # Official JKX CNN feature extraction
        # ----------------------------------------------------

        base = JKXCNN()

        self.backbone = nn.Sequential(
            *list(
                base.conv_layers.children()
            )[:3]
        )

        # Output: [B, 256, 3, 60]

        # ----------------------------------------------------
        # Channel projection
        # ----------------------------------------------------

        self.projection = nn.Conv2d(
            in_channels=256,
            out_channels=PROJ_CHANNELS,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        # Output: [B, 32, 3, 60]

        # ----------------------------------------------------
        # Day-aligned token embedding
        # ----------------------------------------------------

        token_dim = (
            PROJ_CHANNELS
            * FEATURE_HEIGHT
            * PIXELS_PER_DAY
        )

        assert token_dim == 288

        self.embed = nn.Linear(
            token_dim,
            EMBED_DIM,
        )

        # Output: [B, 20, 64]

        self.pos_embed = nn.Parameter(
            torch.zeros(
                1,
                NUM_DAYS,
                EMBED_DIM,
            )
        )

        self.embed_dropout = nn.Dropout(
            DROPOUT
        )

        # ----------------------------------------------------
        # Temporal encoder
        # ----------------------------------------------------

        if mode == "dact_mlp":

            self.blocks = nn.ModuleList([

                TokenMLPBlock()

                for _ in range(DEPTH)
            ])

        else:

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

        # ----------------------------------------------------
        # Temporal classification head
        # ----------------------------------------------------

        self.norm = nn.LayerNorm(
            EMBED_DIM
        )

        self.head_dropout = nn.Dropout(
            HEAD_DROPOUT
        )

        self.head = nn.Linear(
            EMBED_DIM,
            2,
        )

        # ----------------------------------------------------
        # Optional residual CNN classification path
        # ----------------------------------------------------

        if mode == "dact_residual":

            self.cnn_dropout = nn.Dropout(
                HEAD_DROPOUT
            )

            self.cnn_head = base.fc

        # ----------------------------------------------------
        # Initialization
        # ----------------------------------------------------

        # Preserve original JKX backbone initialization.
        # Initialize only newly introduced layers.

        for module in [
            self.projection,
            self.embed,
            self.blocks,
            self.norm,
            self.head,
        ]:

            module.apply(
                self.init_weights
            )

        for block in self.blocks:

            if isinstance(
                block,
                nn.TransformerEncoderLayer,
            ):

                nn.init.xavier_uniform_(
                    block.self_attn.in_proj_weight
                )

                if (
                    block.self_attn.in_proj_bias
                    is not None
                ):

                    nn.init.zeros_(
                        block.self_attn.in_proj_bias
                    )

        nn.init.trunc_normal_(
            self.pos_embed,
            std=0.02,
        )

    @staticmethod
    def init_weights(module):

        if isinstance(
            module,
            (nn.Linear, nn.Conv2d),
        ):

            nn.init.xavier_uniform_(
                module.weight
            )

            if module.bias is not None:

                nn.init.zeros_(
                    module.bias
                )

        elif isinstance(
            module,
            nn.LayerNorm,
        ):

            nn.init.ones_(
                module.weight
            )

            nn.init.zeros_(
                module.bias
            )

    # --------------------------------------------------------
    # Feature map -> contextual day tokens
    # --------------------------------------------------------

    def tokenize(self, features):

        # [B, 256, 3, 60]
        x = self.projection(features)

        # [B, 32, 3, 60]
        batch_size = x.shape[0]

        # Separate width into 20 days x 3 pixels.
        x = x.reshape(
            batch_size,
            PROJ_CHANNELS,
            FEATURE_HEIGHT,
            NUM_DAYS,
            PIXELS_PER_DAY,
        )

        # [B, 32, 3, 20, 3]
        # -> [B, 20, 32, 3, 3]
        x = x.permute(
            0, 3, 1, 2, 4
        )

        # [B, 20, 288]
        x = x.reshape(
            batch_size,
            NUM_DAYS,
            -1,
        )

        # [B, 20, 64]
        x = self.embed(x)

        return x

    # --------------------------------------------------------
    # Forward
    # --------------------------------------------------------

    def forward(self, x):

        # CNN feature extraction.
        features = self.backbone(x)

        # [B, 256, 3, 60]
        tokens = self.tokenize(
            features
        )

        # Add temporal positional information.
        tokens = self.embed_dropout(
            tokens + self.pos_embed
        )

        # Temporal Transformer or token-wise MLP.
        for block in self.blocks:

            tokens = block(tokens)

        tokens = self.norm(tokens)

        # Mean pooling across trading days.
        pooled = tokens.mean(
            dim=1
        )

        # [B, 64]
        logits = self.head(
            self.head_dropout(pooled)
        )

        # Optional original CNN classification path.
        if self.mode == "dact_residual":

            cnn_features = (
                features.flatten(1)
            )

            cnn_logits = self.cnn_head(
                self.cnn_dropout(
                    cnn_features
                )
            )

            # Fixed logit addition.
            logits = logits + cnn_logits

        return logits


# ============================================================
# 5. Model Factory
# ============================================================

def create_model(model_name):

    if model_name == "jkx_tuned":

        model = JKXCNN()

        # T3 classifier dropout.
        model.conv_layers[4].p = (
            HEAD_DROPOUT
        )

        model.num_patches = 0

    else:

        model = DACT(
            mode=model_name
        )

    params = count_params(
        model
    )

    expected = MODEL_CONFIGS[
        model_name
    ]["params"]

    assert params == expected, (
        f"{model_name}: "
        f"actual={params:,}, "
        f"expected={expected:,}"
    )

    return model, params


# ============================================================
# 6. Architecture Verification
# ============================================================

def verify_architectures():

    print(
        "\n========== ARCHITECTURE =========="
    )

    for model_name in MODEL_CONFIGS:

        model, params = create_model(
            model_name
        )

        model.eval()

        x = torch.randn(
            2, 1, HEIGHT, WIDTH
        )

        with torch.no_grad():

            logits = model(x)

            assert logits.shape == (2, 2)

            assert torch.isfinite(
                logits
            ).all()

            if model_name != "jkx_tuned":

                features = model.backbone(
                    x
                )

                assert (
                    features.shape
                    == (2, 256, 3, 60)
                )

                projected = (
                    model.projection(
                        features
                    )
                )

                assert (
                    projected.shape
                    == (2, 32, 3, 60)
                )

                tokens = model.tokenize(
                    features
                )

                assert (
                    tokens.shape
                    == (2, 20, 64)
                )

                print(
                    f"[SHAPE] {model_name} "
                    f"features={tuple(features.shape)} "
                    f"projected={tuple(projected.shape)} "
                    f"tokens={tuple(tokens.shape)}"
                )

        # Verify gradient flow.
        model.train()

        logits = model(x)

        labels = torch.tensor(
            [0, 1],
            dtype=torch.long,
        )

        loss = nn.CrossEntropyLoss()(
            logits,
            labels,
        )

        loss.backward()

        for name, param in (
            model.named_parameters()
        ):

            if param.requires_grad:

                assert param.grad is not None, (
                    f"No gradient: "
                    f"{model_name}/{name}"
                )

                assert torch.isfinite(
                    param.grad
                ).all(), (
                    f"Invalid gradient: "
                    f"{model_name}/{name}"
                )

        print(
            f"[PASS] {model_name} "
            f"params={params:,} "
            f"output={tuple(logits.shape)} "
            f"forward=OK backward=OK"
        )

        del model


# ============================================================
# 7. Fixed Training Arguments
# ============================================================

def make_train_args():

    return argparse.Namespace(
        seeds=SEEDS.copy(),
        lr=LR,
        patience=PATIENCE,
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        eval_batch_size=EVAL_BATCH_SIZE,
        eval_only=False,
    )


# ============================================================
# 8. Run Configuration
# ============================================================

def check_config(
    model_name,
    data,
):

    model_dir = (
        OUT_DIR / model_name
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = {
        "version": "DACT_v1",
        "model": model_name,
        "params": MODEL_CONFIGS[
            model_name
        ]["params"],
        "input_shape": [1, 64, 60],
        "target": TARGET,
        "cnn_channels": [64, 128, 256],

        "projection_channels": (
            0 if model_name == "jkx_tuned"
            else PROJ_CHANNELS
        ),

        "tokens": MODEL_CONFIGS[
            model_name
        ]["tokens"],

        "embed_dim": EMBED_DIM,
        "depth": DEPTH,
        "heads": NUM_HEADS,
        "ffn_dim": FFN_DIM,

        "pooling": (
            "flatten"
            if model_name == "jkx_tuned"
            else "mean"
        ),

        "residual_fusion": (
            "logit_sum"
            if model_name == "dact_residual"
            else "none"
        ),

        "dropout": DROPOUT,
        "head_dropout": HEAD_DROPOUT,
        "lr": LR,
        "epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "weight_decay": 0.0,
        "seeds": SEEDS.copy(),
        "mean": data["mean"],
        "std": data["std"],
        "train_hash": data["train_hash"],
        "val_hash": data["val_hash"],
        "initialization": "from_scratch",
    }

    path = model_dir / "config.json"

    if path.exists():

        previous = load_json(path)

        if previous != config:

            raise RuntimeError(
                f"Configuration mismatch: "
                f"{model_dir}"
            )

    else:

        save_json(
            config,
            path,
        )

    return model_dir


# ============================================================
# 9. Check Previous Experiments
# ============================================================

def verify_vit_selection(data):

    selection = load_json(
        SELECTION_PATH
    )

    assert (
        selection["train_hash"]
        == data["train_hash"]
    )

    assert (
        selection["val_hash"]
        == data["val_hash"]
    )

    expected = {
        "vanilla_vit": "T3",
        "day_aligned_vit": "T3",
    }

    assert (
        selection["selected"]
        == expected
    ), (
        "Unexpected ViT tuning result"
    )

    print(
        "[PASS] Existing tuned ViT configuration"
    )

    print(
        "[PASS] Same train/validation hashes"
    )


# ============================================================
# 10. Completed Checkpoint Verification
# ============================================================

def verify_checkpoint(
    model_name,
    seed,
    model_dir,
    data,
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

    assert (
        checkpoint["params"]
        == MODEL_CONFIGS[model_name]["params"]
    )

    assert (
        checkpoint["train_hash"]
        == data["train_hash"]
    )

    assert (
        checkpoint["val_hash"]
        == data["val_hash"]
    )

    assert (
        checkpoint["mean"]
        == data["mean"]
    )

    assert (
        checkpoint["std"]
        == data["std"]
    )

    del checkpoint


# ============================================================
# 11. Train and Evaluate One Architecture
# ============================================================

def run_model(
    model_name,
    data,
    device,
    eval_only=False,
):

    print("\n" + "=" * 70)

    print(
        f"[MODEL] {model_name}"
    )

    print("=" * 70)

    model_dir = check_config(
        model_name,
        data,
    )

    args = make_train_args()

    results = []

    for seed in SEEDS:

        if not eval_only:

            result = b.train_seed(
                model_name,
                seed,
                data,
                model_dir,
                args,
                device,
            )

        else:

            result = load_json(
                model_dir
                / f"seed_{seed}"
                / "result.json"
            )

        verify_checkpoint(
            model_name,
            seed,
            model_dir,
            data,
        )

        results.append(result)

    result_df = pd.DataFrame(
        results
    )

    result_df.to_csv(
        model_dir / "seed_results.csv",
        index=False,
    )

    columns = [
        "best_epoch",
        "loss",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "auroc",
        "mcc",
        "pred_up_ratio",
        "std_prob",
        "total_seconds",
        "peak_gpu_memory_gib",
    ]

    columns = [
        c for c in columns
        if c in result_df.columns
    ]

    print(
        f"\n========== {model_name.upper()} "
        "SEED MEAN / STD =========="
    )

    print(
        result_df[columns]
        .agg(["mean", "std"])
        .to_string()
    )

    # Reuse the existing exact evaluation pipeline.
    b.evaluate_model(
        model_name,
        model_dir,
        data,
        args,
        device,
    )

    print(
        f"[COMPLETE] {model_name}"
    )


# ============================================================
# 12. Verify Evaluation Sample Alignment
# ============================================================

def verify_prediction_samples(
    eval_dir,
    data,
):

    predictions = pd.read_parquet(
        eval_dir / "predictions.parquet",
        columns=[
            "sample_id",
            "Date",
            "StockID",
            "Ret_month",
            "label",
        ],
    )

    expected = data[
        "val_meta"
    ][[
        "sample_id",
        "Date",
        "StockID",
        "Ret_month",
        "label",
    ]].copy()

    expected = expected.reset_index(
        drop=True
    )

    predictions = (
        predictions.reset_index(
            drop=True
        )
    )

    pd.testing.assert_frame_equal(
        predictions,
        expected,
        check_dtype=False,
    )


def verify_eval_config(
    eval_dir,
    data,
):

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
    ) == SEEDS

    assert config["ensemble_size"] == 5


# ============================================================
# 13. Collect Benchmark Results
# ============================================================

def collect_benchmarks(data):

    specs = [

        (
            "JKX_CNN",
            JKX_DIR / "validation_evaluation",
            "JKX_ensemble",
            708866,
            False,
        ),

        (
            "Vanilla_ViT_T3",
            VIT_DIR / "T3" / "vanilla_vit"
            / "validation_evaluation",
            "vanilla_vit_ensemble",
            710786,
            True,
        ),

        (
            "Day_Aligned_ViT_T3",
            VIT_DIR / "T3" / "day_aligned_vit"
            / "validation_evaluation",
            "day_aligned_vit_ensemble",
            721538,
            True,
        ),
    ]

    for name, config in MODEL_CONFIGS.items():

        eval_dir = (
            OUT_DIR
            / name
            / "validation_evaluation"
        )

        if (
            eval_dir
            / "evaluation_config.json"
        ).exists():

            specs.append((
                name,
                eval_dir,
                f"{name}_ensemble",
                config["params"],
                True,
            ))

    results = []
    monthly_tables = []
    portfolio_tables = []
    size_tables = []

    for (
        name,
        eval_dir,
        ensemble_name,
        params,
        has_config,
    ) in specs:

        verify_prediction_samples(
            eval_dir,
            data,
        )

        if has_config:

            verify_eval_config(
                eval_dir,
                data,
            )

        result = b.read_ensemble_result(
            name,
            eval_dir,
            ensemble_name,
            params,
            5,
        )

        ranking = pd.read_csv(
            eval_dir / "ranking_summary.csv"
        )

        ranking = ranking.loc[
            ranking["model"] == ensemble_name
        ].iloc[0]

        portfolio = pd.read_csv(
            eval_dir / "portfolio_summary.csv"
        )

        portfolio = portfolio.loc[
            portfolio["model"] == ensemble_name
        ]

        ew = portfolio.loc[
            portfolio["weight"] == "EW"
        ].iloc[0]

        vw = portfolio.loc[
            portfolio["weight"] == "VW"
        ].iloc[0]

        result["valid_ic_months"] = int(
            ranking["valid_ic_months"]
        )

        result["EW_months"] = int(
            ew["months"]
        )

        result["VW_months"] = int(
            vw["months"]
        )

        results.append(result)

        # Collect aligned monthly results.
        monthly = pd.read_csv(
            eval_dir / "monthly_ranking.csv"
        )

        monthly = monthly.loc[
            monthly["model"] == ensemble_name
        ].copy()

        monthly["model"] = name

        monthly_tables.append(
            monthly
        )

        monthly_portfolio = pd.read_csv(
            eval_dir / "monthly_portfolio.csv"
        )

        monthly_portfolio = (
            monthly_portfolio.loc[
                monthly_portfolio["model"]
                == ensemble_name
            ].copy()
        )

        monthly_portfolio["model"] = (
            name
        )

        portfolio_tables.append(
            monthly_portfolio
        )

        size = pd.read_csv(
            eval_dir / "size_quintile_summary.csv"
        )

        size = size.loc[
            size["model"] == ensemble_name
        ].copy()

        size["model"] = name

        size_tables.append(size)

        print(
            f"[PASS] Aligned evaluation: {name}"
        )

    comparison = pd.DataFrame(
        results
    )

    monthly_df = pd.concat(
        monthly_tables,
        ignore_index=True,
    )

    portfolio_df = pd.concat(
        portfolio_tables,
        ignore_index=True,
    )

    size_df = pd.concat(
        size_tables,
        ignore_index=True,
    )

    comparison.to_csv(
        OUT_DIR / "benchmark_comparison.csv",
        index=False,
    )

    monthly_df.to_csv(
        OUT_DIR / "all_monthly_ranking.csv",
        index=False,
    )

    portfolio_df.to_csv(
        OUT_DIR / "all_monthly_portfolio.csv",
        index=False,
    )

    size_df.to_csv(
        OUT_DIR / "all_size_quintile.csv",
        index=False,
    )

    return comparison, monthly_df, size_df


# ============================================================
# 14. Paired Monthly Rank IC Comparison
# ============================================================

def paired_ic_analysis(monthly):

    pivot = monthly.pivot(
        index="Date",
        columns="model",
        values="rank_ic",
    )

    pairs = [

        (
            "jkx_tuned",
            "JKX_CNN",
            "CNN tuning",
        ),

        (
            "dact_mlp",
            "jkx_tuned",
            "Day tokens and MLP head",
        ),

        (
            "dact",
            "dact_mlp",
            "Self-attention",
        ),

        (
            "dact_residual",
            "dact",
            "Residual CNN head",
        ),

        (
            "dact",
            "Day_Aligned_ViT_T3",
            "CNN contextual tokenization",
        ),

        (
            "dact",
            "JKX_CNN",
            "DACT vs original CNN",
        ),

        (
            "dact",
            "Vanilla_ViT_T3",
            "DACT vs vanilla ViT",
        ),
    ]

    rows = []

    for model_a, model_b, effect in pairs:

        if (
            model_a not in pivot.columns
            or model_b not in pivot.columns
        ):

            continue

        paired = pivot[[
            model_a,
            model_b,
        ]].dropna()

        delta = (
            paired[model_a]
            - paired[model_b]
        )

        rows.append({
            "effect": effect,
            "model_a": model_a,
            "model_b": model_b,
            "months": len(paired),
            "rank_ic_a": paired[
                model_a
            ].mean(),
            "rank_ic_b": paired[
                model_b
            ].mean(),
            "mean_delta_ic": delta.mean(),
            "std_delta_ic": delta.std(
                ddof=1
            ),
            "win_month_ratio": (
                (delta > 0).mean()
            ),
        })

    result = pd.DataFrame(
        rows
    )

    result.to_csv(
        OUT_DIR / "paired_ic_analysis.csv",
        index=False,
    )

    return result


# ============================================================
# 15. Print Final Comparison
# ============================================================

def print_comparison(
    comparison,
    paired,
    size,
):

    fmt = lambda x: f"{x:.6f}"

    print(
        "\n========== BENCHMARK CLASSIFICATION =========="
    )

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
            float_format=fmt,
        )
    )

    print(
        "\n========== BENCHMARK RANKING =========="
    )

    print(
        comparison[[
            "model",
            "rank_ic",
            "icir",
            "positive_ic_ratio",
            "ndcg_10pct",
            "monthly_auroc",
            "valid_ic_months",
        ]].to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        "\n========== BENCHMARK PORTFOLIO =========="
    )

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
            float_format=fmt,
        )
    )

    print(
        "\n========== PORTFOLIO COVERAGE =========="
    )

    print(
        comparison[[
            "model",
            "valid_ic_months",
            "EW_months",
            "VW_months",
        ]].to_string(index=False)
    )

    print(
        "\n========== PAIRED RANK IC =========="
    )

    if not paired.empty:

        print(
            paired.to_string(
                index=False,
                float_format=fmt,
            )
        )

    print(
        "\n========== SIZE QUINTILE RANK IC =========="
    )

    size_pivot = size.pivot(
        index="model",
        columns="size_quintile",
        values="rank_ic",
    )

    print(
        size_pivot.to_string(
            float_format=fmt
        )
    )

    if not comparison[
        [
            "valid_ic_months",
            "EW_months",
            "VW_months",
        ]
    ].eq(94).all().all():

        print(
            "[WARNING] Unequal month coverage. "
            "Compare portfolios on common months "
            "before interpreting Sharpe differences."
        )


# ============================================================
# 16. Main
# ============================================================

def main(args):

    start = time.perf_counter()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "\n========== DACT BENCHMARK =========="
    )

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

    # Test model architecture and gradient flow.
    verify_architectures()

    if args.verify_only:

        print(
            "[PASS] All architecture checks"
        )

        return

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Reuse exact JKX train/validation manifests.
    data = b.prepare_data()

    verify_vit_selection(
        data
    )

    # Replace only the in-memory model factory.
    # No original source files are modified.
    b.create_model = create_model

    for model_name in args.models:

        run_model(
            model_name,
            data,
            device,
            eval_only=args.eval_only,
        )

        # Update benchmark after each model completes.
        comparison, monthly, size = (
            collect_benchmarks(data)
        )

        paired = paired_ic_analysis(
            monthly
        )

        print_comparison(
            comparison,
            paired,
            size,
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
        "[NOTE] All models trained from scratch."
    )

    print(
        "[NOTE] Random validation diagnostic only."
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
# 17. CLI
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
        "--verify-only",
        action="store_true",
    )

    parser.add_argument(
        "--eval-only",
        action="store_true",
    )

    args = parser.parse_args()

    if len(set(args.models)) != len(args.models):

        raise ValueError(
            "Duplicate models"
        )

    main(args)
