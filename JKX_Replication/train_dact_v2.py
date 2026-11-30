
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import train_vit_benchmark as b
import train_dact as d

from train_jkx import JKXCNN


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

ROOT_DIR = Path(
    "outputs/dact_v2_benchmark"
)

SEEDS = [42, 43, 44, 45, 46]

TARGET = "Ret_month"

BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256

MAX_EPOCHS = 50
LR = 1e-4
PATIENCE = 10

DROPOUT = 0.1
AUX_WEIGHT = 0.25

BASE_MODELS = [
    "jkx_original",
    "jkx_tuned",
    "vanilla_vit",
    "day_aligned_vit",
    "dact",
]

NEW_MODELS = [
    "dact_flat",
    "dact_attnpool",
    "dual_branch",
    "dual_branch_aux",
]

MODEL_PARAMS = {
    "jkx_original": 708866,
    "jkx_tuned": 708866,
    "vanilla_vit": 710786,
    "day_aligned_vit": 721538,
    "dact": 711906,
    "dact_mlp": 711778,
    "dact_residual": 804068,
    "dact_flat": 714338,
    "dact_attnpool": 711971,
    "dual_branch": 1558414,
    "dual_branch_aux": 1558414,
}

ORIGINAL_RUN_EPOCH = b.run_epoch


# ============================================================
# 2. Utility
# ============================================================

def save_json(obj, path):

    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path):

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def count_params(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def init_weights(module):

    if isinstance(
        module,
        (nn.Linear, nn.Conv2d),
    ):

        nn.init.xavier_uniform_(
            module.weight
        )

        if module.bias is not None:
            nn.init.zeros_(module.bias)

    elif isinstance(module, nn.LayerNorm):

        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


# ============================================================
# 3. DACT V2: Readout Variants
# ============================================================

class DACTReadout(d.DACT):

    def __init__(self, pooling):

        super().__init__(
            mode="dact"
        )

        self.pooling = pooling

        if pooling == "flatten":

            self.head = nn.Linear(
                20 * 64,
                2,
            )

            self.head.apply(
                init_weights
            )

        elif pooling == "attention":

            self.attn_pool = nn.Linear(
                64,
                1,
            )

            # Uniform attention at initialization.
            nn.init.zeros_(
                self.attn_pool.weight
            )

            nn.init.zeros_(
                self.attn_pool.bias
            )

        else:

            raise ValueError(pooling)

    def forward(self, x):

        features = self.backbone(x)

        tokens = self.tokenize(
            features
        )

        tokens = self.embed_dropout(
            tokens + self.pos_embed
        )

        for block in self.blocks:
            tokens = block(tokens)

        tokens = self.norm(tokens)

        if self.pooling == "flatten":

            # [B, 20, 64] -> [B, 1280]
            pooled = tokens.flatten(1)

        else:

            # [B, 20, 1]
            weights = self.attn_pool(
                tokens
            )

            weights = torch.softmax(
                weights,
                dim=1,
            )

            # [B, 64]
            pooled = (
                weights * tokens
            ).sum(dim=1)

        logits = self.head(
            self.head_dropout(pooled)
        )

        return logits


# ============================================================
# 4. Independent Dual-Branch Architecture
# ============================================================

class DualBranchDACT(nn.Module):

    def __init__(self, aux_weight=0.0):

        super().__init__()

        self.aux_weight = aux_weight
        self.num_patches = 20

        # ----------------------------------------------------
        # Independent CNN branch
        # ----------------------------------------------------

        base = JKXCNN()

        self.cnn = nn.Sequential(
            *list(
                base.conv_layers.children()
            )[:3]
        )

        # [B, 256, 3, 60]
        # -> [B, 8, 3, 60]

        self.cnn_proj = nn.Conv2d(
            256,
            8,
            kernel_size=1,
        )

        # 8 * 3 * 60 = 1440
        self.cnn_embed = nn.Linear(
            1440,
            128,
        )

        self.cnn_norm = nn.LayerNorm(
            128
        )

        # ----------------------------------------------------
        # Independent Day-Aligned ViT branch
        # ----------------------------------------------------

        self.vit = b.StockViT(
            "day_aligned_vit"
        )

        # Return normalized CLS representation.
        self.vit.head = nn.Identity()
        self.vit.head_dropout = nn.Identity()

        # ----------------------------------------------------
        # Independent prediction heads
        # ----------------------------------------------------

        self.cnn_head = nn.Linear(
            128,
            2,
        )

        self.vit_head = nn.Linear(
            128,
            2,
        )

        self.branch_dropout = nn.Dropout(
            DROPOUT
        )

        # ----------------------------------------------------
        # Joint nonlinear fusion
        # ----------------------------------------------------

        self.fusion = nn.Sequential(

            nn.Linear(
                256,
                128,
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                128,
                2,
            ),
        )

        # Preserve original branch initialization.
        for module in [
            self.cnn_proj,
            self.cnn_embed,
            self.cnn_norm,
            self.cnn_head,
            self.vit_head,
            self.fusion,
        ]:

            module.apply(
                init_weights
            )

        # Begin with branch-logit averaging.
        # Learn the nonlinear correction afterward.
        nn.init.zeros_(
            self.fusion[-1].weight
        )

        nn.init.zeros_(
            self.fusion[-1].bias
        )

    def forward_parts(self, x):

        # CNN features.
        cnn_features = self.cnn(x)

        cnn_features = self.cnn_proj(
            cnn_features
        )

        cnn_features = self.cnn_embed(
            cnn_features.flatten(1)
        )

        cnn_features = self.cnn_norm(
            cnn_features
        )

        # ViT features.
        vit_features = self.vit(x)

        # Both branches: [B, 128]
        cnn_features = self.branch_dropout(
            cnn_features
        )

        vit_features = self.branch_dropout(
            vit_features
        )

        # Independent branch logits.
        cnn_logits = self.cnn_head(
            cnn_features
        )

        vit_logits = self.vit_head(
            vit_features
        )

        # Concatenated representation.
        combined = torch.cat(
            [
                cnn_features,
                vit_features,
            ],
            dim=1,
        )

        fusion_logits = self.fusion(
            combined
        )

        final_logits = (
            0.5 * (
                cnn_logits
                + vit_logits
            )
            + fusion_logits
        )

        return (
            final_logits,
            cnn_logits,
            vit_logits,
        )

    def forward(self, x):

        final_logits, _, _ = (
            self.forward_parts(x)
        )

        return final_logits


# ============================================================
# 5. Model Factory
# ============================================================

def create_model(model_name):

    if model_name == "jkx_original":

        model = JKXCNN()
        model.num_patches = 0

    elif model_name == "jkx_tuned":

        model, _ = d.create_model(
            "jkx_tuned"
        )

    elif model_name in [
        "vanilla_vit",
        "day_aligned_vit",
    ]:

        model = b.StockViT(
            model_name
        )

    elif model_name in [
        "dact",
        "dact_mlp",
        "dact_residual",
    ]:

        model = d.DACT(
            mode=model_name
        )

    elif model_name == "dact_flat":

        model = DACTReadout(
            pooling="flatten"
        )

    elif model_name == "dact_attnpool":

        model = DACTReadout(
            pooling="attention"
        )

    elif model_name == "dual_branch":

        model = DualBranchDACT(
            aux_weight=0.0
        )

    elif model_name == "dual_branch_aux":

        model = DualBranchDACT(
            aux_weight=AUX_WEIGHT
        )

    else:

        raise ValueError(
            model_name
        )

    params = count_params(model)

    expected = MODEL_PARAMS[
        model_name
    ]

    assert params == expected, (
        f"{model_name}: "
        f"actual={params:,}, "
        f"expected={expected:,}"
    )

    return model, params


# ============================================================
# 6. Auxiliary Loss Training
# ============================================================

def run_epoch(
    model,
    loader,
    criterion,
    device,
    mean,
    std,
    optimizer=None,
):

    use_aux = (
        isinstance(
            model,
            DualBranchDACT,
        )
        and model.aux_weight > 0
        and optimizer is not None
    )

    # Standard training or evaluation.
    if not use_aux:

        return ORIGINAL_RUN_EPOCH(
            model,
            loader,
            criterion,
            device,
            mean,
            std,
            optimizer,
        )

    # Auxiliary loss training only.
    model.train()

    total = 0
    total_correct = 0

    total_objective = 0.0
    total_fusion_loss = 0.0
    total_cnn_loss = 0.0
    total_vit_loss = 0.0

    for images, labels in loader:

        images = images.to(
            device,
            dtype=torch.float32,
            non_blocking=True,
        )

        labels = labels.to(
            device,
            non_blocking=True,
        )

        images = (
            images / 255.0 - mean
        ) / std

        optimizer.zero_grad(
            set_to_none=True
        )

        final_logits, cnn_logits, vit_logits = (
            model.forward_parts(images)
        )

        fusion_loss = criterion(
            final_logits,
            labels,
        )

        cnn_loss = criterion(
            cnn_logits,
            labels,
        )

        vit_loss = criterion(
            vit_logits,
            labels,
        )

        objective = (
            fusion_loss
            + model.aux_weight * cnn_loss
            + model.aux_weight * vit_loss
        )

        if not torch.isfinite(objective):

            raise RuntimeError(
                "Non-finite auxiliary loss"
            )

        objective.backward()

        optimizer.step()

        batch_size = labels.size(0)

        total += batch_size

        total_correct += (
            final_logits.argmax(dim=1)
            == labels
        ).sum().item()

        total_objective += (
            objective.item()
            * batch_size
        )

        total_fusion_loss += (
            fusion_loss.item()
            * batch_size
        )

        total_cnn_loss += (
            cnn_loss.item()
            * batch_size
        )

        total_vit_loss += (
            vit_loss.item()
            * batch_size
        )

    result = {
        # Report fusion CE for comparable logs.
        "loss": total_fusion_loss / total,

        "accuracy": (
            total_correct / total
        ),

        "objective": (
            total_objective / total
        ),

        "cnn_loss": (
            total_cnn_loss / total
        ),

        "vit_loss": (
            total_vit_loss / total
        ),
    }

    print(
        f"[AUX] "
        f"objective={result['objective']:.6f} "
        f"fusionCE={result['loss']:.6f} "
        f"cnnCE={result['cnn_loss']:.6f} "
        f"vitCE={result['vit_loss']:.6f}"
    )

    return result


# ============================================================
# 7. Architecture Verification
# ============================================================

def verify_architectures():

    print(
        "\n========== ARCHITECTURE =========="
    )

    for model_name in MODEL_PARAMS:

        model, params = create_model(
            model_name
        )

        model.train()

        x = torch.randn(
            2, 1, 64, 60
        )

        labels = torch.tensor(
            [0, 1],
            dtype=torch.long,
        )

        criterion = nn.CrossEntropyLoss()

        logits = model(x)

        assert logits.shape == (2, 2)

        assert torch.isfinite(
            logits
        ).all()

        if isinstance(
            model,
            DualBranchDACT,
        ):

            logits, cnn_logits, vit_logits = (
                model.forward_parts(x)
            )

            assert cnn_logits.shape == (2, 2)
            assert vit_logits.shape == (2, 2)

            loss = (
                criterion(logits, labels)
                + model.aux_weight
                * criterion(cnn_logits, labels)
                + model.aux_weight
                * criterion(vit_logits, labels)
            )

        else:

            loss = criterion(
                logits,
                labels,
            )

        loss.backward()

        for name, p in model.named_parameters():

            if p.requires_grad:

                assert p.grad is not None, (
                    f"No gradient: "
                    f"{model_name}/{name}"
                )

                assert torch.isfinite(
                    p.grad
                ).all()

        print(
            f"[PASS] {model_name:20s} "
            f"params={params:,} "
            f"output={tuple(logits.shape)} "
            f"forward=OK backward=OK"
        )

        del model


# ============================================================
# 8. Temporal Dataset Construction
# ============================================================

def save_manifest(meta, path):

    if path.exists():

        old = pd.read_parquet(
            path
        )

        pd.testing.assert_frame_equal(
            old.reset_index(drop=True),
            meta.reset_index(drop=True),
            check_dtype=False,
        )

    else:

        meta.to_parquet(
            path,
            index=False,
        )


def prepare_temporal_data(out_dir):

    print(
        "\n========== TEMPORAL DATASET =========="
    )

    data_dir = (
        out_dir / "dataset"
    )

    data_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    old_train = pd.read_parquet(
        JKX_DIR / "train_manifest.parquet"
    )

    old_val = pd.read_parquet(
        JKX_DIR / "val_manifest.parquet"
    )

    pool = pd.concat(
        [
            old_train,
            old_val,
        ],
        ignore_index=True,
    )

    pool["Date"] = pd.to_datetime(
        pool["Date"]
    )

    assert len(pool) == 186507

    assert not pool[
        "sample_id"
    ].duplicated().any()

    assert not pool.duplicated(
        ["Date", "StockID"]
    ).any()

    assert np.isfinite(
        pool[TARGET]
    ).all()

    assert np.array_equal(
        (pool[TARGET] > 0).astype(np.int64),
        pool["label"].to_numpy(),
    )

    # Train: January 1993 - November 1998
    train_meta = pool.loc[
        pool["Date"] < pd.Timestamp(
            "1998-12-01"
        )
    ].copy()

    # Purge December 1998 labels.
    purge_meta = pool.loc[
        (
            pool["Date"]
            >= pd.Timestamp("1998-12-01")
        )
        & (
            pool["Date"]
            < pd.Timestamp("1999-01-01")
        )
    ].copy()

    # Validation: January 1999 - October 2000
    val_meta = pool.loc[
        (
            pool["Date"]
            >= pd.Timestamp("1999-01-01")
        )
        & (
            pool["Date"]
            < pd.Timestamp("2000-11-01")
        )
    ].copy()

    train_meta["split"] = "train"
    val_meta["split"] = "val"
    purge_meta["split"] = "purge"

    train_meta = train_meta.sort_values(
        ["Date", "StockID"],
        kind="stable",
    ).reset_index(drop=True)

    val_meta = val_meta.sort_values(
        ["Date", "StockID"],
        kind="stable",
    ).reset_index(drop=True)

    purge_meta = purge_meta.sort_values(
        ["Date", "StockID"],
        kind="stable",
    ).reset_index(drop=True)

    assert (
        len(train_meta)
        + len(val_meta)
        + len(purge_meta)
        == len(pool)
    )

    assert (
        train_meta["Date"].max()
        < val_meta["Date"].min()
    )

    assert train_meta["Date"].nunique() == 71
    assert val_meta["Date"].nunique() == 22
    assert purge_meta["Date"].nunique() == 1

    assert not set(
        train_meta["sample_id"]
    ).intersection(
        val_meta["sample_id"]
    )

    train_path = (
        data_dir / "train_manifest.parquet"
    )

    val_path = (
        data_dir / "val_manifest.parquet"
    )

    save_manifest(
        train_meta,
        train_path,
    )

    save_manifest(
        val_meta,
        val_path,
    )

    save_manifest(
        purge_meta,
        data_dir / "purge_manifest.parquet",
    )

    train_images = b.load_images(
        train_meta,
        "TEMPORAL TRAIN",
    )

    val_images = b.load_images(
        val_meta,
        "TEMPORAL VAL",
    )

    # Never use validation images for normalization.
    mean, std = b.calculate_mean_std(
        train_images
    )

    mean = float(mean)
    std = float(std)

    assert std > 0

    save_json({
        "source": "temporal_training_only",
        "mean": mean,
        "std": std,
        "target": TARGET,
    }, data_dir / "normalization.json")

    print(
        f"Train: {len(train_meta):,} "
        f"months={train_meta['Date'].nunique()}"
    )

    print(
        f"Validation: {len(val_meta):,} "
        f"months={val_meta['Date'].nunique()}"
    )

    print(
        f"Purged: {len(purge_meta):,}"
    )

    print(
        f"Train period: "
        f"{train_meta['Date'].min().date()} "
        f"~ {train_meta['Date'].max().date()}"
    )

    print(
        f"Val period: "
        f"{val_meta['Date'].min().date()} "
        f"~ {val_meta['Date'].max().date()}"
    )

    print(f"Mean: {mean:.8f}")
    print(f"Std: {std:.8f}")

    print("[PASS] Chronological separation")
    print("[PASS] Boundary month purged")
    print("[PASS] Training-only normalization")
    print("[HOLDOUT] Test data not loaded")

    return {
        "train_meta": train_meta,
        "val_meta": val_meta,
        "train_images": train_images,
        "val_images": val_images,
        "mean": mean,
        "std": std,
        "train_hash": b.file_hash(
            train_path
        ),
        "val_hash": b.file_hash(
            val_path
        ),
    }


# ============================================================
# 9. Training Configuration
# ============================================================

def make_args(model_name):

    original = (
        model_name == "jkx_original"
    )

    return argparse.Namespace(
        seeds=SEEDS.copy(),

        lr=(
            1e-5 if original else LR
        ),

        patience=(
            2 if original else PATIENCE
        ),

        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        eval_batch_size=EVAL_BATCH_SIZE,
        eval_only=False,
    )


def check_config(
    model_name,
    model_dir,
    data,
    split,
    args,
):

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = {
        "version": "DACT_V2_1",
        "model": model_name,
        "split": split,

        "params": MODEL_PARAMS[
            model_name
        ],

        "lr": args.lr,
        "patience": args.patience,
        "epochs": args.epochs,
        "batch_size": args.batch_size,

        "optimizer": "Adam",
        "weight_decay": 0.0,

        "aux_weight": (
            AUX_WEIGHT
            if model_name == "dual_branch_aux"
            else 0.0
        ),

        "seeds": SEEDS.copy(),
        "target": TARGET,

        "mean": data["mean"],
        "std": data["std"],

        "train_hash": data["train_hash"],
        "val_hash": data["val_hash"],
    }

    path = (
        model_dir / "config.json"
    )

    if path.exists():

        if load_json(path) != config:

            raise RuntimeError(
                f"Configuration mismatch: "
                f"{model_dir}"
            )

    else:

        save_json(
            config,
            path,
        )


# ============================================================
# 10. Model Training
# ============================================================

def train_model(
    model_name,
    out_dir,
    data,
    split,
    device,
    eval_only,
):

    model_dir = (
        out_dir / model_name
    )

    args = make_args(
        model_name
    )

    check_config(
        model_name,
        model_dir,
        data,
        split,
        args,
    )

    print("\n" + "=" * 70)
    print(f"[MODEL] {model_name}")
    print(f"[SPLIT] {split}")
    print("=" * 70)

    rows = []

    for seed in SEEDS:

        if eval_only:

            result = load_json(
                model_dir
                / f"seed_{seed}"
                / "result.json"
            )

        else:

            result = b.train_seed(
                model_name,
                seed,
                data,
                model_dir,
                args,
                device,
            )

        d.verify_checkpoint(
            # Use local verification below because
            # train_dact only recognizes V1 models.
            model_name,
            seed,
            model_dir,
            data,
        ) if model_name in [
            "jkx_tuned",
            "dact",
            "dact_mlp",
            "dact_residual",
        ] else verify_checkpoint(
            model_name,
            seed,
            model_dir,
            data,
        )

        rows.append(result)

    results = pd.DataFrame(
        rows
    )

    results.to_csv(
        model_dir / "seed_results.csv",
        index=False,
    )

    print(
        "\n========== SEED MEAN / STD =========="
    )

    print(
        results[[
            "best_epoch",
            "loss",
            "accuracy",
            "macro_f1",
            "auroc",
            "mcc",
            "total_seconds",
        ]].agg(
            ["mean", "std"]
        ).to_string()
    )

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


def verify_checkpoint(
    model_name,
    seed,
    model_dir,
    data,
):

    checkpoint = torch.load(
        model_dir
        / f"seed_{seed}"
        / "best_model.pt",

        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["model"] == model_name
    assert checkpoint["seed"] == seed

    assert (
        checkpoint["params"]
        == MODEL_PARAMS[model_name]
    )

    assert checkpoint["target"] == TARGET

    assert (
        checkpoint["train_hash"]
        == data["train_hash"]
    )

    assert (
        checkpoint["val_hash"]
        == data["val_hash"]
    )

    assert checkpoint["mean"] == data["mean"]
    assert checkpoint["std"] == data["std"]


# ============================================================
# 11. Load Existing Predictions
# ============================================================

def random_reference_specs():

    return {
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

        "DACT": (
            DACT_DIR / "dact",
            "dact",
        ),

        "DACTMLP": (
            DACT_DIR / "dact_mlp",
            "dact_mlp",
        ),

        "DACTResidual": (
            DACT_DIR / "dact_residual",
            "dact_residual",
        ),
    }


DISPLAY_NAMES = {
    "jkx_original": "JKX",
    "jkx_tuned": "JKXTuned",
    "vanilla_vit": "Vanilla",
    "day_aligned_vit": "DayViT",
    "dact": "DACT",
    "dact_mlp": "DACTMLP",
    "dact_residual": "DACTResidual",
    "dact_flat": "DACTFlat",
    "dact_attnpool": "DACTAttnPool",
    "dual_branch": "DualBranch",
    "dual_branch_aux": "DualBranchAux",
}

PARAM_LOOKUP = {
    DISPLAY_NAMES[k]: v
    for k, v in MODEL_PARAMS.items()
}


def load_prediction(
    model_dir,
    prefix,
    meta,
    val_hash,
):

    eval_dir = (
        model_dir / "validation_evaluation"
    )

    path = (
        eval_dir / "predictions.parquet"
    )

    df = pd.read_parquet(
        path
    )

    assert not df[
        "sample_id"
    ].duplicated().any()

    assert set(
        df["sample_id"]
    ) == set(
        meta["sample_id"]
    )

    df = (
        df.set_index("sample_id")
        .loc[meta["sample_id"]]
        .reset_index()
    )

    df["Date"] = pd.to_datetime(
        df["Date"]
    )

    columns = [
        "sample_id",
        "Date",
        "StockID",
        "size_quintile",
        "cap_abs",
        "Ret_month",
        "label",
    ]

    pd.testing.assert_frame_equal(
        df[columns],
        meta[columns].reset_index(
            drop=True
        ),
        check_dtype=False,
        check_exact=True,
    )

    config_path = (
        eval_dir
        / "evaluation_config.json"
    )

    if config_path.exists():

        config = load_json(
            config_path
        )

        assert (
            config["val_hash"]
            == val_hash
        )

        assert sorted(
            config["seeds"]
        ) == SEEDS

    seed_scores = df[[
        f"{prefix}_seed{s}"
        for s in SEEDS
    ]].to_numpy(
        dtype=np.float64
    )

    scores = df[
        f"{prefix}_ensemble"
    ].to_numpy(
        dtype=np.float64
    )

    assert np.isfinite(
        seed_scores
    ).all()

    assert (
        (seed_scores >= 0)
        & (seed_scores <= 1)
    ).all()

    np.testing.assert_allclose(
        scores,
        seed_scores.mean(axis=1),
        atol=1e-8,
        rtol=1e-7,
    )

    return scores


def collect_predictions(
    out_dir,
    data,
    split,
):

    meta = data[
        "val_meta"
    ].copy()

    meta["cap_abs"] = (
        meta["MarketCap"].abs()
    )

    meta = meta.reset_index(
        drop=True
    )

    specs = {}

    if split == "random":

        specs.update(
            random_reference_specs()
        )

    for model_name in MODEL_PARAMS:

        model_dir = (
            out_dir / model_name
        )

        path = (
            model_dir
            / "validation_evaluation"
            / "predictions.parquet"
        )

        if path.exists():

            specs[
                DISPLAY_NAMES[model_name]
            ] = (
                model_dir,
                model_name,
            )

    predictions = {}

    for name, (model_dir, prefix) in specs.items():

        predictions[name] = load_prediction(
            model_dir,
            prefix,
            meta,
            data["val_hash"],
        )

        print(
            f"[PASS] Aligned prediction: {name}"
        )

    return (
        meta,
        pd.DataFrame(predictions),
    )


# ============================================================
# 12. Prespecified Ensemble Baselines
# ============================================================

ENSEMBLE_GROUPS = {
    "JKX+Vanilla": [
        "JKX",
        "Vanilla",
    ],

    "JKX+DayViT": [
        "JKX",
        "DayViT",
    ],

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
}


def build_candidates(
    meta,
    predictions,
):

    candidates = {}

    for name in predictions.columns:

        candidates[name] = {
            "scores": predictions[
                name
            ].to_numpy(),

            "members": [name],
            "method": "Individual",
        }

    dates = meta["Date"]

    ranks = predictions.groupby(
        dates,
        sort=False,
    ).rank(
        method="average"
    )

    counts = predictions.groupby(
        dates,
        sort=False,
    ).transform("size")

    ranks = (
        ranks - 0.5
    ).div(
        counts,
        axis=0,
    )

    for name, members in ENSEMBLE_GROUPS.items():

        if not all(
            m in predictions.columns
            for m in members
        ):

            continue

        for method, frame in [
            ("PROB", predictions),
            ("RANK", ranks),
        ]:

            candidates[
                f"{name}__{method}"
            ] = {
                "scores": frame[
                    members
                ].mean(
                    axis=1
                ).to_numpy(),

                "members": members,
                "method": method,
            }

    return candidates


# ============================================================
# 13. Common Evaluation
# ============================================================

def evaluate_candidate(
    name,
    candidate,
    meta,
):

    scores = candidate[
        "scores"
    ]

    method = candidate[
        "method"
    ]

    members = candidate[
        "members"
    ]

    if method == "RANK":

        classification = {
            "loss": np.nan,
            "accuracy": np.nan,
            "macro_f1": np.nan,
            "auroc": np.nan,
        }

    else:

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

    ranking = (
        b.summarize_ranking(monthly)
        .iloc[0]
    )

    if portfolio.empty:

        ew = {}
        vw = {}

    else:

        summary, _ = (
            b.summarize_portfolio(
                portfolio
            )
        )

        ew_rows = summary.loc[
            summary["weight"] == "EW"
        ]

        vw_rows = summary.loc[
            summary["weight"] == "VW"
        ]

        ew = (
            ew_rows.iloc[0]
            if len(ew_rows)
            else {}
        )

        vw = (
            vw_rows.iloc[0]
            if len(vw_rows)
            else {}
        )

    params = sum(
        PARAM_LOOKUP[m]
        for m in members
    )

    row = {
        "model": name,
        "method": method,
        "n_models": len(members),
        "params": params,

        "inference_params_5seed": (
            params * len(SEEDS)
        ),

        "loss": classification["loss"],
        "accuracy": classification["accuracy"],
        "macro_f1": classification["macro_f1"],
        "auroc": classification["auroc"],

        "rank_ic": ranking["rank_ic"],
        "icir": ranking["icir"],
        "ndcg_10pct": ranking["ndcg_10pct"],

        "positive_ic_ratio": (
            ranking["positive_ic_ratio"]
        ),

        "monthly_auroc": (
            ranking["monthly_auroc"]
        ),

        "EW_top10_excess": ew.get(
            "top10_excess_monthly",
            np.nan,
        ),

        "EW_hl_monthly": ew.get(
            "hl_monthly",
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

        "VW_hl_sharpe": vw.get(
            "hl_sharpe",
            np.nan,
        ),

        "valid_ic_months": int(
            ranking["valid_ic_months"]
        ),

        "EW_months": int(
            ew.get("months", 0)
        ),

        "VW_months": int(
            vw.get("months", 0)
        ),
    }

    return (
        row,
        monthly,
        size,
        portfolio,
        skipped,
    )


# ============================================================
# 14. Paired Monthly Comparison
# ============================================================

def paired_analysis(
    monthly,
    expected_months,
):

    pivot = monthly.pivot(
        index="Date",
        columns="model",
        values="rank_ic",
    )

    pairs = [
        (
            "DACTFlat",
            "DACT",
            "Flatten readout",
        ),

        (
            "DACTAttnPool",
            "DACT",
            "Attention pooling",
        ),

        (
            "DualBranchAux",
            "DualBranch",
            "Auxiliary loss",
        ),

        (
            "DualBranch",
            "JKX+DayViT__PROB",
            "Joint vs independent ensemble",
        ),

        (
            "DualBranchAux",
            "JKX+DayViT__RANK",
            "Auxiliary vs rank ensemble",
        ),

        (
            "DualBranchAux",
            "Baseline3__PROB",
            "Auxiliary vs three-model ensemble",
        ),

        (
            "DualBranchAux",
            "Core4__RANK",
            "Auxiliary vs four-model ensemble",
        ),
    ]

    rows = []

    for a, b_name, effect in pairs:

        if (
            a not in pivot.columns
            or b_name not in pivot.columns
        ):

            continue

        paired = pivot[[
            a,
            b_name,
        ]].dropna()

        delta = (
            paired[a]
            - paired[b_name]
        )

        rows.append({
            "effect": effect,
            "model_a": a,
            "model_b": b_name,

            "months": len(delta),

            "complete_coverage": (
                len(delta) == expected_months
            ),

            "rank_ic_a": (
                paired[a].mean()
            ),

            "rank_ic_b": (
                paired[b_name].mean()
            ),

            "mean_delta_ic": delta.mean(),

            "std_delta_ic": delta.std(
                ddof=1
            ),

            "win_month_ratio": (
                (delta > 0).mean()
            ),
        })

    return pd.DataFrame(
        rows
    )


# ============================================================
# 15. Benchmark Summary
# ============================================================

def compare_all(
    out_dir,
    data,
    split,
):

    meta, predictions = (
        collect_predictions(
            out_dir,
            data,
            split,
        )
    )

    if predictions.empty:

        print(
            "[WARNING] No completed predictions"
        )

        return

    expected_months = (
        meta["Date"].nunique()
    )

    candidates = build_candidates(
        meta,
        predictions,
    )

    rows = []
    monthly_tables = []
    size_tables = []
    portfolio_tables = []
    skipped_tables = []

    all_scores = {}

    for name, candidate in candidates.items():

        row, monthly, size, portfolio, skipped = (
            evaluate_candidate(
                name,
                candidate,
                meta,
            )
        )

        rows.append(row)

        monthly_tables.append(
            monthly
        )

        size_tables.append(
            size
        )

        portfolio_tables.append(
            portfolio
        )

        skipped_tables.append(
            skipped
        )

        all_scores[name] = (
            candidate["scores"]
        )

        print(
            f"[EVAL] {name:25s} "
            f"IC={row['rank_ic']:+.6f} "
            f"EW_SR={row['EW_hl_sharpe']:.4f} "
            f"VW_SR={row['VW_hl_sharpe']:.4f}"
        )

    summary = pd.DataFrame(
        rows
    )

    monthly = pd.concat(
        monthly_tables,
        ignore_index=True,
    )

    size = pd.concat(
        size_tables,
        ignore_index=True,
    )

    size_summary = b.summarize_size(
        size
    )

    paired = paired_analysis(
        monthly,
        expected_months,
    )

    tables = {
        "benchmark_comparison": summary,
        "monthly_ranking": monthly,
        "size_quintile_monthly": size,
        "size_quintile_summary": size_summary,
        "paired_ic_analysis": paired,

        "monthly_portfolio": pd.concat(
            portfolio_tables,
            ignore_index=True,
        ),

        "skipped_months": pd.concat(
            skipped_tables,
            ignore_index=True,
        ),
    }

    for name, table in tables.items():

        table.to_csv(
            out_dir / f"{name}.csv",
            index=False,
        )

    pd.concat(
        [
            meta,
            pd.DataFrame(all_scores),
        ],
        axis=1,
    ).to_parquet(
        out_dir / "combined_predictions.parquet",
        index=False,
    )

    fmt = lambda x: f"{x:.6f}"

    print(
        "\n========== FINAL CLASSIFICATION =========="
    )

    print(
        summary[[
            "model",
            "params",
            "loss",
            "accuracy",
            "macro_f1",
            "auroc",
        ]].to_string(
            index=False,
            float_format=fmt,
        )
    )

    print(
        "\n========== FINAL RANKING =========="
    )

    print(
        summary[[
            "model",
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
        summary[[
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
        "\n========== PAIRED IC =========="
    )

    if not paired.empty:

        print(
            paired.to_string(
                index=False,
                float_format=fmt,
            )
        )

    print(
        "\n========== SIZE QUINTILE =========="
    )

    print(
        size_summary.pivot(
            index="model",
            columns="size_quintile",
            values="rank_ic",
        ).to_string(
            float_format=fmt
        )
    )

    print(
        "\n========== INFERENCE CAPACITY =========="
    )

    print(
        summary[[
            "model",
            "n_models",
            "params",
            "inference_params_5seed",
        ]].to_string(
            index=False
        )
    )

    complete = summary[[
        "valid_ic_months",
        "EW_months",
        "VW_months",
    ]].eq(
        expected_months
    ).all(axis=1)

    print(
        f"\n[COVERAGE] "
        f"{complete.sum()}/{len(summary)} "
        "candidates complete"
    )

    if not complete.all():

        print(
            "[WARNING] Compare incomplete "
            "portfolios on common months only."
        )

    print(
        f"[SAVED] {out_dir}"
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
        "\n========== DACT V2 BENCHMARK =========="
    )

    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {device}")
    print(f"Split: {args.split}")

    if device.type == "cuda":

        print(
            f"GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    # Tuned ViT dropout.
    b.HEAD_DROPOUT = DROPOUT

    verify_architectures()

    if args.verify_only:

        print(
            "[PASS] All architecture checks"
        )

        return

    out_dir = (
        ROOT_DIR / args.split
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if args.split == "random":

        data = b.prepare_data()

        models = (
            args.models
            if args.models is not None
            else NEW_MODELS
        )

    else:

        data = prepare_temporal_data(
            out_dir
        )

        models = (
            args.models
            if args.models is not None
            else BASE_MODELS + NEW_MODELS
        )

    if len(set(models)) != len(models):

        raise ValueError(
            "Duplicate model names"
        )

    # Reuse the original training infrastructure.
    # Only the model factory and optional auxiliary
    # training step are replaced in memory.
    b.create_model = create_model
    b.run_epoch = run_epoch

    for model_name in models:

        train_model(
            model_name,
            out_dir,
            data,
            args.split,
            device,
            args.eval_only,
        )

        # Update comparisons after each model.
        compare_all(
            out_dir,
            data,
            args.split,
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
        "[NOTE] All new models trained from scratch "
        "unless completed checkpoints were reused."
    )

    print(
        "[NOTE] Validation results only."
    )

    print(
        "[NOTE] Gross returns without transaction costs."
    )

    print(
        "[HOLDOUT] Test images not accessed."
    )

    print(
        f"[SAVED] {out_dir.resolve()}"
    )


# ============================================================
# 17. CLI
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=[
            "random",
            "temporal",
        ],
        default="random",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_PARAMS),
        default=None,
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
