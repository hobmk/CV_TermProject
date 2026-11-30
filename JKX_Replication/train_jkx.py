
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
)


# ============================================================
# 1. Configuration
# ============================================================

RAW_DIR = Path("data/raw/monthly_20d")

DATA_DIR = Path(
    "data/processed/jkx_stratified2000"
)

OUT_DIR = Path(
    "outputs/jkx_cnn_i20_r20_monthly"
)

HEIGHT = 64
WIDTH = 60

EXPECTED_PARAMS = 708866

SPLIT_SEED = 42
TRAIN_RATIO = 0.7


# ============================================================
# 2. Seed
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True


# ============================================================
# 3. Official JKX CNN
# ============================================================

class JKXCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv_layers = nn.Sequential(

            # Block 1
            nn.Sequential(
                nn.Conv2d(
                    in_channels=1,
                    out_channels=64,
                    kernel_size=(5, 3),
                    stride=(3, 1),
                    padding=(2, 1),
                    dilation=(2, 1),
                ),
                nn.BatchNorm2d(64),
                nn.LeakyReLU(),
                nn.MaxPool2d(
                    kernel_size=(2, 1),
                    ceil_mode=True,
                ),
            ),

            # Block 2
            nn.Sequential(
                nn.Conv2d(
                    in_channels=64,
                    out_channels=128,
                    kernel_size=(5, 3),
                    stride=(1, 1),
                    padding=(2, 1),
                    dilation=(1, 1),
                ),
                nn.BatchNorm2d(128),
                nn.LeakyReLU(),
                nn.MaxPool2d(
                    kernel_size=(2, 1),
                    ceil_mode=True,
                ),
            ),

            # Block 3
            nn.Sequential(
                nn.Conv2d(
                    in_channels=128,
                    out_channels=256,
                    kernel_size=(5, 3),
                    stride=(1, 1),
                    padding=(2, 1),
                    dilation=(1, 1),
                ),
                nn.BatchNorm2d(256),
                nn.LeakyReLU(),
                nn.MaxPool2d(
                    kernel_size=(2, 1),
                    ceil_mode=True,
                ),
            ),

            nn.Flatten(),
            nn.Dropout(p=0.5),
        )

        # Same dummy forward approach as official code.
        dummy = torch.rand(1, 1, HEIGHT, WIDTH)

        with torch.no_grad():
            features = self.conv_layers(dummy)

        flatten_size = features.shape[1]

        assert flatten_size == 46080, (
            f"Unexpected flatten size: {flatten_size}"
        )

        self.fc = nn.Linear(flatten_size, 2)

        self.apply(self.init_weights)

    @staticmethod
    def init_weights(module):

        if isinstance(module, nn.Conv2d):
            nn.init.xavier_uniform_(module.weight)

        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.constant_(module.bias, 0.01)

    def forward(self, x):

        x = self.conv_layers(x)
        x = self.fc(x)

        return x


# ============================================================
# 4. Dataset Split
# ============================================================

def prepare_metadata():

    print("\n========== PREPARE DATA ==========")

    # Read development rows only.
    meta = pd.read_parquet(
        DATA_DIR / "metadata.parquet",
        filters=[("period", "==", "development")],
    )

    meta["Date"] = pd.to_datetime(meta["Date"])

    meta = meta.sort_values(
        ["Date", "StockID"],
        kind="stable",
    ).reset_index(drop=True)

    # Check previously selected universe.
    assert len(meta) == 192000

    assert meta.groupby("Date").size().eq(
        2000
    ).all()

    assert meta.groupby(
        ["Date", "size_quintile"]
    ).size().eq(400).all()

    # Official I20/R20 target: next monthly return.
    returns = pd.to_numeric(
        meta["Ret_month"],
        errors="coerce",
    )

    valid_label = (
        np.isfinite(returns)
        & (returns >= -1.0)
    )

    # Retain the previously agreed conservative purge.
    boundary = (
        (meta["Date"].dt.year == 2000)
        & (meta["Date"].dt.month >= 11)
    )

    eligible = meta.loc[
        valid_label & ~boundary
    ].copy()

    eligible["label"] = (
        eligible["Ret_month"] > 0
    ).astype(np.int64)

    eligible = eligible.reset_index(drop=True)

    # Fixed split shared by all benchmark models.
    rng = np.random.default_rng(SPLIT_SEED)

    idx = rng.permutation(len(eligible))

    n_train = int(len(idx) * TRAIN_RATIO)

    train_meta = eligible.iloc[
        idx[:n_train]
    ].copy()

    val_meta = eligible.iloc[
        idx[n_train:]
    ].copy()

    train_meta["split"] = "train"
    val_meta["split"] = "val"

    train_meta = train_meta.reset_index(drop=True)
    val_meta = val_meta.reset_index(drop=True)

    assert not set(
        train_meta["sample_id"]
    ).intersection(
        val_meta["sample_id"]
    )

    assert train_meta["Date"].max().year <= 2000
    assert val_meta["Date"].max().year <= 2000

    print(f"Selected development: {len(meta):,}")
    print(f"Boundary excluded:    {boundary.sum():,}")

    print(
        "Invalid monthly return:",
        f"{((~boundary) & (~valid_label)).sum():,}",
    )

    print(f"Train: {len(train_meta):,}")
    print(f"Val:   {len(val_meta):,}")

    print(
        f"Train up ratio: "
        f"{train_meta['label'].mean():.4f}"
    )

    print(
        f"Val up ratio: "
        f"{val_meta['label'].mean():.4f}"
    )

    return train_meta, val_meta


# ============================================================
# 5. Load Original Images
# ============================================================

def load_images(meta, name):

    start = time.perf_counter()

    output = np.empty(
        (len(meta), 1, HEIGHT, WIDTH),
        dtype=np.uint8,
    )

    for year, group in meta.groupby(
        "source_year",
        sort=True,
    ):

        image_path = RAW_DIR / (
            f"20d_month_has_vb_[20]_ma_"
            f"{year}_images.dat"
        )

        file_bytes = image_path.stat().st_size

        assert file_bytes % (
            HEIGHT * WIDTH
        ) == 0

        n_images = file_bytes // (
            HEIGHT * WIDTH
        )

        images = np.memmap(
            image_path,
            dtype=np.uint8,
            mode="r",
            shape=(
                n_images,
                HEIGHT,
                WIDTH,
            ),
        )

        source_rows = group[
            "source_row"
        ].to_numpy(dtype=np.int64)

        destination_rows = group.index.to_numpy(
            dtype=np.int64
        )

        assert source_rows.min() >= 0
        assert source_rows.max() < n_images

        output[
            destination_rows, 0
        ] = images[source_rows]

        del images

        print(
            f"[LOAD] {name} "
            f"year={year} "
            f"images={len(group):,}",
            flush=True,
        )

    print(
        f"[LOADED] {name} "
        f"shape={output.shape} "
        f"RAM={output.nbytes / 1024**2:.1f} MiB "
        f"time={time.perf_counter() - start:.1f}s"
    )

    return output


# ============================================================
# 6. Train-Only Normalization
# ============================================================

def calculate_mean_std(images):

    white_pixels = 0

    for start in range(0, len(images), 2048):

        block = images[start:start + 2048]

        nonzero = np.count_nonzero(block)
        white = np.count_nonzero(block == 255)

        if nonzero != white:
            raise ValueError(
                "Unexpected non-binary image pixels"
            )

        white_pixels += white

    # Binary images scaled to [0, 1].
    mean = white_pixels / images.size

    std = np.sqrt(mean * (1.0 - mean))

    if std <= 0:
        raise ValueError(
            "Invalid training standard deviation"
        )

    return float(mean), float(std)


# ============================================================
# 7. DataLoader
# ============================================================

def make_loader(
    images,
    meta,
    batch_size,
    shuffle,
    seed,
):

    x = torch.from_numpy(images)

    y = torch.from_numpy(
        meta["label"].to_numpy(dtype=np.int64)
    )

    dataset = TensorDataset(x, y)

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
    )


# ============================================================
# 8. Classification Metrics
# ============================================================

def classification_metrics(y_true, prob):

    pred = (prob > 0.5).astype(np.int64)

    return {
        "accuracy": float(
            accuracy_score(y_true, pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true, pred
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                pred,
                average="macro",
                zero_division=0,
            )
        ),

        "auroc": float(
            roc_auc_score(y_true, prob)
        ),

        "mcc": float(
            matthews_corrcoef(y_true, pred)
        ),

        "true_up_ratio": float(
            y_true.mean()
        ),

        "pred_up_ratio": float(
            pred.mean()
        ),

        "mean_prob": float(
            prob.mean()
        ),

        "std_prob": float(
            prob.std()
        ),
    }


# ============================================================
# 9. Single Epoch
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

    training = optimizer is not None

    model.train(training)

    total_loss = torch.zeros(
        (), device=device
    )

    total_correct = torch.zeros(
        (), device=device
    )

    total_samples = 0

    all_prob = []
    all_labels = []

    with torch.set_grad_enabled(training):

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

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)

            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)

            total_loss += (
                loss.detach() * batch_size
            )

            total_correct += (
                logits.argmax(dim=1) == labels
            ).sum()

            total_samples += batch_size

            if not training:

                prob = torch.softmax(
                    logits, dim=1
                )[:, 1]

                all_prob.append(
                    prob.detach().cpu().numpy()
                )

                all_labels.append(
                    labels.cpu().numpy()
                )

    metrics = {
        "loss": (
            total_loss.item() / total_samples
        ),
        "accuracy": (
            total_correct.item() / total_samples
        ),
    }

    if not training:

        probabilities = np.concatenate(all_prob)
        labels = np.concatenate(all_labels)

        metrics.update(
            classification_metrics(
                labels,
                probabilities,
            )
        )

    return metrics


# ============================================================
# 10. Train One Seed
# ============================================================

def train_one_seed(
    seed,
    train_images,
    val_images,
    train_meta,
    val_meta,
    mean,
    std,
    args,
    device,
):

    set_seed(seed)

    seed_dir = OUT_DIR / f"seed_{seed}"

    seed_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = seed_dir / "best_model.pt"

    if checkpoint_path.exists():

        raise FileExistsError(
            f"Checkpoint already exists: "
            f"{checkpoint_path}"
        )

    train_loader = make_loader(
        train_images,
        train_meta,
        args.batch_size,
        True,
        seed,
    )

    val_loader = make_loader(
        val_images,
        val_meta,
        args.batch_size,
        False,
        seed,
    )

    model = JKXCNN().to(device)

    params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert params == EXPECTED_PARAMS, (
        f"Unexpected params: {params:,}"
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.0,
    )

    best_loss = float("inf")
    best_epoch = 0
    stale = 0

    history = []

    start = time.perf_counter()

    print("\n========== TRAINING ==========")
    print(f"Seed: {seed}")
    print(f"Device: {device}")
    print(f"Parameters: {params:,}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Max epochs: {args.epochs}")
    print(f"Patience: {args.patience}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):

        epoch_start = time.perf_counter()

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            mean,
            std,
            optimizer,
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            mean,
            std,
        )

        if not np.isfinite(val_metrics["loss"]):
            raise RuntimeError(
                "Non-finite validation loss"
            )

        improved = (
            val_metrics["loss"] < best_loss
        )

        if improved:

            best_loss = val_metrics["loss"]
            best_epoch = epoch

            stale = 0

            checkpoint = {
                "model_state_dict": {
                    k: v.detach().cpu()
                    for k, v
                    in model.state_dict().items()
                },

                "seed": seed,
                "best_epoch": best_epoch,
                "val_metrics": val_metrics,

                "mean": mean,
                "std": std,

                "target": "Ret_month",
                "params": params,

                "input_shape": [1, 64, 60],
                "architecture": "JKX_CNN_I20",
                "split_seed": SPLIT_SEED,
            }

            torch.save(
                checkpoint,
                checkpoint_path,
            )

        else:

            stale += 1

        epoch_time = (
            time.perf_counter() - epoch_start
        )

        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],

            **{
                f"val_{k}": v
                for k, v in val_metrics.items()
            },

            "best_epoch": best_epoch,
            "stale": stale,
            "epoch_seconds": epoch_time,
        }

        history.append(record)

        pd.DataFrame(history).to_csv(
            seed_dir / "history.csv",
            index=False,
        )

        print(
            f"[EPOCH] "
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
            f"time={epoch_time:.1f}s",
            flush=True,
        )

        if stale >= args.patience:

            print(
                f"[EARLY STOP] epoch={epoch} "
                f"best_epoch={best_epoch}"
            )

            break

    elapsed = time.perf_counter() - start

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    result = {
        "seed": seed,
        "best_epoch": best_epoch,
        "params": params,
        "total_seconds": elapsed,
        **checkpoint["val_metrics"],
    }

    if device.type == "cuda":

        result["peak_gpu_memory_gib"] = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

    with open(
        seed_dir / "result.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(result, f, indent=2)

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

        # FP32 baseline: disable reduced precision TF32.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_meta, val_meta = prepare_metadata()

    train_meta.to_parquet(
        OUT_DIR / "train_manifest.parquet",
        index=False,
    )

    val_meta.to_parquet(
        OUT_DIR / "val_manifest.parquet",
        index=False,
    )

    train_images = load_images(
        train_meta, "TRAIN"
    )

    val_images = load_images(
        val_meta, "VAL"
    )

    mean, std = calculate_mean_std(
        train_images
    )

    normalization = {
        "mean": mean,
        "std": std,
        "source": "training_only",
        "target": "Ret_month",
    }

    print("\n========== NORMALIZATION ==========")
    print(f"Mean: {mean:.8f}")
    print(f"Std:  {std:.8f}")

    with open(
        OUT_DIR / "normalization.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            normalization,
            f,
            indent=2,
        )

    # Architecture verification.
    model = JKXCNN()

    x = torch.zeros(
        2, 1, HEIGHT, WIDTH
    )

    print("\n========== ARCHITECTURE ==========")
    print(f"Input: {tuple(x.shape)}")

    model.eval()

    with torch.no_grad():

        for i in range(3):

            x = model.conv_layers[i](x)

            print(
                f"Block {i + 1}: "
                f"{tuple(x.shape)}"
            )

        x = model.conv_layers[3](x)

        print(f"Flatten: {tuple(x.shape)}")

        x = model.fc(x)

        print(f"Output: {tuple(x.shape)}")

    params = sum(
        p.numel()
        for p in model.parameters()
    )

    assert params == EXPECTED_PARAMS

    print(f"Parameters: {params:,}")

    del model

    for seed in args.seeds:

        train_one_seed(
            seed=seed,
            train_images=train_images,
            val_images=val_images,
            train_meta=train_meta,
            val_meta=val_meta,
            mean=mean,
            std=std,
            args=args,
            device=device,
        )

    # Combine completed seed results.
    results = []

    for path in sorted(
        OUT_DIR.glob("seed_*/result.json")
    ):

        with open(
            path, encoding="utf-8"
        ) as f:

            results.append(json.load(f))

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUT_DIR / "seed_results.csv",
        index=False,
    )

    print("\n========== SEED RESULTS ==========")

    columns = [
        "seed",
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
        result_df[columns].to_string(
            index=False
        )
    )

    print("\n========== MEAN / STD ==========")

    print(
        result_df[
            columns[1:]
        ].agg(["mean", "std"]).to_string()
    )

    print("\n[HOLDOUT] Test images not accessed")
    print(f"[SAVED] {OUT_DIR.resolve()}")


# ============================================================
# 12. Arguments
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42],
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
        "--lr",
        type=float,
        default=1e-5,
    )

    args = parser.parse_args()

    main(args)
