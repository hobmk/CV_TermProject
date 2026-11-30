from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# Paths
# =========================================================
ROOT = Path("outputs/final_test_i20_r20_monthly")
OUT = Path("cvpr_regenerated_figures")
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_DIR = ROOT / "random"
TEMPORAL_DIR = ROOT / "temporal"

# =========================================================
# Matplotlib style: Times-like font for CVPR
# =========================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",

    "font.size": 10,
    "axes.titlesize": 10,
    "axes.titleweight": "normal",
    "axes.labelsize": 10,

    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,

    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.35,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
})

# =========================================================
# Model names
# =========================================================
DISPLAY_MAP = {
    "JKX": "JKX CNN",
    "JKXTuned": "JKX-Tuned",
    "Vanilla": "Vanilla ViT",
    "DayViT": "Day-Aligned ViT",
    "DACTMLP": "DACT-MLP",
    "DACT": "DACT",
    "DACTResidual": "DACT-Residual",
    "DACTFlat": "DACT-Flat",
    "DACTAttnPool": "DACT-AttnPool",
    "DualBranch": "Dual-Branch",
    "DualBranchAux": "Dual-Branch-Aux",
    "JKX+Vanilla__PROB": "JKX + Vanilla (P)",
    "JKX+Vanilla__RANK": "JKX + Vanilla (R)",
    "JKX+DayViT__PROB": "JKX + DayViT (P)",
    "JKX+DayViT__RANK": "JKX + DayViT (R)",
    "Baseline3__PROB": "Baseline3 (P)",
    "Baseline3__RANK": "Baseline3 (R)",
    "Core4__PROB": "Core4 (P)",
    "Core4__RANK": "Core4 (R)",
}

# Random ordering 기준
RANDOM_ORDER = [
    "Core4__RANK",
    "Core4__PROB",
    "Baseline3__RANK",
    "Baseline3__PROB",
    "JKX+DayViT__RANK",
    "DayViT",
    "JKX+DayViT__PROB",
    "DualBranch",
    "DACTAttnPool",
    "DualBranchAux",
    "JKX+Vanilla__RANK",
    "DACT",
    "JKX+Vanilla__PROB",
    "DACTMLP",
    "Vanilla",
    "JKX",
    "DACTFlat",
    "DACTResidual",
    "JKXTuned",
]

MAIN_MODELS = [
    "JKX",
    "JKXTuned",
    "Vanilla",
    "DayViT",
    "DACT",
    "DACTAttnPool",
    "DualBranch",
    "Core4__PROB",
]

SIZE_MODELS = ["JKX", "DayViT", "DACT", "DACTAttnPool"]

# Colors
COLOR_PROPOSED = "#11856f"
COLOR_OTHER = "#8ca3b8"
COLOR_GRID = "#b0b0b0"

LINE_COLORS = {
    "JKX": "#4C78A8",
    "JKXTuned": "#F58518",
    "Vanilla": "#9D9D9D",
    "DayViT": "#54A24B",
    "DACT": "#7E57C2",
    "DACTAttnPool": "#11856f",
    "DualBranch": "#E45756",
    "Core4__PROB": "#B279A2",
}

LINE_STYLES = {
    "JKX": "--",
    "JKXTuned": ":",
    "Vanilla": "--",
    "DayViT": "-.",
    "DACT": "-",
    "DACTAttnPool": "-",
    "DualBranch": ":",
    "Core4__PROB": "-",
}

LINE_WIDTHS = {
    "DACTAttnPool": 2.2
}

# =========================================================
# Load data
# =========================================================
random_bench = pd.read_csv(RANDOM_DIR / "benchmark_comparison.csv")
temporal_bench = pd.read_csv(TEMPORAL_DIR / "benchmark_comparison.csv")

random_port = pd.read_csv(RANDOM_DIR / "monthly_portfolio.csv", parse_dates=["Date"])
temporal_port = pd.read_csv(TEMPORAL_DIR / "monthly_portfolio.csv", parse_dates=["Date"])

random_size = pd.read_csv(RANDOM_DIR / "size_quintile_summary.csv")
temporal_size = pd.read_csv(TEMPORAL_DIR / "size_quintile_summary.csv")

random_attn = pd.read_csv(RANDOM_DIR / "attention_mean.csv")
temporal_attn = pd.read_csv(TEMPORAL_DIR / "attention_mean.csv")

# =========================================================
# Helpers
# =========================================================
def show_name(model):
    return DISPLAY_MAP.get(model, model)

def get_rank_ic_map(df):
    return dict(zip(df["model"], df["rank_ic"]))

def add_grid(ax, axis="x"):
    if axis == "x":
        ax.xaxis.grid(True, color=COLOR_GRID)
    elif axis == "y":
        ax.yaxis.grid(True, color=COLOR_GRID)

# =========================================================
# Figure 2: ranking benchmark
# =========================================================
def make_fig2():
    rand_map = get_rank_ic_map(random_bench)
    temp_map = get_rank_ic_map(temporal_bench)

    labels = [show_name(m) for m in RANDOM_ORDER]
    rand_vals = [rand_map.get(m, np.nan) for m in RANDOM_ORDER]
    temp_vals = [temp_map.get(m, np.nan) for m in RANDOM_ORDER]

    y = np.arange(len(RANDOM_ORDER))

    fig, axes = plt.subplots(1, 2, figsize=(6.875, 4.9), sharey=True)

    for ax, vals, title, mapping in zip(
        axes,
        [rand_vals, temp_vals],
        ["(a) Random checkpoint", "(b) Temporal checkpoint"],
        [rand_map, temp_map]
    ):
        colors = []
        for m in RANDOM_ORDER:
            if m == "DACTAttnPool":
                colors.append(COLOR_PROPOSED)
            else:
                colors.append(COLOR_OTHER)

        clean_vals = [0 if pd.isna(v) else v for v in vals]
        ax.barh(y, clean_vals, color=colors, edgecolor="none", height=0.72)

        # Missing values → dash instead of N/A
        for yi, (m, v) in enumerate(zip(RANDOM_ORDER, vals)):
            if pd.isna(v):
                ax.text(0.0012, yi, "—", va="center", ha="left", fontsize=10)

        ax.set_title(title, pad=6)
        ax.set_xlim(0, 0.065)
        ax.set_xlabel("Mean monthly Rank IC")
        add_grid(ax, axis="x")
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)

    axes[0].tick_params(axis="y", labelleft=True)
    axes[1].tick_params(axis="y", labelleft=False)

    axes[0].invert_yaxis()

    fig.tight_layout()
    fig.savefig(OUT / "fig2_rank_ic.pdf")
    fig.savefig(OUT / "fig2_rank_ic.png", dpi=300)
    plt.close(fig)

# =========================================================
# Figure 3: cumulative H-L EW returns
# =========================================================
def make_fig3():
    fig, axes = plt.subplots(1, 2, figsize=(6.875, 3.8), sharey=True)

    datasets = [
        ("(a) Random checkpoint", random_port),
        ("(b) Temporal checkpoint", temporal_port),
    ]

    for ax, (title, df) in zip(axes, datasets):
        for model in MAIN_MODELS:
            sub = df[(df["model"] == model) & (df["weight"] == "EW")].sort_values("Date")
            if sub.empty:
                continue

            y = sub["hl"].cumsum()
            x = sub["Date"]

            ax.plot(
                x, y,
                label=show_name(model),
                color=LINE_COLORS.get(model, None),
                linestyle=LINE_STYLES.get(model, "-"),
                linewidth=LINE_WIDTHS.get(model, 1.3),
            )

        ax.set_title(title, pad=6)
        ax.set_xlabel("Date")
        add_grid(ax, axis="y")
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Cumulative H−L return")

    # 공통 범례
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02)
    )

    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(OUT / "fig3_cumulative_hl_EW.pdf")
    fig.savefig(OUT / "fig3_cumulative_hl_EW.png", dpi=300)
    plt.close(fig)

# =========================================================
# Figure 4: size quintile + attention
# =========================================================
def make_fig4():
    fig, axes = plt.subplots(2, 2, figsize=(6.875, 5.4))
    axes = axes.ravel()

    # (a) random size
    for model in SIZE_MODELS:
        sub = random_size[random_size["model"] == model].sort_values("size_quintile")
        if sub.empty:
            continue
        axes[0].plot(
            sub["size_quintile"],
            sub["rank_ic"],
            marker="o",
            label=show_name(model),
            color=LINE_COLORS.get(model, None),
            linewidth=LINE_WIDTHS.get(model, 1.3),
            markersize=3.5,
        )
    axes[0].set_title("(a) Size quintiles: random", pad=6)
    axes[0].set_ylabel("Rank IC")
    axes[0].set_xticks([1,2,3,4,5], ["Q1","Q2","Q3","Q4","Q5"])
    add_grid(axes[0], axis="y")
    axes[0].set_axisbelow(True)

    # (b) temporal size
    for model in SIZE_MODELS:
        sub = temporal_size[temporal_size["model"] == model].sort_values("size_quintile")
        if sub.empty:
            continue
        axes[1].plot(
            sub["size_quintile"],
            sub["rank_ic"],
            marker="o",
            label=show_name(model),
            color=LINE_COLORS.get(model, None),
            linewidth=LINE_WIDTHS.get(model, 1.3),
            markersize=3.5,
        )
    axes[1].set_title("(b) Size quintiles: temporal", pad=6)
    axes[1].set_xticks([1,2,3,4,5], ["Q1","Q2","Q3","Q4","Q5"])
    add_grid(axes[1], axis="y")
    axes[1].set_axisbelow(True)

    # (c) random attention
    axes[2].bar(random_attn["day"], random_attn["attention"], color=COLOR_PROPOSED, edgecolor="none")
    axes[2].axhline(0.05, color="gray", linestyle="--", linewidth=1.0, label="Uniform pooling")
    axes[2].set_title("(c) Pooling weights: random", pad=6)
    axes[2].set_xlabel("Trading day (oldest to newest)")
    axes[2].set_ylabel("Mean attention weight")
    axes[2].set_xticks(range(1, 21))
    add_grid(axes[2], axis="y")
    axes[2].set_axisbelow(True)

    # (d) temporal attention
    axes[3].bar(temporal_attn["day"], temporal_attn["attention"], color=COLOR_PROPOSED, edgecolor="none")
    axes[3].axhline(0.05, color="gray", linestyle="--", linewidth=1.0, label="Uniform pooling")
    axes[3].set_title("(d) Pooling weights: temporal", pad=6)
    axes[3].set_xlabel("Trading day (oldest to newest)")
    axes[3].set_xticks(range(1, 21))
    add_grid(axes[3], axis="y")
    axes[3].set_axisbelow(True)

    # 공통 범례(상단 line plot)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01))

    # attention 범례
    for ax in [axes[2], axes[3]]:
        ax.legend(frameon=False, loc="upper left")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "fig4_size_attention.pdf")
    fig.savefig(OUT / "fig4_size_attention.png", dpi=300)
    plt.close(fig)

# =========================================================
# Run
# =========================================================
if __name__ == "__main__":
    make_fig2()
    make_fig3()
    make_fig4()

    print(f"[SAVED] {OUT.resolve()}")
    print("Generated:")
    print(" - fig2_rank_ic.pdf")
    print(" - fig3_cumulative_hl_EW.pdf")
    print(" - fig4_size_attention.pdf")