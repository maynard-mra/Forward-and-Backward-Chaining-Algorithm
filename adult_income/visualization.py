# Note: Portions of this visualisation script were drafted with AI assistance
# in accordance with module assessment guidelines for documenting AI tool usage.

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


from .paths import DATA_DIR, FIGURES_DIR
from .evaluation import evaluate_test_data


def load_training_data(filepath: str | Path = DATA_DIR / "adult_train.csv") -> pd.DataFrame:
    """Loads the preprocessed training split without turning 'None' into NaN."""
    df = pd.read_csv(filepath, keep_default_na=False)

    # Derive Layer 1 symbolic categories for exploratory visualisation
    df["AcademicTier"] = np.select(
        [
            df["education"].isin(["Masters", "Prof-school", "Doctorate"]),
            df["education"].isin(["Bachelors", "Some-college", "Assoc-acdm", "Assoc-voc"]),
        ],
        ["Advanced", "HigherEd"],
        default="SecondaryOrLower",
    )

    df["HouseholdProfile"] = np.where(
        df["marital.status"].isin(["Married-civ-spouse", "Married-AF-spouse"]),
        "DualSpouse",
        "SingleHead",
    )

    df["OriginStatus"] = np.select(
        [
            df["native.country"] == "United-States",
            df["native.country"] == "Unknown",
        ],
        ["US_Native", "Unknown"],
        default="ForeignBorn",
    )

    return df


def plot_class_imbalance(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    """Figure 1: Illustrates the target class imbalance in the training split."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    counts = df["income"].value_counts().reindex(["<=50K", ">50K"])
    bars = ax.bar(
        counts.index,
        counts.values,
        color=["#3B6998", "#D96B43"],
        edgecolor="black",
        width=0.55,
    )

    ax.set_title("Target Income Distribution (80% Training Split)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Annual Income Class", fontsize=10)
    ax.set_ylabel("Number of Records", fontsize=10)
    ax.set_ylim(0, max(counts.values) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for bar, val in zip(bars, counts.values):
        pct = (val / len(df)) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 350,
            f"{val:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig1_class_imbalance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_continuous_binning_rates(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    """Figure 2: Shows >50K income rates across discretised continuous bins."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    specs = [
        ("AgeGroup", ["Young", "PrimeWorking", "Senior"], "Age Group", "#4C72B0"),
        ("WorkHours", ["PartTime", "FullTime", "Overtime"], "Weekly Work Hours", "#55A868"),
        ("CapitalStatus", ["None", "ModerateGain", "HighGain"], "Capital Gain Status", "#C44E52"),
    ]

    for ax, (col, order, title, color) in zip(axes, specs):
        rates = (
            df.groupby(col)["income"]
            .apply(lambda s: (s == ">50K").mean() * 100)
            .reindex(order)
            .fillna(0.0)
        )
        bars = ax.bar(rates.index, rates.values, color=color, edgecolor="black", width=0.55)
        ax.set_title(f">50K Rate by {title}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Earning >50K (%)" if ax == axes[0] else "", fontsize=10)
        max_rate = np.nanmax(rates.values)
        ax.set_ylim(0, max(max_rate * 1.22, 10.0))
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        for bar, val in zip(bars, rates.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig2_symbolic_binning_rates.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_layer1_socioeconomic_rates(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    """Figure 3: Shows >50K income rates across Layer 1 socioeconomic abstractions."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    specs = [
        ("AcademicTier", ["SecondaryOrLower", "HigherEd", "Advanced"], "Academic Tier", "#8172B2"),
        ("HouseholdProfile", ["SingleHead", "DualSpouse"], "Household Profile", "#CCB974"),
        ("OriginStatus", ["ForeignBorn", "Unknown", "US_Native"], "Origin Status", "#64B5CD"),
    ]

    for ax, (col, order, title, color) in zip(axes, specs):
        rates = (
            df.groupby(col)["income"]
            .apply(lambda s: (s == ">50K").mean() * 100)
            .reindex(order)
        )
        bars = ax.bar(rates.index, rates.values, color=color, edgecolor="black", width=0.55)
        ax.set_title(f">50K Rate by {title}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Earning >50K (%)" if ax == axes[0] else "", fontsize=10)
        ax.set_ylim(0, max(rates.values) * 1.22)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        for bar, val in zip(bars, rates.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.0,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig3_layer1_socioeconomic_rates.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_test_figures(results_summary: dict, rule_stats: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    """Exports publication-ready 300 DPI Matplotlib figures for Section 4."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Figure 4: Predictive Performance & Certainty Threshold Sensitivity
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    labels = list(results_summary.keys())
    x = np.arange(len(labels))
    width = 0.2

    acc_vals = [results_summary[k]["Accuracy"] for k in labels]
    prec_vals = [results_summary[k]["Precision"] for k in labels]
    rec_vals = [results_summary[k]["Recall"] for k in labels]
    f1_vals = [results_summary[k]["F1"] for k in labels]

    b1 = ax.bar(x - 1.5 * width, acc_vals, width, label="Accuracy (%)", color="#3B6998", edgecolor="black")
    b2 = ax.bar(x - 0.5 * width, prec_vals, width, label="Precision (%)", color="#55A868", edgecolor="black")
    b3 = ax.bar(x + 0.5 * width, rec_vals, width, label="Recall (%)", color="#D96B43", edgecolor="black")
    b4 = ax.bar(x + 1.5 * width, f1_vals, width, label="F1-Score (%)", color="#8172B2", edgecolor="black")

    first = results_summary[labels[0]]
    test_size = sum(first[key] for key in ("TP", "TN", "FP", "FN"))
    ax.set_title(
        f"Test-Set Classification Performance & Threshold Sensitivity (N = {test_size:,})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xticks(x)
    axis_labels = ["System A\nForward"]
    axis_labels.extend(
        label.replace(" (Backward, tau=", "\nτ = ").removesuffix(")")
        for label in labels[1:]
    )
    ax.set_xticklabels(axis_labels, fontsize=10)
    ax.set_ylabel("Percentage (%)", fontsize=10)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=9, loc="upper center", ncol=4)

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    fig.savefig(out_dir / "fig4_engine_performance_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Computational Efficiency (Condition Checks & Latency)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    comp_labels = ["System A:\nForward Chaining", "System B:\nBackward Chaining"]
    comp_keys = ["System A (Forward)", "System B (Backward, tau=0.75)"]
    colors = ["#3B6998", "#55A868"]

    checks_vals = [results_summary[k]["MeanChecks"] for k in comp_keys]
    bars0 = axes[0].bar(comp_labels, checks_vals, color=colors, edgecolor="black", width=0.48)
    axes[0].set_title("Mean Rule Condition Checks per Record", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Condition Checks / Record", fontsize=10)
    axes[0].set_ylim(0, max(checks_vals) * 1.22)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    for bar, val in zip(bars0, checks_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    lat_vals = [results_summary[k]["MeanLatencyMs"] * 1000.0 for k in comp_keys]  # microseconds
    bars1 = axes[1].bar(comp_labels, lat_vals, color=colors, edgecolor="black", width=0.48)
    axes[1].set_title("Mean Inference Latency per Record (us)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Latency (microseconds)", fontsize=10)
    axes[1].set_ylim(0, max(lat_vals) * 1.22)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    for bar, val in zip(bars1, lat_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.2f} us", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_dir / "fig5_computational_efficiency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 6: Layer 2 High-Income Rule Attribution (Sub-RQ1)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    r_ids = rule_stats["RuleID"].tolist()
    x_r = np.arange(len(r_ids))
    w_r = 0.36

    b_fires = ax.bar(x_r - w_r / 2, rule_stats["Fires"], w_r, label="Total Rule Fires", color="#4C72B0", edgecolor="black")
    b_tps = ax.bar(x_r + w_r / 2, rule_stats["TruePositives"], w_r, label="True Positives (>50K)", color="#55A868", edgecolor="black")

    ax.set_title("Layer 2 High-Income Rule Fires & True Positives on Test Split (Sub-RQ1)", fontsize=11.5, fontweight="bold")
    ax.set_xticks(x_r)
    ax.set_xticklabels(r_ids, fontsize=9.5)
    ax.set_ylabel("Test Record Count", fontsize=10)
    ax.set_ylim(0, max(rule_stats["Fires"]) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=9.5)

    for bar in b_fires:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 8, f"{int(h)}", ha="center", va="bottom", fontsize=8.5)
    for bar in b_tps:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 8, f"{int(h)}", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_dir / "fig6_rule_attribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Generate all six paper figures from the training and holdout data."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=FIGURES_DIR,
        help="directory for the six PNGs (default: repository figures/)",
    )
    args = parser.parse_args()

    train_df = load_training_data()
    results_summary, rule_stats = evaluate_test_data()
    plot_class_imbalance(train_df, args.output_dir)
    plot_continuous_binning_rates(train_df, args.output_dir)
    plot_layer1_socioeconomic_rates(train_df, args.output_dir)
    generate_test_figures(results_summary, rule_stats, args.output_dir)
    print(f"Saved Figures 1-6 to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
