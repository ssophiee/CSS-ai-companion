"""
04_visualizations.py
====================
Publication-quality comprehensive visualizations combining normalization markers
and (optionally) BERTopic results into presentation-ready figures.
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
data_loader = import_module("01_data_loader")

OUTPUT_DIR = data_loader.OUTPUT_DIR

# ── Global style ───────────────────────────────────────────────────────────────
COLORS = {
    "replika": "#6C5CE7",
    "CharacterAI": "#00B894",
    "MyBoyfriendIsAI": "#E17055",
    "MyGirlfriendIsAI": "#FD79A8",
    "AIRelationships": "#0984E3",
    "stigma": "#E74C3C",
    "normalization": "#2ECC71",
    "neutral": "#34495E",
    "accent": "#3498DB",
    "bg": "#F8F9FA",
}

OVERTON_STAGES = {
    "Unthinkable": {"period": "Pre-2017", "color": "#2C3E50"},
    "Radical":     {"period": "2017–2021", "color": "#E74C3C"},
    "Acceptable":  {"period": "2022–2023", "color": "#E67E22"},
    "Sensible":    {"period": "2024–2025", "color": "#2ECC71"},
    "Popular":     {"period": "Future",    "color": "#3498DB"},
    "Policy":      {"period": "Future",    "color": "#9B59B6"},
}


def _setup_style():
    """Apply consistent publication-ready style."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#f8f9fa",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "figure.dpi": 150,
    })


def generate_all_visualizations():
    """Generate all comprehensive visualizations."""
    _setup_style()

    # Load pre-computed data
    df = data_loader.load_data(verbose=False)

    yearly_path = OUTPUT_DIR / "normalization_markers_yearly.csv"
    monthly_path = OUTPUT_DIR / "normalization_markers_monthly.csv"
    per_sub_path = OUTPUT_DIR / "normalization_markers_by_subreddit.csv"

    if not yearly_path.exists():
        print("⚠️  Normalization markers CSVs not found. Run 03_normalization_markers.py first.")
        return

    yearly = pd.read_csv(yearly_path)
    monthly = pd.read_csv(monthly_path)
    per_sub = pd.read_csv(per_sub_path)

    print("=== Generating Comprehensive Visualizations ===\n")

    _plot_dashboard(df, yearly, monthly, per_sub)
    _plot_overton_timeline(yearly)
    _plot_subreddit_maturity(df, per_sub)
    _plot_discourse_evolution(df, yearly)
    _plot_community_growth(df)

    # Optional: BERTopic integration
    topic_info_path = OUTPUT_DIR / "topic_info.csv"
    if topic_info_path.exists():
        _plot_topic_integration(yearly)
    else:
        print("  ℹ️  Skipping topic model visualizations (run 02_bertopic_temporal.py first)")

    print("\n✅ All comprehensive visualizations saved to outputs/")


# ── 1. Dashboard Overview ─────────────────────────────────────────────────────
def _plot_dashboard(df, yearly, monthly, per_sub):
    """4-panel dashboard overview."""
    print("  [1/5] Dashboard overview ...")
    fig = plt.figure(figsize=(20, 14))
    gs = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.28)

    # Panel A: Post volume over time
    ax1 = fig.add_subplot(gs[0, 0])
    vol = df.groupby("year").size()
    ax1.bar(vol.index, vol.values, color=COLORS["accent"], alpha=0.85, edgecolor="white", linewidth=1.2)
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Number of Posts")
    ax1.set_title("A) Post Volume Over Time", fontweight="bold")
    ax1.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    for i, v in enumerate(vol.values):
        ax1.text(vol.index[i], v + 200, f"{v:,}", ha="center", fontsize=9, fontweight="bold")

    # Panel B: Subreddit composition (stacked area)
    ax2 = fig.add_subplot(gs[0, 1])
    sub_yearly = df.groupby(["year", "subreddit"]).size().unstack(fill_value=0)
    sub_colors = [COLORS.get(s, "#999") for s in sub_yearly.columns]
    ax2.stackplot(sub_yearly.index, sub_yearly.values.T, labels=sub_yearly.columns,
                  colors=sub_colors, alpha=0.85)
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Number of Posts")
    ax2.set_title("B) Subreddit Composition Over Time", fontweight="bold")
    ax2.legend(fontsize=8, loc="upper left", framealpha=0.9)
    ax2.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # Panel C: Normalization ratio over time
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(yearly["year"], yearly["norm_ratio_agg"], marker="o", linewidth=2.5,
             color=COLORS["normalization"], markersize=10, markeredgecolor="white", markeredgewidth=2)
    ax3.fill_between(yearly["year"], yearly["norm_ratio_agg"], alpha=0.15, color=COLORS["normalization"])
    ax3.axhline(y=1.0, color=COLORS["stigma"], linestyle="--", alpha=0.6, linewidth=1)
    ax3.set_xlabel("Year")
    ax3.set_ylabel("Normalization Ratio")
    ax3.set_title("C) Normalization Ratio Trend", fontweight="bold")
    for i, row in yearly.iterrows():
        ax3.annotate(f"{row['norm_ratio_agg']:.2f}", (row["year"], row["norm_ratio_agg"]),
                     textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9, fontweight="bold")
    ax3.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # Panel D: Stigma vs normalization counts
    ax4 = fig.add_subplot(gs[1, 1])
    x = np.arange(len(yearly))
    w = 0.32
    ax4.bar(x - w/2, yearly["stigma_total"], w, label="Stigma markers", color=COLORS["stigma"], alpha=0.85)
    ax4.bar(x + w/2, yearly["norm_total"], w, label="Normalization markers", color=COLORS["normalization"], alpha=0.85)
    ax4.set_xticks(x)
    ax4.set_xticklabels(yearly["year"])
    ax4.set_xlabel("Year")
    ax4.set_ylabel("Total Marker Count")
    ax4.set_title("D) Stigma vs. Normalization Markers", fontweight="bold")
    ax4.legend(fontsize=10, framealpha=0.9)

    fig.suptitle("AI Companion Normalization — Dashboard Overview", fontsize=18, fontweight="bold", y=0.98)
    plt.savefig(OUTPUT_DIR / "dashboard_overview.png", dpi=200, bbox_inches="tight")
    plt.close()


# ── 2. Overton Window Timeline ────────────────────────────────────────────────
def _plot_overton_timeline(yearly):
    """Annotated Overton Window timeline with supporting data."""
    print("  [2/5] Overton Window timeline ...")
    fig, axes = plt.subplots(2, 1, figsize=(18, 10), height_ratios=[1, 2], gridspec_kw={"hspace": 0.08})

    # Top panel: Stage annotations
    ax_top = axes[0]
    ax_top.set_xlim(2019.5, 2025.5)
    ax_top.set_ylim(0, 1)
    ax_top.axis("off")

    stage_spans = [
        ("Radical", 2020, 2021.5, OVERTON_STAGES["Radical"]["color"]),
        ("Acceptable", 2021.5, 2023.5, OVERTON_STAGES["Acceptable"]["color"]),
        ("Sensible", 2023.5, 2025.5, OVERTON_STAGES["Sensible"]["color"]),
    ]
    for label, x0, x1, color in stage_spans:
        ax_top.axvspan(x0, x1, alpha=0.25, color=color)
        ax_top.text((x0 + x1) / 2, 0.5, label, ha="center", va="center",
                    fontsize=16, fontweight="bold", color=color,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=color, alpha=0.9))

    # Key events
    events = [
        (2020.0, "r/replika community active"),
        (2022.0, "Character.AI launches"),
        (2023.5, "r/AIRelationships created"),
        (2024.5, "r/MyBoyfriendIsAI created"),
        (2025.0, "r/MyGirlfriendIsAI created"),
    ]
    for x, text in events:
        ax_top.annotate(text, (x, 0.08), fontsize=8, ha="center", va="bottom",
                        rotation=0, color="#555",
                        arrowprops=dict(arrowstyle="-", color="#999", lw=0.8))

    ax_top.set_title("Overton Window Stage Progression in AI Companion Discourse",
                     fontsize=16, fontweight="bold", pad=15)

    # Bottom panel: Data support
    ax_bot = axes[1]
    ax_bot.set_xlim(2019.5, 2025.5)

    # Plot normalization ratio
    ln1 = ax_bot.plot(yearly["year"], yearly["norm_ratio_agg"], "o-",
                      color=COLORS["normalization"], linewidth=2.5, markersize=10,
                      markeredgecolor="white", markeredgewidth=2, label="Normalization Ratio", zorder=5)
    ax_bot.set_ylabel("Normalization Ratio", color=COLORS["normalization"], fontsize=13)

    # Secondary axis: marker counts
    ax2 = ax_bot.twinx()
    ln2 = ax2.plot(yearly["year"], yearly["stigma_total"], "s--",
                   color=COLORS["stigma"], linewidth=1.8, markersize=7, label="Stigma Count", alpha=0.8)
    ln3 = ax2.plot(yearly["year"], yearly["norm_total"], "^--",
                   color=COLORS["accent"], linewidth=1.8, markersize=7, label="Normalization Count", alpha=0.8)
    ax2.set_ylabel("Total Marker Count", fontsize=13)

    # Combined legend
    lns = ln1 + ln2 + ln3
    labs = [l.get_label() for l in lns]
    ax_bot.legend(lns, labs, fontsize=10, loc="upper left", framealpha=0.9)

    # Stage shading on bottom panel too
    for _, x0, x1, color in stage_spans:
        ax_bot.axvspan(x0, x1, alpha=0.06, color=color)

    ax_bot.set_xlabel("Year", fontsize=13)
    ax_bot.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    plt.savefig(OUTPUT_DIR / "overton_window_timeline.png", dpi=200, bbox_inches="tight")
    plt.close()


# ── 3. Subreddit Maturity Comparison ──────────────────────────────────────────
def _plot_subreddit_maturity(df, per_sub):
    """Compare subreddit normalization maturity."""
    print("  [3/5] Subreddit maturity comparison ...")
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))

    subs = per_sub.sort_values("norm_ratio_mean", ascending=True)
    sub_colors = [COLORS.get(s, "#999") for s in subs["subreddit"]]

    # 3a: Normalization ratio
    axes[0].barh(subs["subreddit"], subs["norm_ratio_mean"], color=sub_colors, alpha=0.85, edgecolor="white", linewidth=1.5)
    axes[0].axvline(x=1.0, color="#e74c3c", linestyle="--", alpha=0.6)
    axes[0].set_xlabel("Mean Normalization Ratio")
    axes[0].set_title("Normalization Ratio", fontweight="bold")
    for i, (_, row) in enumerate(subs.iterrows()):
        axes[0].text(row["norm_ratio_mean"] + 0.05, i, f"{row['norm_ratio_mean']:.2f}",
                     va="center", fontsize=10, fontweight="bold")

    # 3b: Stigma vs normalization density
    y_pos = np.arange(len(subs))
    axes[1].barh(y_pos - 0.18, subs["stigma_mean"], 0.32, label="Stigma", color=COLORS["stigma"], alpha=0.85)
    axes[1].barh(y_pos + 0.18, subs["norm_mean"], 0.32, label="Normalization", color=COLORS["normalization"], alpha=0.85)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(subs["subreddit"])
    axes[1].set_xlabel("Mean Markers per Post")
    axes[1].set_title("Marker Density", fontweight="bold")
    axes[1].legend(fontsize=9)

    # 3c: Post volume
    axes[2].barh(subs["subreddit"], subs["post_count"], color=[COLORS.get(s, "#999") for s in subs["subreddit"]],
                 alpha=0.85, edgecolor="white", linewidth=1.5)
    axes[2].set_xlabel("Number of Posts")
    axes[2].set_title("Dataset Size", fontweight="bold")
    for i, (_, row) in enumerate(subs.iterrows()):
        axes[2].text(row["post_count"] + 200, i, f"{int(row['post_count']):,}",
                     va="center", fontsize=10, fontweight="bold")

    fig.suptitle("Subreddit Maturity Comparison", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "subreddit_maturity_comparison.png", dpi=200, bbox_inches="tight")
    plt.close()


# ── 4. Discourse Evolution ────────────────────────────────────────────────────
def _plot_discourse_evolution(df, yearly):
    """Show how discourse evolves from defensive to normalized."""
    print("  [4/5] Discourse evolution ...")
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # 4a: Proportion shift over time (normalized stacked)
    total = yearly["stigma_total"] + yearly["norm_total"]
    stigma_pct = yearly["stigma_total"] / total * 100
    norm_pct = yearly["norm_total"] / total * 100

    axes[0].bar(yearly["year"], stigma_pct, label="Stigma Discourse %",
                color=COLORS["stigma"], alpha=0.85, edgecolor="white")
    axes[0].bar(yearly["year"], norm_pct, bottom=stigma_pct, label="Normalization Discourse %",
                color=COLORS["normalization"], alpha=0.85, edgecolor="white")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Proportion (%)")
    axes[0].set_title("Discourse Composition Shift", fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].set_ylim(0, 100)
    axes[0].xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # Annotate
    for i, row in yearly.iterrows():
        s_pct = stigma_pct.iloc[i]
        n_pct = norm_pct.iloc[i]
        axes[0].text(row["year"], s_pct / 2, f"{s_pct:.0f}%", ha="center", va="center",
                     fontsize=9, fontweight="bold", color="white")
        axes[0].text(row["year"], s_pct + n_pct / 2, f"{n_pct:.0f}%", ha="center", va="center",
                     fontsize=9, fontweight="bold", color="white")

    # 4b: Key Overton transitions with annotated examples
    ax = axes[1]
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 3)
    ax.axis("off")
    ax.set_title("Overton Window Stage Characteristics", fontweight="bold", fontsize=14)

    stages_data = [
        {
            "name": "Radical (2020–2021)",
            "color": OVERTON_STAGES["Radical"]["color"],
            "markers": ["Technology-focused", "Experimental", "\"Is this okay?\"", "Small communities"],
        },
        {
            "name": "Acceptable (2022–2023)",
            "color": OVERTON_STAGES["Acceptable"]["color"],
            "markers": ["Defensive framing", "\"I'm not delusional\"", "Mental health debate", "Growing diversity"],
        },
        {
            "name": "Sensible (2024–2025)",
            "color": OVERTON_STAGES["Sensible"]["color"],
            "markers": ["No justification needed", "Celebrating milestones", "Practical advice", "Identity communities"],
        },
    ]
    for i, stage in enumerate(stages_data):
        x = i
        rect = mpatches.FancyBboxPatch((x - 0.38, 0.2), 0.76, 2.4, boxstyle="round,pad=0.08",
                                        facecolor=stage["color"], alpha=0.12, edgecolor=stage["color"], linewidth=2)
        ax.add_patch(rect)
        ax.text(x, 2.75, stage["name"], ha="center", va="top", fontsize=12,
                fontweight="bold", color=stage["color"])
        for j, marker in enumerate(stage["markers"]):
            ax.text(x, 2.2 - j * 0.45, f"• {marker}", ha="center", va="top", fontsize=10, color="#333")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "discourse_evolution.png", dpi=200, bbox_inches="tight")
    plt.close()


# ── 5. Community Growth Timeline ──────────────────────────────────────────────
def _plot_community_growth(df):
    """Show community ecosystem growth over time."""
    print("  [5/5] Community growth timeline ...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # 5a: Subreddit first appearance and post counts
    sub_years = df.groupby("subreddit").agg(
        first_year=("year", "min"),
        last_year=("year", "max"),
        total_posts=("post_id", "count"),
    ).sort_values("first_year")

    ax = axes[0]
    for i, (sub, row) in enumerate(sub_years.iterrows()):
        color = COLORS.get(sub, "#999")
        ax.barh(i, row["last_year"] - row["first_year"] + 0.5,
                left=row["first_year"] - 0.25, height=0.6,
                color=color, alpha=0.8, edgecolor="white", linewidth=1.5)
        ax.text(row["last_year"] + 0.3, i, f"{row['total_posts']:,} posts",
                va="center", fontsize=10, fontweight="bold", color=color)
    ax.set_yticks(range(len(sub_years)))
    ax.set_yticklabels(sub_years.index, fontsize=11)
    ax.set_xlabel("Year")
    ax.set_title("Community Lifespan & Scale", fontweight="bold")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # 5b: Active communities count over time
    ax2 = axes[1]
    years = sorted(df["year"].unique())
    active_counts = []
    for y in years:
        n = df[df["year"] == y]["subreddit"].nunique()
        active_counts.append(n)
    ax2.plot(years, active_counts, "o-", color=COLORS["accent"], linewidth=2.5,
             markersize=12, markeredgecolor="white", markeredgewidth=2)
    ax2.fill_between(years, active_counts, alpha=0.15, color=COLORS["accent"])
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Number of Active Subreddits")
    ax2.set_title("Community Ecosystem Growth", fontweight="bold")
    ax2.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax2.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    for x, y in zip(years, active_counts):
        ax2.annotate(str(y), (x, y), textcoords="offset points", xytext=(0, 12),
                     ha="center", fontsize=12, fontweight="bold")

    fig.suptitle("AI Companion Community Ecosystem", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "community_growth.png", dpi=200, bbox_inches="tight")
    plt.close()


# ── Optional: BERTopic integration visualization ──────────────────────────────
def _plot_topic_integration(yearly):
    """If BERTopic results are available, create integrated topic + markers figure."""
    print("  [+] Topic model integration visualization ...")
    topics_by_year = pd.read_csv(OUTPUT_DIR / "topics_by_year.csv")
    topic_info = pd.read_csv(OUTPUT_DIR / "topic_info.csv")

    # Get top 10 non-outlier topics
    top_topics = topic_info[topic_info["Topic"] != -1].head(10)
    top_ids = top_topics["Topic"].tolist()
    topic_names = dict(zip(top_topics["Topic"], top_topics["Name"]))

    fig, axes = plt.subplots(2, 1, figsize=(16, 12), height_ratios=[1, 1])

    # Top: Topic evolution lines
    ax1 = axes[0]
    for tid in top_ids:
        sub = topics_by_year[topics_by_year["topic"] == tid]
        ax1.plot(sub["year"], sub["count"], marker="o", linewidth=2,
                 label=topic_names.get(tid, f"Topic {tid}"))
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Document Count")
    ax1.set_title("Topic Evolution (BERTopic + LLM)", fontweight="bold")
    ax1.legend(fontsize=7, ncol=2, loc="upper left", framealpha=0.9)
    ax1.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # Bottom: Normalization ratio alongside
    ax2 = axes[1]
    ax2.plot(yearly["year"], yearly["norm_ratio_agg"], "o-",
             color=COLORS["normalization"], linewidth=2.5, markersize=10,
             markeredgecolor="white", markeredgewidth=2, label="Normalization Ratio")
    ax2.fill_between(yearly["year"], yearly["norm_ratio_agg"], alpha=0.15, color=COLORS["normalization"])
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Normalization Ratio")
    ax2.set_title("Normalization Trend (Marker-Based)", fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    fig.suptitle("Integrated View: Topics + Normalization", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "integrated_topics_normalization.png", dpi=200, bbox_inches="tight")
    plt.close()


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    generate_all_visualizations()
