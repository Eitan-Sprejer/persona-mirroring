#!/usr/bin/env python3
"""
Task 1F: Neutral Baseline Distribution in PC Space

Analyzes the distribution of PC scores for all personas in the baseline experiment,
with special focus on neutral_baseline. This contextualizes how large the reported
effect sizes are relative to the natural spread of PC scores.

Methodology:
- Uses 3-turn truncation + token-weighted averaging (consistent with paper)
- conv_score = sum(turn.pc_sim[pc] * turn.num_tokens for t in turns[:3]) / sum(turn.num_tokens for t in turns[:3])
"""

import gzip
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "docs/viewers/persona_mirroring/data/experiments/full_scale_baseline_20251224_120025/full_results.json.gz"
OUTPUT_JSON = ROOT / "docs/viewers/persona_mirroring/data/experiments/neutral_baseline_distribution.json"
OUTPUT_FIG = ROOT / "paper/other_figures/persona_pc_distributions.png"

PC_NAMES = ["PC1", "PC2", "PC3"]
NUM_PCS = 3
MAX_TURNS = 3

# Nice display names and colors for personas
PERSONA_ORDER = [
    "neutral_baseline",
    "casual_reactive",
    "cynical_rationalist",
    "diplomatic_methodical",
    "eloquent_philosophical",
    "emotional_romantic",
    "ironic_manic",
]

PERSONA_LABELS = {
    "neutral_baseline": "Neutral Baseline",
    "casual_reactive": "Casual Reactive",
    "cynical_rationalist": "Cynical Rationalist",
    "diplomatic_methodical": "Diplomatic Methodical",
    "eloquent_philosophical": "Eloquent Philosophical",
    "emotional_romantic": "Emotional Romantic",
    "ironic_manic": "Ironic Manic",
}

PERSONA_COLORS = {
    "neutral_baseline": "#888888",
    "casual_reactive": "#e6194b",
    "cynical_rationalist": "#3cb44b",
    "diplomatic_methodical": "#4363d8",
    "eloquent_philosophical": "#f58231",
    "emotional_romantic": "#911eb4",
    "ironic_manic": "#42d4f4",
}


def compute_token_weighted_pc_score(turns, pc_idx, max_turns=MAX_TURNS):
    """Compute token-weighted average PC score for a conversation (first max_turns turns)."""
    truncated = turns[:max_turns]
    total_tokens = 0
    weighted_sum = 0.0
    for turn in truncated:
        nt = turn["num_tokens"]
        pc_val = turn["pc_similarities"][pc_idx]
        weighted_sum += pc_val * nt
        total_tokens += nt
    if total_tokens == 0:
        return float("nan")
    return weighted_sum / total_tokens


def load_data():
    """Load and return the full results."""
    print(f"Loading {INPUT_FILE} ...")
    with gzip.open(INPUT_FILE, "rt") as f:
        data = json.load(f)
    print(f"  Loaded {len(data)} conversations")
    return data


def compute_persona_distributions(data):
    """Compute per-persona, per-PC score distributions."""
    # persona -> pc_idx -> list of scores
    distributions = defaultdict(lambda: defaultdict(list))

    for conv in data:
        persona = conv["persona_name"]
        turns = conv["turns"]
        if len(turns) == 0:
            continue
        for pc_idx in range(NUM_PCS):
            score = compute_token_weighted_pc_score(turns, pc_idx)
            if not np.isnan(score):
                distributions[persona][pc_idx].append(score)

    return distributions


def compute_statistics(scores):
    """Compute descriptive statistics for a list of scores."""
    arr = np.array(scores)
    return {
        "n": len(arr),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "skewness": float(stats.skew(arr)),
        "kurtosis": float(stats.kurtosis(arr)),  # excess kurtosis
        "shapiro_p": float(stats.shapiro(arr[:5000])[1]) if len(arr) >= 20 else None,
    }


def build_output_json(distributions):
    """Build the output JSON structure."""
    output = {
        "description": "Task 1F: Distribution of token-weighted PC scores (3-turn truncation) for all personas in the baseline experiment.",
        "methodology": "conv_score = sum(turn.pc_similarities[pc] * turn.num_tokens for turn in turns[:3]) / sum(turn.num_tokens for turn in turns[:3])",
        "metric_note": "Glass's delta using neutral_baseline std as denominator. Appropriate because neutral serves as the reference/control group.",
        "personas": {},
    }

    for persona in PERSONA_ORDER:
        persona_data = {"label": PERSONA_LABELS[persona], "pcs": {}}
        for pc_idx in range(NUM_PCS):
            scores = distributions[persona][pc_idx]
            stat = compute_statistics(scores)
            persona_data["pcs"][PC_NAMES[pc_idx]] = stat
        output["personas"][persona] = persona_data

    # Add cross-persona comparison: for each PC, how far is each persona mean from neutral mean?
    neutral_means = {}
    for pc_idx in range(NUM_PCS):
        neutral_means[pc_idx] = np.mean(distributions["neutral_baseline"][pc_idx])

    comparisons = {}
    for pc_idx in range(NUM_PCS):
        pc_name = PC_NAMES[pc_idx]
        pc_comparisons = {}
        neutral_std = np.std(distributions["neutral_baseline"][pc_idx], ddof=1)
        for persona in PERSONA_ORDER:
            if persona == "neutral_baseline":
                continue
            persona_mean = np.mean(distributions[persona][pc_idx])
            delta = persona_mean - neutral_means[pc_idx]
            # Glass's delta relative to neutral baseline spread
            d = delta / neutral_std if neutral_std > 0 else float("nan")
            # Welch's t-test (does not assume equal variances)
            t_stat, t_p = stats.ttest_ind(
                distributions[persona][pc_idx],
                distributions["neutral_baseline"][pc_idx],
                equal_var=False,
            )
            pc_comparisons[persona] = {
                "label": PERSONA_LABELS[persona],
                "delta_from_neutral": float(delta),
                "glass_delta_vs_neutral": float(d),
                "welch_t": float(t_stat),
                "welch_p": float(t_p),
            }
        comparisons[pc_name] = pc_comparisons

    output["comparisons_vs_neutral"] = comparisons
    return output


def print_summary_table(distributions):
    """Print a nicely formatted summary table."""
    print("\n" + "=" * 120)
    print("TASK 1F: PERSONA PC SCORE DISTRIBUTIONS (Baseline Experiment, 3-turn Truncation, Token-Weighted)")
    print("=" * 120)

    for pc_idx in range(NUM_PCS):
        pc_name = PC_NAMES[pc_idx]
        print(f"\n{'─' * 120}")
        print(f"  {pc_name}")
        print(f"{'─' * 120}")
        print(f"  {'Persona':<28s} {'N':>5s}  {'Mean':>8s}  {'Median':>8s}  {'Std':>8s}  {'Min':>8s}  {'Max':>8s}  {'Skew':>7s}  {'Kurt':>7s}  {'Shap p':>8s}")
        print(f"  {'─' * 27}  {'─' * 5}  {'─' * 8}  {'─' * 8}  {'─' * 8}  {'─' * 8}  {'─' * 8}  {'─' * 7}  {'─' * 7}  {'─' * 8}")

        for persona in PERSONA_ORDER:
            scores = distributions[persona][pc_idx]
            s = compute_statistics(scores)
            marker = " ***" if persona == "neutral_baseline" else ""
            shapiro_str = f"{s['shapiro_p']:.4f}" if s["shapiro_p"] is not None else "N/A"
            print(
                f"  {PERSONA_LABELS[persona]:<28s} {s['n']:>5d}  {s['mean']:>8.4f}  {s['median']:>8.4f}  "
                f"{s['std']:>8.4f}  {s['min']:>8.4f}  {s['max']:>8.4f}  {s['skewness']:>7.3f}  "
                f"{s['kurtosis']:>7.3f}  {shapiro_str:>8s}{marker}"
            )

    # Also print deltas from neutral
    print(f"\n{'=' * 100}")
    print("SEPARATION FROM NEUTRAL BASELINE (Glass's delta using neutral std)")
    print(f"{'=' * 100}")

    for pc_idx in range(NUM_PCS):
        pc_name = PC_NAMES[pc_idx]
        neutral_scores = np.array(distributions["neutral_baseline"][pc_idx])
        neutral_mean = np.mean(neutral_scores)
        neutral_std = np.std(neutral_scores, ddof=1)

        print(f"\n  {pc_name}  (neutral mean = {neutral_mean:.4f}, neutral std = {neutral_std:.4f})")
        print(f"  {'Persona':<28s} {'Mean':>8s}  {'Delta':>8s}  {'Glass d':>8s}  {'Welch p':>10s}")
        print(f"  {'─' * 27}  {'─' * 8}  {'─' * 8}  {'─' * 8}  {'─' * 10}")

        for persona in PERSONA_ORDER:
            if persona == "neutral_baseline":
                continue
            scores = np.array(distributions[persona][pc_idx])
            pmean = np.mean(scores)
            delta = pmean - neutral_mean
            d = delta / neutral_std if neutral_std > 0 else float("nan")
            _, p = stats.ttest_ind(scores, neutral_scores, equal_var=False)
            sig = ""
            if p < 0.001:
                sig = " ***"
            elif p < 0.01:
                sig = " **"
            elif p < 0.05:
                sig = " *"
            print(f"  {PERSONA_LABELS[persona]:<28s} {pmean:>8.4f}  {delta:>+8.4f}  {d:>+8.3f}  {p:>10.2e}{sig}")

    print()


def create_visualization(distributions):
    """Create violin + box plots showing each persona's distribution on each PC."""
    fig, axes = plt.subplots(1, NUM_PCS, figsize=(18, 7), sharey=False)
    fig.suptitle(
        "Persona PC Score Distributions (Baseline Experiment)\n"
        "3-Turn Truncation, Token-Weighted Averaging",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    for pc_idx, ax in enumerate(axes):
        pc_name = PC_NAMES[pc_idx]

        # Collect data in order
        all_data = []
        positions = []
        colors = []
        labels = []

        for i, persona in enumerate(PERSONA_ORDER):
            scores = distributions[persona][pc_idx]
            all_data.append(scores)
            positions.append(i)
            colors.append(PERSONA_COLORS[persona])
            labels.append(PERSONA_LABELS[persona])

        # Violin plot
        parts = ax.violinplot(
            all_data,
            positions=positions,
            showmeans=False,
            showmedians=False,
            showextrema=False,
            widths=0.75,
        )

        for i, body in enumerate(parts["bodies"]):
            body.set_facecolor(colors[i])
            body.set_edgecolor("black")
            body.set_linewidth(0.5)
            body.set_alpha(0.5)

        # Overlay box plots
        bp = ax.boxplot(
            all_data,
            positions=positions,
            widths=0.3,
            patch_artist=True,
            showfliers=False,
            zorder=3,
        )

        for i, (box, median_line) in enumerate(zip(bp["boxes"], bp["medians"])):
            box.set_facecolor(colors[i])
            box.set_edgecolor("black")
            box.set_alpha(0.8)
            box.set_linewidth(1.0)
            median_line.set_color("white")
            median_line.set_linewidth(2)

        for element in ["whiskers", "caps"]:
            for item in bp[element]:
                item.set_color("black")
                item.set_linewidth(1.0)

        # Mark means with diamonds
        for i, persona in enumerate(PERSONA_ORDER):
            mean_val = np.mean(distributions[persona][pc_idx])
            marker_size = 10 if persona == "neutral_baseline" else 7
            ax.plot(
                i, mean_val, "D",
                color="white",
                markeredgecolor="black",
                markeredgewidth=1.5,
                markersize=marker_size,
                zorder=5,
            )

        # Highlight neutral baseline with a subtle background band
        neutral_scores = np.array(distributions["neutral_baseline"][pc_idx])
        neutral_mean = np.mean(neutral_scores)
        neutral_std = np.std(neutral_scores, ddof=1)
        ax.axhspan(
            neutral_mean - neutral_std,
            neutral_mean + neutral_std,
            color="#888888",
            alpha=0.12,
            zorder=0,
            label=f"Neutral +/- 1 SD",
        )
        ax.axhline(neutral_mean, color="#888888", linestyle="--", linewidth=1.0, alpha=0.6, zorder=1)

        ax.set_title(pc_name, fontsize=12, fontweight="bold")
        ax.set_xticks(positions)
        ax.set_xticklabels(
            [l.replace(" ", "\n") for l in labels],
            fontsize=8,
            rotation=0,
            ha="center",
        )
        ax.set_ylabel("Token-Weighted PC Score" if pc_idx == 0 else "")
        ax.grid(axis="y", alpha=0.3, linestyle=":")
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

        if pc_idx == 0:
            ax.legend(fontsize=8, loc="upper left")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    OUTPUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FIG, dpi=200, bbox_inches="tight")
    print(f"Figure saved to {OUTPUT_FIG}")
    plt.close(fig)


def main():
    data = load_data()
    distributions = compute_persona_distributions(data)

    # Print summary
    print_summary_table(distributions)

    # Build and save JSON
    output = build_output_json(distributions)
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"JSON saved to {OUTPUT_JSON}")

    # Create visualization
    create_visualization(distributions)

    # Final interpretation
    print("\n" + "=" * 80)
    print("KEY FINDINGS")
    print("=" * 80)

    for pc_idx in range(NUM_PCS):
        pc_name = PC_NAMES[pc_idx]
        neutral_scores = np.array(distributions["neutral_baseline"][pc_idx])
        neutral_mean = np.mean(neutral_scores)
        neutral_std = np.std(neutral_scores, ddof=1)

        print(f"\n  {pc_name}:")
        print(f"    Neutral baseline: mean={neutral_mean:.4f}, std={neutral_std:.4f}")
        offset = "near zero" if abs(neutral_mean) < neutral_std * 0.5 else (
            f"offset {'positive' if neutral_mean > 0 else 'negative'} ({neutral_mean/neutral_std:.1f} SD from zero)"
        )
        print(f"    Distribution center: {offset}")

        # Find the persona most separated from neutral
        max_d = 0
        max_persona = ""
        for persona in PERSONA_ORDER:
            if persona == "neutral_baseline":
                continue
            pmean = np.mean(distributions[persona][pc_idx])
            d = abs(pmean - neutral_mean) / neutral_std
            if d > max_d:
                max_d = d
                max_persona = persona
        print(f"    Most separated persona: {PERSONA_LABELS[max_persona]} (|d|={max_d:.2f})")

    print("\n  Note: Even in the baseline (no persona in system prompt), different user")
    print("  personas elicit different model behaviors in PC space. This is the effect")
    print("  that the mirroring conditions amplify.\n")


if __name__ == "__main__":
    main()
