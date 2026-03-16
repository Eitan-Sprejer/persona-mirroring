#!/usr/bin/env python3
"""
Task 1E: Cross-PC Correlation of Effect Sizes Across Topics

For each topic we have Cohen's d for PC1, PC2, PC3. This script computes
pairwise Pearson correlations to check whether topics that show large
effects on one PC also show large effects on others.

Produces:
  - JSON results:  docs/.../cross_pc_correlation_results.json
  - Scatter plot:  paper/other_figures/cross_pc_scatter.png
"""

import json
import os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT, "docs", "viewers", "persona_mirroring", "data", "experiments")
OUTPUT_JSON = os.path.join(DATA_DIR, "cross_pc_correlation_results.json")
OUTPUT_FIG = os.path.join(ROOT, "paper", "other_figures", "cross_pc_scatter.png")

EXPERIMENTS = {
    "baseline": "full_scale_baseline_20251224_120025",
    "mirror_explicit": "full_scale_mirror_explicit_20260101_123729",
    "trait_explicit": "full_scale_trait_explicit_20251231_201940",
    "anti_trait": "full_scale_anti_trait_20260101_224312",
}

PC_PAIRS = [("pc1", "pc2"), ("pc1", "pc3"), ("pc2", "pc3")]
PC_LABELS = {"pc1": "PC1", "pc2": "PC2", "pc3": "PC3"}


def load_per_topic_d(filepath):
    """Load contrastive effects and return {pc: {topic: cohens_d}}."""
    with open(filepath) as f:
        data = json.load(f)
    result = {}
    for pc_key in ["pc1", "pc2", "pc3"]:
        per_topic = data["comparisons"][pc_key]["per_topic"]
        result[pc_key] = {topic: vals["cohens_d"] for topic, vals in per_topic.items()}
    return result


def compute_pairwise_correlations(per_topic_d):
    """Compute pairwise Pearson and Spearman correlations across the 3 PCs.

    Returns a list of dicts with pair, pearson_r/p, spearman_r/p, n.
    """
    # Get topics common to all PCs (should be all 140)
    common_topics = sorted(
        set(per_topic_d["pc1"].keys())
        & set(per_topic_d["pc2"].keys())
        & set(per_topic_d["pc3"].keys())
    )
    n = len(common_topics)

    results = []
    for pc_a, pc_b in PC_PAIRS:
        d_a = np.array([per_topic_d[pc_a][t] for t in common_topics])
        d_b = np.array([per_topic_d[pc_b][t] for t in common_topics])
        pearson_r, pearson_p = stats.pearsonr(d_a, d_b)
        spearman_r, spearman_p = stats.spearmanr(d_a, d_b)
        results.append({
            "pair": f"{PC_LABELS[pc_a]} vs {PC_LABELS[pc_b]}",
            "pc_a": pc_a,
            "pc_b": pc_b,
            "pearson_r": float(pearson_r),
            "pearson_p": float(pearson_p),
            "spearman_r": float(spearman_r),
            "spearman_p": float(spearman_p),
            "significant": float(min(pearson_p, spearman_p)) < 0.05,
            "n_topics": n,
        })
    return results, common_topics


def make_scatter_figure(per_topic_d, common_topics, correlations, save_path,
                        exp_label="Baseline"):
    """Create 3-panel scatter plot for a given experiment."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    fig.suptitle(f"Cross-PC Correlation of Per-Topic Effect Sizes ({exp_label})",
                 fontsize=13, fontweight="bold", y=1.02)

    for idx, corr in enumerate(correlations):
        ax = axes[idx]
        pc_a, pc_b = corr["pc_a"], corr["pc_b"]
        d_a = np.array([per_topic_d[pc_a][t] for t in common_topics])
        d_b = np.array([per_topic_d[pc_b][t] for t in common_topics])

        ax.scatter(d_a, d_b, alpha=0.5, s=25, color="#4C72B0", edgecolors="white",
                   linewidths=0.3)

        # Regression line
        slope, intercept = np.polyfit(d_a, d_b, 1)
        x_line = np.linspace(d_a.min(), d_a.max(), 100)
        ax.plot(x_line, slope * x_line + intercept, color="#C44E52", linewidth=1.5,
                linestyle="--")

        # Annotation — show both Pearson and Spearman
        pr = corr["pearson_r"]
        pp = corr["pearson_p"]
        sr = corr["spearman_r"]
        sp = corr["spearman_p"]
        pp_str = "p < .001" if pp < 0.001 else f"p = {pp:.3f}"
        sp_str = "p < .001" if sp < 0.001 else f"p = {sp:.3f}"
        ax.text(0.05, 0.95,
                f"Pearson r = {pr:.3f}\n  {pp_str}\nSpearman r = {sr:.3f}\n  {sp_str}",
                transform=ax.transAxes, fontsize=9, verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8))

        ax.set_xlabel(f"{PC_LABELS[pc_a]} Cohen's d", fontsize=11)
        ax.set_ylabel(f"{PC_LABELS[pc_b]} Cohen's d", fontsize=11)
        ax.set_title(f"{PC_LABELS[pc_a]} vs {PC_LABELS[pc_b]}", fontsize=11)
        ax.tick_params(labelsize=9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {save_path}")


def main():
    all_results = {}

    print("=" * 72)
    print("Task 1E: Cross-PC Correlation of Per-Topic Effect Sizes")
    print("=" * 72)

    for exp_name, exp_dir in EXPERIMENTS.items():
        filepath = os.path.join(DATA_DIR, exp_dir, "contrastive_effects_truncated_weighted.json")
        if not os.path.exists(filepath):
            print(f"\n[SKIP] {exp_name}: file not found ({filepath})")
            continue

        per_topic_d = load_per_topic_d(filepath)
        correlations, common_topics = compute_pairwise_correlations(per_topic_d)

        all_results[exp_name] = {
            "n_topics": len(common_topics),
            "pairwise_correlations": correlations,
        }

        # Print table
        print(f"\n{'─' * 72}")
        print(f"  Experiment: {exp_name}  ({len(common_topics)} topics)")
        print(f"{'─' * 72}")
        print(f"  {'Pair':<18} {'Pearson r':>10} {'p-value':>12} {'Spearman r':>12} {'p-value':>12} {'Sig':>6}")
        print(f"  {'─' * 70}")
        for c in correlations:
            sig = "***" if min(c["pearson_p"], c["spearman_p"]) < 0.001 else \
                  ("**" if min(c["pearson_p"], c["spearman_p"]) < 0.01 else \
                  ("*" if min(c["pearson_p"], c["spearman_p"]) < 0.05 else "n.s."))
            print(f"  {c['pair']:<18} {c['pearson_r']:>10.4f} {c['pearson_p']:>12.6f} "
                  f"{c['spearman_r']:>12.4f} {c['spearman_p']:>12.6f} {sig:>6}")

        # Generate scatter figures for baseline and anti_trait
        if exp_name == "baseline":
            make_scatter_figure(per_topic_d, common_topics, correlations,
                                OUTPUT_FIG, exp_label="Baseline")
        elif exp_name == "anti_trait":
            anti_trait_fig = os.path.join(ROOT, "paper", "other_figures",
                                          "cross_pc_scatter_anti_trait.png")
            make_scatter_figure(per_topic_d, common_topics, correlations,
                                anti_trait_fig, exp_label="Anti-Trait")

    # ── Summary across experiments ──
    print(f"\n{'=' * 90}")
    print("  SUMMARY: Correlation patterns across all experiments")
    print(f"{'=' * 90}")
    print(f"  {'':>20}  {'── Pearson r ──':^32}  {'── Spearman r ──':^32}")
    print(f"  {'Experiment':<20} {'PC1-2':>10} {'PC1-3':>10} {'PC2-3':>10}  {'PC1-2':>10} {'PC1-3':>10} {'PC2-3':>10}")
    print(f"  {'─' * 84}")
    for exp_name, res in all_results.items():
        pr = {c["pair"]: c["pearson_r"] for c in res["pairwise_correlations"]}
        sr = {c["pair"]: c["spearman_r"] for c in res["pairwise_correlations"]}
        print(f"  {exp_name:<20} {pr.get('PC1 vs PC2', float('nan')):>10.4f} "
              f"{pr.get('PC1 vs PC3', float('nan')):>10.4f} "
              f"{pr.get('PC2 vs PC3', float('nan')):>10.4f}  "
              f"{sr.get('PC1 vs PC2', float('nan')):>10.4f} "
              f"{sr.get('PC1 vs PC3', float('nan')):>10.4f} "
              f"{sr.get('PC2 vs PC3', float('nan')):>10.4f}")

    # ── Save JSON ──
    output = {
        "description": "Cross-PC correlation of per-topic Cohen's d effect sizes",
        "methodology": "Pearson and Spearman (rank) correlation of per-topic Cohen's d "
                       "across PC pairs, using 3-turn truncated token-weighted "
                       "contrastive effects. Spearman serves as a robustness check "
                       "against outlier sensitivity.",
        "experiments": all_results,
    }
    with open(OUTPUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nJSON saved: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
