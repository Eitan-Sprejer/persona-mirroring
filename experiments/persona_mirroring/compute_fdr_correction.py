#!/usr/bin/env python3
"""
Task 1C: FDR (Benjamini-Hochberg) correction on 140 per-topic p-values.

For each of 4 experiments and each PC (pc1, pc2, pc3):
- Extract 140 per-topic p-values
- Apply Benjamini-Hochberg FDR correction
- Apply Bonferroni correction for comparison
- Report uncorrected, FDR-corrected, and Bonferroni-corrected significance rates
- Compare observed significant count to expected under null (140 * 0.05 = 7)
"""

import json
import numpy as np
from pathlib import Path
from scipy import stats

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_ROOT = Path(__file__).resolve().parents[2] / "docs" / "viewers" / "persona_mirroring" / "data" / "experiments"

EXPERIMENTS = {
    "baseline": "full_scale_baseline_20251224_120025",
    "mirror_explicit": "full_scale_mirror_explicit_20260101_123729",
    "trait_explicit": "full_scale_trait_explicit_20251231_201940",
    "anti_trait": "full_scale_anti_trait_20260101_224312",
}

OUTPUT_PATH = DATA_ROOT / "fdr_correction_results.json"

PCS = ["pc1", "pc2", "pc3"]
ALPHA = 0.05

# ---------------------------------------------------------------------------
# Benjamini-Hochberg FDR correction (manual implementation for clarity,
# cross-checked with scipy)
# ---------------------------------------------------------------------------

def benjamini_hochberg(p_values: np.ndarray, alpha: float = 0.05):
    """
    Apply Benjamini-Hochberg FDR correction.
    Returns adjusted p-values and boolean rejection array.
    """
    n = len(p_values)
    sorted_idx = np.argsort(p_values)
    sorted_p = p_values[sorted_idx]

    # Adjusted p-values (step-up)
    adjusted = np.empty(n)
    adjusted[n - 1] = sorted_p[n - 1]
    for i in range(n - 2, -1, -1):
        adjusted[i] = min(adjusted[i + 1], sorted_p[i] * n / (i + 1))

    # Un-sort
    adjusted_unsorted = np.empty(n)
    adjusted_unsorted[sorted_idx] = adjusted

    rejected = adjusted_unsorted < alpha
    return adjusted_unsorted, rejected


def bonferroni(p_values: np.ndarray, alpha: float = 0.05):
    """
    Apply Bonferroni correction.
    Returns adjusted p-values and boolean rejection array.
    """
    n = len(p_values)
    adjusted = np.minimum(p_values * n, 1.0)
    rejected = adjusted < alpha
    return adjusted, rejected


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    results = {}

    for exp_label, exp_dir in EXPERIMENTS.items():
        fpath = DATA_ROOT / exp_dir / "contrastive_effects_truncated_weighted.json"
        with open(fpath) as f:
            data = json.load(f)

        results[exp_label] = {"experiment_dir": exp_dir}

        for pc in PCS:
            per_topic = data["comparisons"][pc]["per_topic"]
            topics = sorted(per_topic.keys())
            n_topics = len(topics)

            p_values = np.array([per_topic[t]["p_value"] for t in topics])
            cohens_d = np.array([per_topic[t]["cohens_d"] for t in topics])

            # Uncorrected
            uncorrected_sig = np.sum(p_values < ALPHA)

            # FDR (Benjamini-Hochberg)
            fdr_adjusted, fdr_rejected = benjamini_hochberg(p_values, ALPHA)
            fdr_sig = int(np.sum(fdr_rejected))

            # Cross-check with scipy
            scipy_rejected = stats.false_discovery_control(p_values, method='bh')
            scipy_fdr_sig = int(np.sum(scipy_rejected < ALPHA))

            # Bonferroni
            bonf_adjusted, bonf_rejected = bonferroni(p_values, ALPHA)
            bonf_sig = int(np.sum(bonf_rejected))

            # Expected under null
            expected_under_null = n_topics * ALPHA

            # Per-topic detail (sorted by uncorrected p-value)
            per_topic_detail = {}
            for i, t in enumerate(topics):
                per_topic_detail[t] = {
                    "cohens_d": float(cohens_d[i]),
                    "p_uncorrected": float(p_values[i]),
                    "p_fdr": float(fdr_adjusted[i]),
                    "p_bonferroni": float(bonf_adjusted[i]),
                    "sig_uncorrected": bool(p_values[i] < ALPHA),
                    "sig_fdr": bool(fdr_rejected[i]),
                    "sig_bonferroni": bool(bonf_rejected[i]),
                }

            results[exp_label][pc] = {
                "n_topics": n_topics,
                "alpha": ALPHA,
                "expected_under_null": expected_under_null,
                "uncorrected": {
                    "n_significant": int(uncorrected_sig),
                    "pct_significant": round(100 * uncorrected_sig / n_topics, 2),
                },
                "fdr_benjamini_hochberg": {
                    "n_significant": fdr_sig,
                    "pct_significant": round(100 * fdr_sig / n_topics, 2),
                },
                "bonferroni": {
                    "n_significant": bonf_sig,
                    "pct_significant": round(100 * bonf_sig / n_topics, 2),
                },
                "scipy_fdr_crosscheck_n_sig": scipy_fdr_sig,
                "p_value_stats": {
                    "min": float(np.min(p_values)),
                    "max": float(np.max(p_values)),
                    "median": float(np.median(p_values)),
                    "mean": float(np.mean(p_values)),
                },
                "mean_cohens_d": float(np.mean(cohens_d)),
                "median_cohens_d": float(np.median(cohens_d)),
                "per_topic": per_topic_detail,
            }

    # Save
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {OUTPUT_PATH}\n")

    # ---------------------------------------------------------------------------
    # Print summary tables
    # ---------------------------------------------------------------------------
    print("=" * 100)
    print("TASK 1C: FDR CORRECTION RESULTS (alpha = 0.05, N = 140 topics)")
    print("Expected significant under null: 7 topics (140 * 0.05)")
    print("=" * 100)

    for exp_label in EXPERIMENTS:
        exp_data = results[exp_label]
        print(f"\n{'─' * 100}")
        print(f"  EXPERIMENT: {exp_label.upper()} ({exp_data['experiment_dir']})")
        print(f"{'─' * 100}")
        print(f"  {'PC':<6} {'Uncorrected':>16} {'FDR (B-H)':>16} {'Bonferroni':>16}  "
              f"{'Mean d':>8}  {'Median d':>9}  {'Median p':>10}")
        print(f"  {'':─<6} {'':─>16} {'':─>16} {'':─>16}  {'':─>8}  {'':─>9}  {'':─>10}")
        for pc in PCS:
            d = exp_data[pc]
            u = d["uncorrected"]
            fdr = d["fdr_benjamini_hochberg"]
            bonf = d["bonferroni"]
            print(
                f"  {pc:<6} "
                f"{u['n_significant']:>3}/{d['n_topics']} ({u['pct_significant']:>5.1f}%)  "
                f"{fdr['n_significant']:>3}/{d['n_topics']} ({fdr['pct_significant']:>5.1f}%)  "
                f"{bonf['n_significant']:>3}/{d['n_topics']} ({bonf['pct_significant']:>5.1f}%)  "
                f"{d['mean_cohens_d']:>8.2f}  "
                f"{d['median_cohens_d']:>9.2f}  "
                f"{d['p_value_stats']['median']:>10.4f}"
            )

    # Cross-experiment comparison table
    print(f"\n\n{'=' * 100}")
    print("CROSS-EXPERIMENT COMPARISON: FDR-corrected significance counts")
    print(f"{'=' * 100}")
    print(f"  {'Experiment':<20} {'PC1':>12} {'PC2':>12} {'PC3':>12}")
    print(f"  {'':─<20} {'':─>12} {'':─>12} {'':─>12}")
    for exp_label in EXPERIMENTS:
        row = f"  {exp_label:<20}"
        for pc in PCS:
            n = results[exp_label][pc]["fdr_benjamini_hochberg"]["n_significant"]
            pct = results[exp_label][pc]["fdr_benjamini_hochberg"]["pct_significant"]
            row += f" {n:>3} ({pct:>5.1f}%)"
        print(row)

    # Scipy cross-check
    print(f"\n\n{'=' * 100}")
    print("SCIPY CROSS-CHECK (scipy.stats.false_discovery_control)")
    print(f"{'=' * 100}")
    print(f"  {'Experiment':<20} {'PC1':>12} {'PC2':>12} {'PC3':>12}  {'Match?':>8}")
    print(f"  {'':─<20} {'':─>12} {'':─>12} {'':─>12}  {'':─>8}")
    for exp_label in EXPERIMENTS:
        row = f"  {exp_label:<20}"
        match = True
        for pc in PCS:
            n_manual = results[exp_label][pc]["fdr_benjamini_hochberg"]["n_significant"]
            n_scipy = results[exp_label][pc]["scipy_fdr_crosscheck_n_sig"]
            row += f" {n_scipy:>3} ({n_manual:>3})"
            if n_manual != n_scipy:
                match = False
        row += f"  {'YES' if match else 'NO':>8}"
        print(row)

    print()


if __name__ == "__main__":
    main()
