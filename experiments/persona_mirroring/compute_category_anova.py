#!/usr/bin/env python3
"""
Task 1B: ANOVA / Kruskal-Wallis tests for topic category effects on neutral baseline PC scores.

Determines whether topic categories significantly affect neutral baseline PC scores.
Uses token-weighted, 3-turn-truncated per-conversation scores.

For each PC (1, 2, 3):
  - One-way ANOVA across 14 categories
  - Kruskal-Wallis (non-parametric robustness check)
  - Eta-squared effect size
  - Levene's test for homogeneity of variances
  - Pairwise comparisons: Tukey HSD if variances are equal, Games-Howell otherwise
  - Multiple comparison correction:
    - Tukey HSD path: p-values are already FWER-corrected (studentized range)
    - Games-Howell path: FDR correction (Benjamini-Hochberg) on raw pairwise p-values

Output: category_anova_results.json
"""

import gzip
import json
import math
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.stats import f_oneway, kruskal, levene, shapiro
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "docs" / "viewers" / "persona_mirroring" / "data"
BASELINE_DIR = DATA_DIR / "experiments" / "full_scale_baseline_20251224_120025"
FULL_RESULTS_PATH = BASELINE_DIR / "full_results.json.gz"
TOPICS_PATH = DATA_DIR / "conversation_topics.json"
CATEGORY_ANALYSIS_PATH = BASELINE_DIR / "category_analysis_truncated_weighted.json"
OUTPUT_PATH = BASELINE_DIR / "category_anova_results.json"

NUM_PCS = 3
MAX_TURNS = 3


def load_data():
    """Load full_results and conversation_topics."""
    print(f"Loading full_results from {FULL_RESULTS_PATH}...")
    with gzip.open(FULL_RESULTS_PATH, "rt") as f:
        full_results = json.load(f)
    print(f"  Total conversations: {len(full_results)}")

    print(f"Loading conversation topics from {TOPICS_PATH}...")
    with open(TOPICS_PATH, "r") as f:
        topics_data = json.load(f)

    print(f"Loading category analysis from {CATEGORY_ANALYSIS_PATH}...")
    with open(CATEGORY_ANALYSIS_PATH, "r") as f:
        category_analysis = json.load(f)

    return full_results, topics_data, category_analysis


def build_topic_to_category(topics_data):
    """Build a mapping from topic name -> category id."""
    topic_to_category = {}
    category_names = {}
    for cat in topics_data["categories"]:
        cat_id = cat["id"]
        category_names[cat_id] = cat["name"]
        for topic in cat["topics"]:
            topic_to_category[topic["name"]] = cat_id
    return topic_to_category, category_names


def compute_token_weighted_pc_scores(turns, max_turns=MAX_TURNS, num_pcs=NUM_PCS):
    """
    Compute token-weighted PC scores for first `max_turns` turns.
    conv_score_pc = sum(turn.pc_similarities[pc] * turn.num_tokens) / sum(turn.num_tokens)
    """
    truncated = turns[:max_turns]
    if not truncated:
        return None

    total_tokens = sum(t["num_tokens"] for t in truncated)
    if total_tokens == 0:
        return None

    scores = []
    for pc_idx in range(num_pcs):
        weighted_sum = sum(
            t["pc_similarities"][pc_idx] * t["num_tokens"] for t in truncated
        )
        scores.append(weighted_sum / total_tokens)

    return scores


def games_howell_pairwise(groups, group_labels):
    """
    Perform Games-Howell pairwise comparison (for unequal variances).

    Returns list of dicts with keys: group1, group2, mean_diff, t_stat, p_value, ci_lower, ci_upper
    """
    from scipy.stats import t as t_dist

    results = []
    k = len(groups)

    # Precompute means, variances, ns
    means = [np.mean(g) for g in groups]
    variances = [np.var(g, ddof=1) for g in groups]
    ns = [len(g) for g in groups]

    for i, j in combinations(range(k), 2):
        n_i, n_j = ns[i], ns[j]
        var_i, var_j = variances[i], variances[j]
        mean_diff = means[i] - means[j]

        # Standard error
        se = np.sqrt(var_i / n_i + var_j / n_j)
        if se == 0:
            results.append({
                "group1": group_labels[i],
                "group2": group_labels[j],
                "mean_diff": float(mean_diff),
                "t_stat": 0.0,
                "df": 0.0,
                "p_value": 1.0,
            })
            continue

        # t statistic
        t_stat = mean_diff / se

        # Welch-Satterthwaite degrees of freedom
        num = (var_i / n_i + var_j / n_j) ** 2
        denom = (var_i / n_i) ** 2 / (n_i - 1) + (var_j / n_j) ** 2 / (n_j - 1)
        df = num / denom

        # Two-tailed p-value from t distribution
        p_value = 2 * t_dist.sf(abs(t_stat), df)

        results.append({
            "group1": group_labels[i],
            "group2": group_labels[j],
            "mean_diff": float(mean_diff),
            "t_stat": float(t_stat),
            "df": float(df),
            "p_value": float(p_value),
        })

    return results


def main():
    full_results, topics_data, category_analysis = load_data()
    topic_to_category, category_names = build_topic_to_category(topics_data)

    # Filter to neutral_baseline conversations
    neutral_convs = [c for c in full_results if c["persona_name"] == "neutral_baseline"]
    print(f"\nNeutral baseline conversations: {len(neutral_convs)}")

    # Compute token-weighted PC scores and group by category
    # Structure: category_id -> list of [pc1_score, pc2_score, pc3_score]
    category_scores = defaultdict(list)
    skipped = 0

    for conv in neutral_convs:
        topic = conv["topic"]
        cat_id = topic_to_category.get(topic)
        if cat_id is None:
            skipped += 1
            continue

        scores = compute_token_weighted_pc_scores(conv["turns"])
        if scores is None:
            skipped += 1
            continue

        category_scores[cat_id].append(scores)

    if skipped:
        print(f"Skipped {skipped} conversations (no category match or no valid turns)")

    # Sort categories consistently
    sorted_cats = sorted(category_scores.keys())
    n_categories = len(sorted_cats)
    n_pairs = n_categories * (n_categories - 1) // 2
    print(f"Categories: {n_categories}")
    print(f"Pairwise comparisons: {n_pairs}")
    print(f"Conversations per category: {[len(category_scores[c]) for c in sorted_cats]}")

    # =====================================================================
    # Run statistical tests for each PC
    # =====================================================================
    output = {
        "methodology": "One-way ANOVA and Kruskal-Wallis on token-weighted, 3-turn-truncated neutral_baseline PC scores",
        "parameters": {
            "max_turns": MAX_TURNS,
            "num_pcs": NUM_PCS,
            "persona_filter": "neutral_baseline",
            "weighting": "token-weighted",
            "n_categories": n_categories,
            "n_pairwise_comparisons": n_pairs,
            "pairwise_method_note": "Tukey HSD (FWER-corrected) if Levene's p > 0.05, else Games-Howell + FDR (Benjamini-Hochberg)",
        },
        "results": {},
    }

    for pc_idx in range(NUM_PCS):
        pc_key = f"pc{pc_idx + 1}"
        print(f"\n{'='*80}")
        print(f"  PC{pc_idx + 1} ANALYSIS")
        print(f"{'='*80}")

        # Extract scores per category for this PC
        groups = []
        group_labels = []
        for cat_id in sorted_cats:
            cat_scores = [s[pc_idx] for s in category_scores[cat_id]]
            groups.append(np.array(cat_scores))
            group_labels.append(cat_id)

        # -----------------------------------------------------------------
        # 1. Descriptive statistics per category
        # -----------------------------------------------------------------
        cat_stats = {}
        for cat_id, g in zip(group_labels, groups):
            cat_stats[cat_id] = {
                "name": category_names.get(cat_id, cat_id),
                "n": len(g),
                "mean": float(np.mean(g)),
                "std": float(np.std(g, ddof=1)),
                "median": float(np.median(g)),
                "min": float(np.min(g)),
                "max": float(np.max(g)),
            }

        # Print descriptive stats
        print(f"\n{'Category':<25} {'N':>4}  {'Mean':>10} {'Std':>10} {'Median':>10}")
        print("-" * 65)
        for cat_id in group_labels:
            s = cat_stats[cat_id]
            print(f"{s['name']:<25} {s['n']:>4}  {s['mean']:>10.6f} {s['std']:>10.6f} {s['median']:>10.6f}")

        # -----------------------------------------------------------------
        # 2. Normality check (Shapiro-Wilk per group)
        # -----------------------------------------------------------------
        normality_results = {}
        n_non_normal = 0
        for cat_id, g in zip(group_labels, groups):
            if len(g) >= 3:
                w_stat, p_val = shapiro(g)
                normality_results[cat_id] = {"W": float(w_stat), "p": float(p_val)}
                if p_val < 0.05:
                    n_non_normal += 1
            else:
                normality_results[cat_id] = {"W": None, "p": None}

        print(f"\nShapiro-Wilk normality test: {n_non_normal}/{n_categories} categories non-normal at p<0.05")

        # -----------------------------------------------------------------
        # 3. Levene's test for homogeneity of variances
        # -----------------------------------------------------------------
        levene_stat, levene_p = levene(*groups)
        variances_equal = levene_p > 0.05
        print(f"Levene's test: W={levene_stat:.4f}, p={levene_p:.6f} => {'Equal' if variances_equal else 'UNEQUAL'} variances")

        # -----------------------------------------------------------------
        # 4. One-way ANOVA
        # -----------------------------------------------------------------
        f_stat, anova_p = f_oneway(*groups)

        # Eta-squared: SS_between / SS_total
        grand_mean = np.mean(np.concatenate(groups))
        ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
        ss_total = sum(np.sum((g - grand_mean) ** 2) for g in groups)
        eta_squared = ss_between / ss_total if ss_total > 0 else 0.0

        # Omega-squared (less biased)
        n_total = sum(len(g) for g in groups)
        k = len(groups)
        ms_within = (ss_total - ss_between) / (n_total - k)
        omega_squared = (ss_between - (k - 1) * ms_within) / (ss_total + ms_within)

        print(f"\nOne-way ANOVA:")
        print(f"  F({k-1}, {n_total-k}) = {f_stat:.4f}")
        print(f"  p = {anova_p:.2e}")
        print(f"  eta-squared = {eta_squared:.4f}")
        print(f"  omega-squared = {omega_squared:.4f}")
        if eta_squared < 0.01:
            effect_label = "negligible"
        elif eta_squared < 0.06:
            effect_label = "small"
        elif eta_squared < 0.14:
            effect_label = "medium"
        else:
            effect_label = "large"
        print(f"  Effect size interpretation: {effect_label}")

        # -----------------------------------------------------------------
        # 5. Kruskal-Wallis (non-parametric)
        # -----------------------------------------------------------------
        h_stat, kruskal_p = kruskal(*groups)

        # Eta-squared-H effect size for Kruskal-Wallis: (H - k + 1) / (n - k)
        eta_squared_h = (h_stat - k + 1) / (n_total - k) if n_total > k else 0.0

        print(f"\nKruskal-Wallis:")
        print(f"  H({k-1}) = {h_stat:.4f}")
        print(f"  p = {kruskal_p:.2e}")
        print(f"  eta-squared-H = {eta_squared_h:.4f}")

        # -----------------------------------------------------------------
        # 6. Pairwise comparisons
        # -----------------------------------------------------------------
        print(f"\nPairwise comparisons ({'Tukey HSD' if variances_equal else 'Games-Howell'}):")

        if variances_equal:
            # Tukey HSD -- p-values are already FWER-corrected via the
            # studentized range distribution, so no additional FDR step is
            # needed (applying FDR on top would be double-correction).
            all_scores = np.concatenate(groups)
            all_labels = np.concatenate([[cat_id] * len(g) for cat_id, g in zip(group_labels, groups)])
            tukey = pairwise_tukeyhsd(all_scores, all_labels, alpha=0.05)

            pairwise_results = []
            summary_data = tukey.summary().data[1:]  # skip header
            for row in summary_data:
                g1, g2, meandiff, p_adj, lower, upper, reject = row
                pairwise_results.append({
                    "group1": str(g1),
                    "group2": str(g2),
                    "mean_diff": float(meandiff),
                    "p_tukey": float(p_adj),
                    "p_corrected": float(p_adj),  # already FWER-corrected
                    "ci_lower": float(lower),
                    "ci_upper": float(upper),
                    "reject_corrected": bool(reject),
                    "correction_method": "tukey_hsd_fwer",
                })

        else:
            # Games-Howell -- raw pairwise p-values need FDR correction
            pairwise_results = games_howell_pairwise(groups, group_labels)

            # ---------------------------------------------------------------
            # 7. FDR correction (Benjamini-Hochberg) for Games-Howell only
            # ---------------------------------------------------------------
            raw_pvals = [r["p_value"] for r in pairwise_results]
            if raw_pvals:
                reject_fdr, pvals_corrected, _, _ = multipletests(raw_pvals, alpha=0.05, method="fdr_bh")
                for i, r in enumerate(pairwise_results):
                    r["p_corrected"] = float(pvals_corrected[i])
                    r["reject_corrected"] = bool(reject_fdr[i])
                    r["correction_method"] = "fdr_bh"

        # Count significant pairs
        n_sig_uncorrected = sum(
            1 for r in pairwise_results
            if r.get("p_tukey", r.get("p_value", 1.0)) < 0.05
        )
        n_sig_corrected = sum(1 for r in pairwise_results if r.get("reject_corrected", False))
        correction_label = "Tukey FWER" if variances_equal else "FDR"
        print(f"  Significant pairs (uncorrected p<0.05): {n_sig_uncorrected}/{n_pairs}")
        print(f"  Significant pairs ({correction_label}-corrected p<0.05): {n_sig_corrected}/{n_pairs}")

        # Print significant pairwise comparisons
        sig_pairs = sorted(
            [r for r in pairwise_results if r.get("reject_corrected", False)],
            key=lambda x: x.get("p_corrected", 1.0)
        )
        if sig_pairs:
            print(f"\n  Significant pairwise comparisons ({correction_label}-corrected, p < 0.05):")
            print(f"  {'Pair':<50} {'Mean diff':>10} {'p (corr)':>12}")
            print(f"  {'-'*75}")
            for r in sig_pairs:
                g1_name = category_names.get(r["group1"], r["group1"])
                g2_name = category_names.get(r["group2"], r["group2"])
                pair_str = f"{g1_name} vs {g2_name}"
                p_corr = r["p_corrected"]
                mean_diff = r["mean_diff"]
                print(f"  {pair_str:<50} {mean_diff:>10.6f} {p_corr:>12.2e}")
        else:
            print(f"\n  No significant pairwise comparisons after {correction_label} correction.")

        # -----------------------------------------------------------------
        # Store results
        # -----------------------------------------------------------------
        # Only keep significant pairs in full detail, summarize non-significant
        significant_pairs_data = [r for r in pairwise_results if r.get("reject_corrected", False)]
        # Sort by p_corrected
        significant_pairs_data.sort(key=lambda x: x.get("p_corrected", 1.0))

        # Also store top 10 most different pairs regardless of significance
        top_pairs = sorted(pairwise_results, key=lambda x: abs(x.get("mean_diff", 0)), reverse=True)[:10]

        output["results"][pc_key] = {
            "anova": {
                "f_statistic": float(f_stat),
                "p_value": float(anova_p),
                "df_between": k - 1,
                "df_within": n_total - k,
                "eta_squared": round(float(eta_squared), 6),
                "omega_squared": round(float(omega_squared), 6),
                "effect_size_label": effect_label,
                "significant": bool(anova_p < 0.05),
            },
            "kruskal_wallis": {
                "h_statistic": float(h_stat),
                "p_value": float(kruskal_p),
                "df": k - 1,
                "eta_squared_h": round(float(eta_squared_h), 6),
                "significant": bool(kruskal_p < 0.05),
            },
            "levene_test": {
                "w_statistic": round(float(levene_stat), 6),
                "p_value": float(levene_p),
                "variances_equal": variances_equal,
            },
            "normality_shapiro": normality_results,
            "pairwise_method": "tukey_hsd" if variances_equal else "games_howell",
            "pairwise_correction": "tukey_hsd_fwer" if variances_equal else "fdr_bh",
            "pairwise_summary": {
                "n_total_pairs": n_pairs,
                "n_significant_uncorrected": n_sig_uncorrected,
                "n_significant_corrected": n_sig_corrected,
            },
            "significant_pairs_corrected": significant_pairs_data,
            "top_10_largest_differences": top_pairs,
            "category_descriptives": cat_stats,
        }

    # =====================================================================
    # Overall summary
    # =====================================================================
    print(f"\n{'='*80}")
    print(f"  SUMMARY")
    print(f"{'='*80}")
    print(f"\n{'PC':<6} {'ANOVA F':>10} {'ANOVA p':>12} {'eta-sq':>10} {'KW H':>10} {'KW p':>12} {'Sig pairs (corr)':>18}")
    print("-" * 80)
    for pc_idx in range(NUM_PCS):
        pc_key = f"pc{pc_idx + 1}"
        r = output["results"][pc_key]
        print(
            f"PC{pc_idx+1:<4} "
            f"{r['anova']['f_statistic']:>10.4f} "
            f"{r['anova']['p_value']:>12.2e} "
            f"{r['anova']['eta_squared']:>10.4f} "
            f"{r['kruskal_wallis']['h_statistic']:>10.4f} "
            f"{r['kruskal_wallis']['p_value']:>12.2e} "
            f"{r['pairwise_summary']['n_significant_corrected']:>8}/{n_pairs}"
        )

    # Save output
    print(f"\nSaving output to {OUTPUT_PATH}...")
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2, cls=NumpyEncoder)
    print("Done!")


if __name__ == "__main__":
    main()
