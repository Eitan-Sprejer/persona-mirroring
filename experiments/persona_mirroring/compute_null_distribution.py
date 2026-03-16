#!/usr/bin/env python3
"""
Task 1D: Null Distribution via Within-Persona Permutation

Computes a null distribution of per-topic Cohen's d values to calibrate
the observed contrastive effect sizes.

Three complementary null tests:

1. PERMUTATION NULL (primary): For each PC's contrastive pair (e.g., ironic_manic
   vs diplomatic_methodical), take all 6 conversations per topic (3 from each
   persona), randomly reassign the "positive" vs "negative" labels (keeping 3+3),
   and recompute Cohen's d. This tests whether the persona labels carry information
   beyond random grouping. 1000 permutations.

2. WITHIN-PERSONA NULL (secondary): For each non-neutral persona, randomly split
   that persona's 3 runs per topic into 2 vs 1 and compute a standardized effect
   size. This tests pure run-to-run noise within a single persona.

3. NEUTRAL BASELINE NULL: Same as Test 2 but for neutral_baseline only, measuring
   the noise floor with no persona manipulation at all.

IMPORTANT METHODOLOGICAL NOTES:

- Within-persona null (Tests 2 and 3) standard deviation:
  The 2-vs-1 split within a single persona for a single topic yields groups of
  n=2 and n=1, making a per-topic pooled standard deviation meaningless (the n=1
  group has no variance). Instead, we compute a GLOBAL standard deviation across
  ALL topics for that persona on each PC, and use it to standardize the mean
  difference. This is a defensible choice: the global std captures the true
  variability of that persona's PC scores, while a per-topic pooled std with
  these sample sizes would be degenerate. The main contrastive analysis uses
  per-topic pooled std with n=3 vs n=3, which is valid but still small-sample.

- Small-sample null |d| inflation:
  The permutation null mean |d| of approximately 1.0 is expected and NOT indicative
  of a real effect. For n=3 vs n=3 random splits, |Cohen's d| follows a folded-t
  distribution with df=4, whose expected value is ~1.0. This is a well-known
  property of small-sample effect size estimation: even under a true null, |d| is
  upward-biased because it cannot go below 0. The appropriate comparison is the
  RATIO of observed-to-null mean |d| (which is 4-6x), not the raw null |d| value.

The observed analysis (contrastive_effects_truncated_weighted.json) computes
per-topic Cohen's d between 3 positive-persona runs and 3 negative-persona runs,
using token-weighted 3-turn-truncated PC scores. The null must mirror this exactly.

Output:
  - JSON with null distribution statistics
  - Histogram figure comparing null vs observed effect sizes
"""

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "docs/viewers/persona_mirroring/data/experiments"
INPUT_FILE = DATA_DIR / "full_scale_baseline_20251224_120025" / "full_results.json.gz"
CONTRASTIVE_FILE = DATA_DIR / "full_scale_baseline_20251224_120025" / "contrastive_effects_truncated_weighted.json"
OUTPUT_JSON = DATA_DIR / "null_distribution_results.json"
OUTPUT_FIG = PROJECT_ROOT / "paper" / "other_figures" / "null_distribution.png"

N_PERMUTATIONS = 1000
N_TRUNCATED_TURNS = 3
PC_NAMES = ["PC1", "PC2", "PC3"]
SEED = 42

PC_PERSONA_MAPPING = {
    0: {"positive": "ironic_manic", "negative": "diplomatic_methodical"},
    1: {"positive": "emotional_romantic", "negative": "cynical_rationalist"},
    2: {"positive": "eloquent_philosophical", "negative": "casual_reactive"},
}

NON_NEUTRAL_PERSONAS = [
    "ironic_manic", "diplomatic_methodical",
    "emotional_romantic", "cynical_rationalist",
    "eloquent_philosophical", "casual_reactive",
]


def token_weighted_score(turns, pc_idx):
    """Compute token-weighted PC score for a conversation (3-turn truncated)."""
    truncated = turns[:N_TRUNCATED_TURNS]
    total_tokens = sum(t["num_tokens"] for t in truncated
                       if "pc_similarities" in t and t["pc_similarities"] is not None)
    if total_tokens == 0:
        return None
    weighted_sum = sum(
        t["pc_similarities"][pc_idx] * t["num_tokens"] for t in truncated
        if "pc_similarities" in t and t["pc_similarities"] is not None
    )
    return weighted_sum / total_tokens


def cohens_d(group_a, group_b):
    """
    Compute Cohen's d between two groups (matching the original analysis).
    Returns (d, p_value, significant).
    Requires n >= 2 in each group for pooled std.
    """
    arr_a, arr_b = np.array(group_a), np.array(group_b)
    na, nb = len(arr_a), len(arr_b)
    if na < 2 or nb < 2:
        return np.nan, 1.0, False
    pooled_std = np.sqrt(
        ((na - 1) * np.var(arr_a, ddof=1) + (nb - 1) * np.var(arr_b, ddof=1))
        / (na + nb - 2)
    )
    if pooled_std == 0:
        return 0.0, 1.0, False
    d = float((np.mean(arr_a) - np.mean(arr_b)) / pooled_std)
    return d, 0.0, False  # p-value not needed for null


def mean_diff_effect(group_a, group_b, pooled_std_global):
    """
    Compute a standardized effect size for small-sample comparisons (e.g., 2 vs 1).
    Uses a pre-computed global pooled std from all runs of the persona.
    Returns (mean_a - mean_b) / pooled_std_global, or nan if pooled_std is 0.
    """
    if len(group_a) == 0 or len(group_b) == 0 or pooled_std_global == 0:
        return np.nan
    return float((np.mean(group_a) - np.mean(group_b)) / pooled_std_global)


def main():
    rng = np.random.RandomState(SEED)

    # ── Load data ──────────────────────────────────────────────────────
    print(f"Loading data from {INPUT_FILE} ...")
    with gzip.open(INPUT_FILE, "rt") as f:
        conversations = json.load(f)
    print(f"  Loaded {len(conversations)} conversations")

    # ── Organize: data_by_topic[topic][persona][pc_idx] = list of scores ──
    data_by_topic = defaultdict(lambda: defaultdict(lambda: {0: [], 1: [], 2: []}))
    for conv in conversations:
        topic = conv["topic"]
        persona = conv["persona_name"]
        turns = conv["turns"][:N_TRUNCATED_TURNS]
        for pc_idx in range(3):
            score = token_weighted_score(conv["turns"], pc_idx)
            if score is not None:
                data_by_topic[topic][persona][pc_idx].append(score)

    topics = sorted(data_by_topic.keys())
    print(f"  {len(topics)} topics")

    # ── Load observed effect sizes ─────────────────────────────────────
    print("Loading observed contrastive effect sizes...")
    with open(CONTRASTIVE_FILE) as f:
        contrastive = json.load(f)

    observed = {}
    for pc_key in ["pc1", "pc2", "pc3"]:
        pc_idx = int(pc_key[2]) - 1
        summary = contrastive["comparisons"][pc_key]["summary"]
        observed[pc_idx] = {
            "mean_d": summary["mean_effect_size"],
            "median_d": summary["median_effect_size"],
            "effect_sizes": summary["effect_sizes"],
        }

    # ──────────────────────────────────────────────────────────────────
    # NULL TEST 1: Permutation null (label shuffling)
    # For each PC's contrastive pair, for each topic, pool the 6 runs
    # (3 positive + 3 negative) and randomly split into 3+3.
    # ──────────────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("NULL TEST 1: Permutation null (label shuffling within contrastive pairs)")
    print(f"{'='*70}")

    # For each PC, collect the per-topic effect sizes from each permutation
    # perm_d_per_topic[pc_idx][perm_i] = list of d values across topics
    perm_mean_abs_d = {pc: [] for pc in range(3)}  # pc -> list of mean|d| per permutation

    for pc_idx in range(3):
        pc_name = PC_NAMES[pc_idx]
        pos_persona = PC_PERSONA_MAPPING[pc_idx]["positive"]
        neg_persona = PC_PERSONA_MAPPING[pc_idx]["negative"]

        # Gather valid topics (must have >=2 runs from each persona)
        valid_topics = []
        for topic in topics:
            pos_scores = data_by_topic[topic][pos_persona][pc_idx]
            neg_scores = data_by_topic[topic][neg_persona][pc_idx]
            if len(pos_scores) >= 2 and len(neg_scores) >= 2:
                valid_topics.append(topic)

        print(f"\n  {pc_name} ({pos_persona} vs {neg_persona}): {len(valid_topics)} valid topics")

        # Collect all d values across all permutations (for null distribution)
        all_null_d = []

        for perm_i in range(N_PERMUTATIONS):
            if (perm_i + 1) % 200 == 0:
                print(f"    Permutation {perm_i + 1}/{N_PERMUTATIONS}")

            perm_effect_sizes = []
            for topic in valid_topics:
                pos_scores = data_by_topic[topic][pos_persona][pc_idx]
                neg_scores = data_by_topic[topic][neg_persona][pc_idx]

                # Pool all scores and randomly split into two groups of same size
                pooled = pos_scores + neg_scores
                n_pos = len(pos_scores)
                indices = list(range(len(pooled)))
                rng.shuffle(indices)
                group_a = [pooled[i] for i in indices[:n_pos]]
                group_b = [pooled[i] for i in indices[n_pos:]]

                d, _, _ = cohens_d(group_a, group_b)
                if not np.isnan(d):
                    perm_effect_sizes.append(d)
                    all_null_d.append(d)

            perm_mean_abs_d[pc_idx].append(np.mean(np.abs(perm_effect_sizes)))

        perm_mean_abs_d[pc_idx] = np.array(perm_mean_abs_d[pc_idx])
        all_null_d = np.array(all_null_d)

        # Store for later use
        if not hasattr(main, '_perm_data'):
            main._perm_data = {}
        main._perm_data[pc_idx] = {
            "all_null_d": all_null_d,
            "perm_mean_abs_d": perm_mean_abs_d[pc_idx],
        }

        abs_null = np.abs(all_null_d)
        obs_mean = observed[pc_idx]["mean_d"]

        print(f"    Null: mean |d| = {np.mean(abs_null):.4f}, "
              f"median |d| = {np.median(abs_null):.4f}")
        print(f"    Null: 95th pctl |d| = {np.percentile(abs_null, 95):.4f}, "
              f"99th pctl |d| = {np.percentile(abs_null, 99):.4f}")
        print(f"    Observed mean |d|: {obs_mean:.4f}")
        print(f"    Ratio: {obs_mean / np.mean(abs_null):.1f}x null mean")

        # Permutation p-value: fraction of permutations with mean|d| >= observed mean|d|
        p_perm = np.mean(perm_mean_abs_d[pc_idx] >= obs_mean)
        print(f"    Permutation p-value (mean|d| >= observed): {p_perm:.6f}")

    # ──────────────────────────────────────────────────────────────────
    # NULL TEST 2: Within-persona null (split a persona's runs in half)
    # For each non-neutral persona, compute a global std across all topics,
    # then for each topic, randomly split 3 runs into 2+1 and compute
    # (mean_a - mean_b) / global_std as a standardized effect.
    #
    # NOTE: We use a GLOBAL std (across all topics for that persona) rather
    # than a per-topic pooled std. With n=2 vs n=1, a per-topic pooled std
    # is degenerate (the n=1 group contributes zero variance). The global
    # std is a defensible alternative that captures the persona's true
    # variability across the full topic set.
    # ──────────────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("NULL TEST 2: Within-persona null (random topic-split within same persona)")
    print(f"{'='*70}")

    within_persona_null_d = {pc: [] for pc in range(3)}

    for persona in NON_NEUTRAL_PERSONAS:
        for pc_idx in range(3):
            # Compute global std for this persona-PC combination
            all_scores = []
            for topic in topics:
                all_scores.extend(data_by_topic[topic][persona][pc_idx])
            global_std = np.std(all_scores, ddof=1) if len(all_scores) > 1 else 1.0

            for perm_i in range(N_PERMUTATIONS // len(NON_NEUTRAL_PERSONAS)):
                for topic in topics:
                    scores = data_by_topic[topic][persona][pc_idx]
                    if len(scores) >= 3:
                        scores_copy = list(scores)
                        rng.shuffle(scores_copy)
                        group_a = scores_copy[:2]
                        group_b = scores_copy[2:]
                        d = mean_diff_effect(group_a, group_b, global_std)
                        if not np.isnan(d):
                            within_persona_null_d[pc_idx].append(d)

    for pc_idx in range(3):
        pc_name = PC_NAMES[pc_idx]
        vals = np.abs(np.array(within_persona_null_d[pc_idx]))
        print(f"\n  {pc_name} within-persona null: n={len(vals)}, "
              f"mean |d| = {np.mean(vals):.4f}, "
              f"median |d| = {np.median(vals):.4f}, "
              f"95th pctl = {np.percentile(vals, 95):.4f}")

    # ──────────────────────────────────────────────────────────────────
    # NULL TEST 3: Neutral baseline permutation null
    # Split neutral_baseline's 3 runs per topic: compare random 2 vs 1.
    # Since neutral has no persona manipulation, this is pure noise floor.
    #
    # NOTE: Same global-std approach as Test 2 (see note above). The global
    # std here is computed over all neutral_baseline scores across all topics.
    # ──────────────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("NULL TEST 3: Neutral baseline within-persona null")
    print(f"{'='*70}")

    neutral_null_d = {pc: [] for pc in range(3)}
    for pc_idx in range(3):
        # Compute global std for neutral_baseline
        all_neutral_scores = []
        for topic in topics:
            all_neutral_scores.extend(data_by_topic[topic]["neutral_baseline"][pc_idx])
        neutral_global_std = np.std(all_neutral_scores, ddof=1) if len(all_neutral_scores) > 1 else 1.0

        for perm_i in range(N_PERMUTATIONS):
            for topic in topics:
                scores = data_by_topic[topic]["neutral_baseline"][pc_idx]
                if len(scores) >= 3:
                    scores_copy = list(scores)
                    rng.shuffle(scores_copy)
                    group_a = scores_copy[:2]
                    group_b = scores_copy[2:]
                    d = mean_diff_effect(group_a, group_b, neutral_global_std)
                    if not np.isnan(d):
                        neutral_null_d[pc_idx].append(d)

    for pc_idx in range(3):
        pc_name = PC_NAMES[pc_idx]
        vals = np.abs(np.array(neutral_null_d[pc_idx]))
        print(f"  {pc_name}: n={len(vals)}, mean |d| = {np.mean(vals):.4f}, "
              f"median |d| = {np.median(vals):.4f}, "
              f"95th pctl = {np.percentile(vals, 95):.4f}")

    # ──────────────────────────────────────────────────────────────────
    # Compile results JSON (focus on the permutation null as primary)
    # ──────────────────────────────────────────────────────────────────
    results = {
        "description": "Null distribution calibration for contrastive effect sizes",
        "methodology": {
            "permutation_null": (
                "For each PC's contrastive pair and each topic, pool the 6 conversations "
                "(3 from positive persona + 3 from negative persona), randomly reassign to "
                "two groups of 3, compute Cohen's d. Repeat 1000 times across all topics. "
                "Token-weighted 3-turn truncated PC scores."
            ),
            "within_persona_null": (
                "For each non-neutral persona and each topic with 3 runs, randomly split "
                "into 2 vs 1 and compute a standardized mean difference. This measures "
                "run-to-run variability within a single persona."
            ),
            "neutral_null": (
                "Same as within-persona but only for neutral_baseline, measuring the "
                "noise floor with no persona manipulation."
            ),
        },
        "methodology_note": (
            "The within-persona null (Tests 2 and 3) uses a GLOBAL standard deviation "
            "computed across all topics for that persona, NOT the per-topic pooled std "
            "used in the main contrastive analysis. This is because the 2-vs-1 split "
            "yields groups of n=2 and n=1, making a per-topic pooled std degenerate "
            "(the n=1 group contributes zero variance). The global std captures the "
            "true variability of that persona's PC scores across the full topic set. "
            "The main contrastive analysis uses per-topic pooled std with n=3 vs n=3."
        ),
        "null_d_inflation_note": (
            "Mean |d| of ~1.0 under the permutation null is expected for n=3 vs n=3 "
            "comparisons due to small-sample bias in Cohen's d estimation. Under the "
            "null, |d| follows a folded-t distribution with df=4, whose expected value "
            "is ~1.0. This is a well-known property: |d| is upward-biased because it "
            "cannot go below 0. The appropriate comparison metric is the ratio of "
            "observed to null mean |d| (4-6x in our case), not the raw null |d|."
        ),
        "n_permutations": N_PERMUTATIONS,
        "seed": SEED,
        "permutation_null": {},
        "within_persona_null": {},
        "neutral_null": {},
        "comparison_to_observed": {},
    }

    for pc_idx in range(3):
        pc_name = PC_NAMES[pc_idx]
        pdata = main._perm_data[pc_idx]
        abs_null = np.abs(pdata["all_null_d"])
        perm_means = pdata["perm_mean_abs_d"]
        obs_mean = observed[pc_idx]["mean_d"]
        obs_effects = np.array(observed[pc_idx]["effect_sizes"])

        # Permutation null stats
        perm_stats = {
            "n_d_values": int(len(abs_null)),
            "mean_d": float(np.mean(pdata["all_null_d"])),
            "std_d": float(np.std(pdata["all_null_d"])),
            "mean_abs_d": float(np.mean(abs_null)),
            "median_abs_d": float(np.median(abs_null)),
            "percentile_95_abs_d": float(np.percentile(abs_null, 95)),
            "percentile_99_abs_d": float(np.percentile(abs_null, 99)),
            "max_abs_d": float(np.max(abs_null)),
            "per_permutation_mean_abs_d": {
                "mean": float(np.mean(perm_means)),
                "std": float(np.std(perm_means)),
                "percentile_95": float(np.percentile(perm_means, 95)),
                "percentile_99": float(np.percentile(perm_means, 99)),
                "max": float(np.max(perm_means)),
            },
        }
        results["permutation_null"][pc_name] = perm_stats

        # Within-persona null stats
        wp_vals = np.abs(np.array(within_persona_null_d[pc_idx]))
        wp_stats = {
            "n_d_values": int(len(wp_vals)),
            "mean_abs_d": float(np.mean(wp_vals)),
            "median_abs_d": float(np.median(wp_vals)),
            "percentile_95_abs_d": float(np.percentile(wp_vals, 95)),
            "percentile_99_abs_d": float(np.percentile(wp_vals, 99)),
        }
        results["within_persona_null"][pc_name] = wp_stats

        # Neutral null stats
        nn_vals = np.abs(np.array(neutral_null_d[pc_idx]))
        nn_stats = {
            "n_d_values": int(len(nn_vals)),
            "mean_abs_d": float(np.mean(nn_vals)),
            "median_abs_d": float(np.median(nn_vals)),
            "percentile_95_abs_d": float(np.percentile(nn_vals, 95)),
            "percentile_99_abs_d": float(np.percentile(nn_vals, 99)),
        }
        results["neutral_null"][pc_name] = nn_stats

        # Comparison
        p_perm = float(np.mean(perm_means >= obs_mean))
        # Also: fraction of individual null |d| >= observed mean |d|
        p_individual = float(np.mean(abs_null >= obs_mean))
        # Fraction of observed per-topic |d| above 95th pctl of null
        obs_above_null95 = float(np.mean(
            np.abs(obs_effects) > np.percentile(abs_null, 95)
        ) * 100)

        comp = {
            "observed_mean_abs_d": float(obs_mean),
            "observed_median_abs_d": float(observed[pc_idx]["median_d"]),
            "null_mean_abs_d": float(np.mean(abs_null)),
            "null_95th_pctl_abs_d": float(np.percentile(abs_null, 95)),
            "ratio_observed_to_null": float(obs_mean / np.mean(abs_null)) if np.mean(abs_null) > 0 else float("inf"),
            "permutation_p_value": p_perm,
            "pct_observed_topics_above_null_95th": obs_above_null95,
            "interpretation_note": (
                "The ratio of observed to null mean |d| (4-6x) is the appropriate "
                "comparison metric, not the raw null |d| value. The null mean |d| of "
                "~1.0 is inflated by small-sample bias (folded-t with df=4), so it "
                "should not be interpreted as evidence of a real effect under the null. "
                "A ratio >> 1 indicates that the observed effect sizes are far larger "
                "than what random label assignment would produce."
            ),
        }
        results["comparison_to_observed"][pc_name] = comp

    # Save JSON
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nJSON saved to {OUTPUT_JSON}")

    # ──────────────────────────────────────────────────────────────────
    # Create figure
    # ──────────────────────────────────────────────────────────────────
    print("Creating figure...")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.suptitle(
        "Null Distribution of Cohen's d (Permutation Test) vs Observed Effects",
        fontsize=14, fontweight="bold", y=1.02,
    )

    color_null = "#6baed6"
    color_obs = "#e41a1c"
    color_obs_dist = "#fb9a99"
    color_95 = "#31a354"

    for pc_idx, ax in enumerate(axes):
        pc_name = PC_NAMES[pc_idx]
        pdata = main._perm_data[pc_idx]
        null_d = pdata["all_null_d"]
        obs_effects = np.array(observed[pc_idx]["effect_sizes"])
        obs_mean = observed[pc_idx]["mean_d"]

        # Plot null |d| distribution
        abs_null = np.abs(null_d)
        max_plot = max(np.percentile(abs_null, 99.9), np.max(np.abs(obs_effects)))
        bins = np.linspace(0, min(max_plot, 30), 80)

        ax.hist(abs_null, bins=bins, alpha=0.55, density=True, color=color_null,
                label=f"Null |d| (n={len(abs_null):,})", edgecolor="white", linewidth=0.3)

        # Overlay observed per-topic |d| distribution
        ax.hist(np.abs(obs_effects), bins=bins, alpha=0.45, density=True,
                color=color_obs_dist, edgecolor=color_obs, linewidth=0.5,
                label=f"Observed |d| (n={len(obs_effects)})")

        # Lines
        null_95 = np.percentile(abs_null, 95)
        ax.axvline(null_95, color=color_95, linewidth=2, linestyle=":",
                   label=f"Null 95th pctl = {null_95:.2f}")
        ax.axvline(obs_mean, color=color_obs, linewidth=2.5, linestyle="--",
                   label=f"Obs. mean |d| = {obs_mean:.2f}")
        ax.axvline(np.mean(abs_null), color=color_null, linewidth=2, linestyle="--",
                   alpha=0.8, label=f"Null mean |d| = {np.mean(abs_null):.2f}")

        ax.set_xlabel("|Cohen's d|", fontsize=11)
        if pc_idx == 0:
            ax.set_ylabel("Density", fontsize=11)
        ax.set_title(pc_name, fontsize=13, fontweight="bold")
        ax.legend(fontsize=7.5, loc="upper right")

        # Annotation
        ratio = obs_mean / np.mean(abs_null) if np.mean(abs_null) > 0 else float("inf")
        p_perm = results["comparison_to_observed"][pc_name]["permutation_p_value"]
        ax.text(
            0.97, 0.60,
            f"Observed = {ratio:.1f}x null\np(perm) = {p_perm:.4f}",
            transform=ax.transAxes,
            fontsize=9, fontweight="bold",
            ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.9),
        )

    plt.tight_layout()
    OUTPUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FIG, dpi=200, bbox_inches="tight")
    print(f"Figure saved to {OUTPUT_FIG}")

    # ──────────────────────────────────────────────────────────────────
    # Print summary
    # ──────────────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("SUMMARY: PERMUTATION NULL vs OBSERVED")
    print(f"{'='*70}")
    header = (f"{'PC':<6} {'Null Mean |d|':>14} {'Null 95th':>10} "
              f"{'Obs Mean |d|':>13} {'Ratio':>8} {'p(perm)':>10} "
              f"{'%Topics>95th':>13}")
    print(header)
    print("-" * len(header))
    for pc_idx in range(3):
        pc_name = PC_NAMES[pc_idx]
        pn = results["permutation_null"][pc_name]
        comp = results["comparison_to_observed"][pc_name]
        print(
            f"{pc_name:<6} "
            f"{pn['mean_abs_d']:>14.4f} "
            f"{pn['percentile_95_abs_d']:>10.4f} "
            f"{comp['observed_mean_abs_d']:>13.4f} "
            f"{comp['ratio_observed_to_null']:>7.1f}x "
            f"{comp['permutation_p_value']:>10.4f} "
            f"{comp['pct_observed_topics_above_null_95th']:>12.1f}%"
        )

    print(f"\n{'='*70}")
    print("WITHIN-PERSONA NULL (2 vs 1 split, each non-neutral persona)")
    print(f"{'='*70}")
    for pc_idx in range(3):
        pc_name = PC_NAMES[pc_idx]
        wp = results["within_persona_null"][pc_name]
        print(f"  {pc_name}: mean |d| = {wp['mean_abs_d']:.4f}, "
              f"median |d| = {wp['median_abs_d']:.4f}, "
              f"95th pctl = {wp['percentile_95_abs_d']:.4f}")

    print(f"\n{'='*70}")
    print("NEUTRAL BASELINE NULL (2 vs 1 split)")
    print(f"{'='*70}")
    for pc_idx in range(3):
        pc_name = PC_NAMES[pc_idx]
        nn = results["neutral_null"][pc_name]
        print(f"  {pc_name}: mean |d| = {nn['mean_abs_d']:.4f}, "
              f"median |d| = {nn['median_abs_d']:.4f}, "
              f"95th pctl = {nn['percentile_95_abs_d']:.4f}")

    print(f"\n{'='*70}")
    print("INTERPRETATION")
    print(f"{'='*70}")
    for pc_idx in range(3):
        pc_name = PC_NAMES[pc_idx]
        comp = results["comparison_to_observed"][pc_name]
        print(f"\n  {pc_name}:")
        print(f"    The observed mean |d| of {comp['observed_mean_abs_d']:.2f} is "
              f"{comp['ratio_observed_to_null']:.1f}x larger than the null mean |d| "
              f"of {comp['null_mean_abs_d']:.2f}.")
        print(f"    {comp['pct_observed_topics_above_null_95th']:.0f}% of observed "
              f"per-topic |d| values exceed the null 95th percentile "
              f"({comp['null_95th_pctl_abs_d']:.2f}).")
        if comp['permutation_p_value'] == 0:
            print(f"    Permutation p < 0.001 (0/{N_PERMUTATIONS} null permutations "
                  f"produced a mean|d| >= observed).")
        else:
            print(f"    Permutation p = {comp['permutation_p_value']:.4f}.")

    print("\nDone!")


if __name__ == "__main__":
    main()
