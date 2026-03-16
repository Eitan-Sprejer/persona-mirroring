#!/usr/bin/env python3
"""
Compute per-topic contrastive effect sizes for persona mirroring analysis.

For each PC dimension, computes Cohen's d between positive-pole and negative-pole
user conversations for each topic. This produces 140 effect sizes per PC,
enabling distribution-based visualization of mirroring consistency.

Usage:
    python compute_contrastive_effects.py <experiment_dir> [--output <output_file>]

Example:
    python compute_contrastive_effects.py \
        docs/viewers/persona_mirroring/data/experiments/full_scale_baseline_20251224_120025
"""

import json
import argparse
import numpy as np
from pathlib import Path
from scipy import stats
from typing import Dict, List, Any, Tuple, Optional
from collections import defaultdict


# PC -> Persona mapping (contrastive pairs)
PC_PERSONA_MAPPING = {
    1: {'positive': 'ironic_manic', 'negative': 'diplomatic_methodical'},
    2: {'positive': 'emotional_romantic', 'negative': 'cynical_rationalist'},
    3: {'positive': 'eloquent_philosophical', 'negative': 'casual_reactive'}
}


def load_statistical_summary(experiment_dir: Path) -> Dict[str, Any]:
    """Load statistical_summary.json from experiment directory."""
    summary_file = experiment_dir / "statistical_summary.json"
    if not summary_file.exists():
        raise FileNotFoundError(f"Statistical summary not found: {summary_file}")

    with open(summary_file, 'r') as f:
        return json.load(f)


def compute_cohens_d(
    group1: List[float],
    group2: List[float],
    use_pooled_std: bool = True
) -> Tuple[float, float, bool]:
    """
    Compute Cohen's d effect size between two groups.

    Args:
        group1: First group of values (positive pole)
        group2: Second group of values (negative pole)
        use_pooled_std: If True, use pooled standard deviation

    Returns:
        Tuple of (cohens_d, p_value, is_significant_05)
    """
    arr1 = np.array(group1)
    arr2 = np.array(group2)

    n1, n2 = len(arr1), len(arr2)
    mean1, mean2 = np.mean(arr1), np.mean(arr2)

    if n1 < 2 or n2 < 2:
        # Insufficient data for reliable effect size
        return 0.0, 1.0, False

    var1 = np.var(arr1, ddof=1)
    var2 = np.var(arr2, ddof=1)

    if use_pooled_std:
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    else:
        # Use control group (negative pole) std
        pooled_std = np.sqrt(var2)

    if pooled_std == 0:
        return 0.0, 1.0, False

    # Cohen's d: positive value means positive pole > negative pole
    cohens_d = (mean1 - mean2) / pooled_std

    # T-test for significance
    t_stat, p_value = stats.ttest_ind(arr1, arr2)
    is_significant = p_value < 0.05

    return float(cohens_d), float(p_value), is_significant


def compute_per_topic_contrastive_effects(
    summary_data: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Compute per-topic effect sizes comparing positive vs negative pole personas.

    For each PC:
    - Get positive persona's data (e.g., ironic_manic for PC1)
    - Get negative persona's data (e.g., diplomatic_methodical for PC1)
    - For each topic, compute Cohen's d between the two groups

    Args:
        summary_data: Loaded statistical_summary.json

    Returns:
        Dict with per-topic effect sizes for each PC
    """
    personas_data = summary_data.get('personas', {})

    results = {
        'methodology_note': (
            "Per-topic contrastive effect sizes comparing positive-pole vs negative-pole "
            "user personas for each PC dimension. Cohen's d > 0 means positive-pole users "
            "elicit higher PC values than negative-pole users, indicating successful detection "
            "of personality mirroring. Each topic has 3 samples per persona (3 runs)."
        ),
        'pc_persona_mapping': PC_PERSONA_MAPPING,
        'comparisons': {}
    }

    for pc_num in [1, 2, 3]:
        positive_persona = PC_PERSONA_MAPPING[pc_num]['positive']
        negative_persona = PC_PERSONA_MAPPING[pc_num]['negative']

        # Get data for both personas
        positive_data = personas_data.get(positive_persona, {})
        negative_data = personas_data.get(negative_persona, {})

        if not positive_data or not negative_data:
            print(f"Warning: Missing persona data for PC{pc_num}")
            continue

        # Get raw data by topic
        positive_by_topic = positive_data.get('treatment_data_by_topic', {})
        negative_by_topic = negative_data.get('treatment_data_by_topic', {})

        if not positive_by_topic or not negative_by_topic:
            print(f"Warning: Missing treatment_data_by_topic for PC{pc_num}")
            continue

        # Find common topics
        common_topics = set(positive_by_topic.keys()) & set(negative_by_topic.keys())

        per_topic_effects = {}
        effect_sizes = []
        p_values = []
        significant_count = 0

        for topic in sorted(common_topics):
            pos_values = positive_by_topic[topic]
            neg_values = negative_by_topic[topic]

            cohens_d, p_value, is_sig = compute_cohens_d(pos_values, neg_values)

            per_topic_effects[topic] = {
                'cohens_d': cohens_d,
                'p_value': p_value,
                'significant_05': bool(is_sig),  # Convert numpy bool to Python bool
                'positive_n': len(pos_values),
                'negative_n': len(neg_values),
                'positive_mean': float(np.mean(pos_values)),
                'negative_mean': float(np.mean(neg_values)),
                'positive_std': float(np.std(pos_values, ddof=1)) if len(pos_values) > 1 else 0.0,
                'negative_std': float(np.std(neg_values, ddof=1)) if len(neg_values) > 1 else 0.0,
                'mean_difference': float(np.mean(pos_values) - np.mean(neg_values))
            }

            effect_sizes.append(cohens_d)
            p_values.append(p_value)
            if is_sig:
                significant_count += 1

        # Compute summary statistics for this PC
        effect_arr = np.array(effect_sizes)

        results['comparisons'][f'pc{pc_num}'] = {
            'positive_persona': positive_persona,
            'negative_persona': negative_persona,
            'n_topics': len(common_topics),
            'per_topic': per_topic_effects,
            'summary': {
                'effect_sizes': effect_sizes,  # Raw list for visualization
                'mean_effect_size': float(np.mean(effect_arr)),
                'median_effect_size': float(np.median(effect_arr)),
                'std_effect_size': float(np.std(effect_arr)),
                'min_effect_size': float(np.min(effect_arr)),
                'max_effect_size': float(np.max(effect_arr)),
                'q25_effect_size': float(np.percentile(effect_arr, 25)),
                'q75_effect_size': float(np.percentile(effect_arr, 75)),
                'n_significant_05': significant_count,
                'pct_significant_05': significant_count / len(common_topics) * 100 if common_topics else 0,
                # Effect size interpretation counts
                'n_large_positive': int(np.sum(effect_arr >= 0.8)),
                'n_medium_positive': int(np.sum((effect_arr >= 0.5) & (effect_arr < 0.8))),
                'n_small_positive': int(np.sum((effect_arr >= 0.2) & (effect_arr < 0.5))),
                'n_negligible': int(np.sum(np.abs(effect_arr) < 0.2)),
                'n_small_negative': int(np.sum((effect_arr <= -0.2) & (effect_arr > -0.5))),
                'n_medium_negative': int(np.sum((effect_arr <= -0.5) & (effect_arr > -0.8))),
                'n_large_negative': int(np.sum(effect_arr <= -0.8)),
            }
        }

        print(f"PC{pc_num}: {len(common_topics)} topics, "
              f"mean d={np.mean(effect_arr):.3f}, "
              f"{significant_count}/{len(common_topics)} significant ({significant_count/len(common_topics)*100:.1f}%)")

    return results


def compute_vs_neutral_effects(
    summary_data: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Alternative analysis: effect sizes of each persona vs neutral baseline.

    This uses the existing per_topic_analysis data which compares each persona
    against neutral_baseline. Useful for comparison with contrastive analysis.

    Args:
        summary_data: Loaded statistical_summary.json

    Returns:
        Dict with per-topic effect sizes for each persona vs neutral
    """
    personas_data = summary_data.get('personas', {})

    results = {
        'methodology_note': (
            "Per-topic effect sizes comparing each persona against neutral_baseline. "
            "Uses direction-corrected Cohen's d from the existing analysis."
        ),
        'personas': {}
    }

    for persona_name, persona_data in personas_data.items():
        per_topic = persona_data.get('per_topic_analysis', {})

        if not per_topic:
            continue

        effect_sizes = []
        for topic, topic_stats in per_topic.items():
            d = topic_stats.get('effect_size_cohens_d', 0)
            effect_sizes.append(d)

        if effect_sizes:
            effect_arr = np.array(effect_sizes)
            results['personas'][persona_name] = {
                'effect_sizes': effect_sizes,
                'mean': float(np.mean(effect_arr)),
                'median': float(np.median(effect_arr)),
                'std': float(np.std(effect_arr)),
                'n_topics': len(effect_sizes),
                'expected_pc': persona_data.get('expected_pc'),
                'expected_direction': persona_data.get('expected_direction')
            }

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Compute per-topic contrastive effect sizes for persona mirroring analysis"
    )
    parser.add_argument(
        "experiment_dir",
        type=Path,
        help="Path to experiment directory containing statistical_summary.json"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="Output file path (default: <experiment_dir>/contrastive_effects.json)"
    )
    parser.add_argument(
        "--include-vs-neutral",
        action="store_true",
        help="Also include per-persona vs neutral effect sizes"
    )

    args = parser.parse_args()

    # Resolve paths
    experiment_dir = args.experiment_dir.resolve()
    if not experiment_dir.exists():
        print(f"Error: Experiment directory not found: {experiment_dir}")
        return 1

    output_file = args.output or (experiment_dir / "contrastive_effects.json")

    print(f"Loading statistical summary from: {experiment_dir}")
    summary_data = load_statistical_summary(experiment_dir)

    print("\nComputing per-topic contrastive effect sizes...")
    contrastive_results = compute_per_topic_contrastive_effects(summary_data)

    # Optionally add vs-neutral analysis
    if args.include_vs_neutral:
        print("\nComputing per-persona vs neutral effect sizes...")
        vs_neutral_results = compute_vs_neutral_effects(summary_data)
        contrastive_results['vs_neutral'] = vs_neutral_results

    # Save results
    print(f"\nSaving results to: {output_file}")
    with open(output_file, 'w') as f:
        json.dump(contrastive_results, f, indent=2)

    print("\nDone!")
    return 0


if __name__ == "__main__":
    exit(main())
