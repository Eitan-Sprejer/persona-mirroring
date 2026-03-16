#!/usr/bin/env python3
"""
Compute per-topic contrastive effect sizes with 3-turn truncation and token-weighted averaging.

Reads directly from full_results.json.gz (not statistical_summary.json).

Usage:
    python compute_contrastive_truncated_weighted.py <experiment_dir>
    python compute_contrastive_truncated_weighted.py --all
"""

import json
import gzip
import argparse
import numpy as np
from pathlib import Path
from scipy import stats
from collections import defaultdict

MAX_TURNS = 3

PC_PERSONA_MAPPING = {
    1: {'positive': 'ironic_manic', 'negative': 'diplomatic_methodical'},
    2: {'positive': 'emotional_romantic', 'negative': 'cynical_rationalist'},
    3: {'positive': 'eloquent_philosophical', 'negative': 'casual_reactive'}
}

EXPERIMENTS_DIR = Path("docs/viewers/persona_mirroring/data/experiments")

ALL_EXPERIMENTS = [
    "full_scale_baseline_20251224_120025",
    "full_scale_mirror_explicit_20260101_123729",
    "full_scale_trait_explicit_20251231_201940",
    "full_scale_anti_trait_20260101_224312",
]


def compute_cohens_d(group1, group2):
    arr1, arr2 = np.array(group1), np.array(group2)
    n1, n2 = len(arr1), len(arr2)
    if n1 < 2 or n2 < 2:
        return 0.0, 1.0, False
    pooled_std = np.sqrt(((n1 - 1) * np.var(arr1, ddof=1) + (n2 - 1) * np.var(arr2, ddof=1)) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0, 1.0, False
    d = float((np.mean(arr1) - np.mean(arr2)) / pooled_std)
    _, p = stats.ttest_ind(arr1, arr2)
    return d, float(p), p < 0.05


def compute_for_experiment(experiment_dir: Path):
    gz_file = experiment_dir / "full_results.json.gz"
    if not gz_file.exists():
        print(f"  Skipping {experiment_dir.name}: no full_results.json.gz")
        return None

    with gzip.open(gz_file, 'rt') as f:
        results = json.load(f)

    print(f"  Loaded {len(results)} conversations")

    # Compute token-weighted PC scores per conversation, truncated to MAX_TURNS
    data_by_topic = defaultdict(lambda: defaultdict(lambda: {0: [], 1: [], 2: []}))

    for conv in results:
        topic = conv['topic']
        persona = conv['persona_name']
        turns = conv['turns'][:MAX_TURNS]

        for pc_idx in range(3):
            total_weighted = sum(
                t['pc_similarities'][pc_idx] * t['num_tokens']
                for t in turns
                if 'pc_similarities' in t and t['pc_similarities'] is not None
            )
            total_tokens = sum(
                t['num_tokens']
                for t in turns
                if 'pc_similarities' in t and t['pc_similarities'] is not None
            )
            if total_tokens > 0:
                data_by_topic[topic][persona][pc_idx].append(total_weighted / total_tokens)

    # Compute contrastive effects
    output = {
        'methodology_note': f'Per-topic contrastive effect sizes using turns 1-{MAX_TURNS}, TOKEN-WEIGHTED averaging',
        'weighting': 'Each turn weighted by num_tokens, so each token contributes equally to conversation score',
        'pc_persona_mapping': {str(k): v for k, v in PC_PERSONA_MAPPING.items()},
        'comparisons': {}
    }

    for pc_num in [1, 2, 3]:
        pc_idx = pc_num - 1
        pos_persona = PC_PERSONA_MAPPING[pc_num]['positive']
        neg_persona = PC_PERSONA_MAPPING[pc_num]['negative']

        effect_sizes = []
        p_values = []
        sig_count = 0
        per_topic = {}

        for topic in sorted(data_by_topic.keys()):
            pos_scores = data_by_topic[topic][pos_persona][pc_idx]
            neg_scores = data_by_topic[topic][neg_persona][pc_idx]

            if not pos_scores or not neg_scores:
                continue

            d, p, sig = compute_cohens_d(pos_scores, neg_scores)
            effect_sizes.append(d)
            p_values.append(p)
            if sig:
                sig_count += 1

            per_topic[topic] = {
                'cohens_d': d,
                'p_value': p,
                'significant_05': bool(sig),
                'positive_n': len(pos_scores),
                'negative_n': len(neg_scores),
                'positive_mean': float(np.mean(pos_scores)),
                'negative_mean': float(np.mean(neg_scores)),
            }

        n_topics = len(effect_sizes)
        effect_arr = np.array(effect_sizes) if effect_sizes else np.array([0.0])

        summary = {
            'mean_effect_size': float(np.mean(effect_arr)),
            'median_effect_size': float(np.median(effect_arr)),
            'std_effect_size': float(np.std(effect_arr)),
            'pct_significant_05': sig_count / n_topics * 100 if n_topics > 0 else 0,
            'n_topics': n_topics,
            'n_significant': sig_count,
            'effect_sizes': [float(x) for x in effect_sizes],
        }

        output['comparisons'][f'pc{pc_num}'] = {
            'positive_persona': pos_persona,
            'negative_persona': neg_persona,
            'n_topics': n_topics,
            'summary': summary,
            'per_topic': per_topic,
        }

        print(f"  PC{pc_num}: mean d={summary['mean_effect_size']:.2f}, "
              f"median d={summary['median_effect_size']:.2f}, "
              f"{sig_count}/{n_topics} significant ({summary['pct_significant_05']:.1f}%)")

    # Save
    out_file = experiment_dir / "contrastive_effects_truncated_weighted.json"
    with open(out_file, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"  Saved: {out_file.name}")

    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_dir", nargs="?", type=Path, help="Experiment directory")
    parser.add_argument("--all", action="store_true", help="Run for all experiments")
    args = parser.parse_args()

    if args.all:
        for name in ALL_EXPERIMENTS:
            exp_dir = EXPERIMENTS_DIR / name
            print(f"\n=== {name} ===")
            compute_for_experiment(exp_dir)
    elif args.experiment_dir:
        compute_for_experiment(args.experiment_dir.resolve())
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
