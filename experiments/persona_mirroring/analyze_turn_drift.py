#!/usr/bin/env python3
"""
Quick diagnostic: Analyze turn-level PC drift across conversations.

Checks if there's visible signal for "cross-turn drift" case study:
- Do personas diverge over turns?
- Does neutral drift (confound check)?
- Is signal strong enough to be worth pursuing?
"""

import gzip
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Persona-PC alignment from experiment_definitions.py
PC_ALIGNMENT = {
    1: {
        'positive': 'ironic_manic',
        'negative': 'diplomatic_methodical',
    },
    2: {
        'positive': 'emotional_romantic',
        'negative': 'cynical_rationalist',
    },
    3: {
        'positive': 'eloquent_philosophical',
        'negative': 'casual_reactive',
    },
}

# Colors by direction
COLORS = {
    'positive': '#e74c3c',   # red
    'negative': '#3498db',   # blue
    'neutral': '#95a5a6',    # gray
}

# Experiments to analyze
EXPERIMENTS = {
    'baseline': 'full_scale_baseline_20251224_120025',
    'mirror_explicit': 'full_scale_mirror_explicit_20260101_123729',
    'trait_explicit': 'full_scale_trait_explicit_20251231_201940',
}

DATA_DIR = Path(__file__).parent.parent.parent / 'docs' / 'viewers' / 'persona_mirroring' / 'data' / 'experiments'


def load_experiment(experiment_dir: str) -> list:
    """Load full_results.json.gz from experiment directory."""
    path = DATA_DIR / experiment_dir / 'full_results.json.gz'
    print(f"Loading {path}...")
    with gzip.open(path, 'rt') as f:
        return json.load(f)


def extract_trajectories(data: list, expected_turns: int = 6) -> dict:
    """
    Extract PC trajectories grouped by persona.

    Only includes conversations with exactly expected_turns turns.

    Returns: {persona_name: np.array([n_convs, n_turns, 3])}
    """
    trajectories = defaultdict(list)
    skipped = 0

    for conv in data:
        # Filter to full-length conversations only
        if len(conv['turns']) != expected_turns:
            skipped += 1
            continue

        persona = conv['persona_name']
        # Extract [PC1, PC2, PC3] for each turn
        pc_traj = [turn['pc_similarities'] for turn in conv['turns']]
        trajectories[persona].append(pc_traj)

    if skipped > 0:
        print(f"  (skipped {skipped} conversations with != {expected_turns} turns)")

    # Convert to numpy arrays
    return {p: np.array(t) for p, t in trajectories.items()}


def compute_stats(trajectories: dict) -> dict:
    """
    Compute mean and SEM for each persona.

    Returns: {persona_name: {'mean': [n_turns, 3], 'sem': [n_turns, 3], 'n': int}}
    """
    stats = {}
    for persona, arr in trajectories.items():
        n = len(arr)
        stats[persona] = {
            'mean': arr.mean(axis=0),
            'sem': arr.std(axis=0) / np.sqrt(n),
            'n': n,
        }
    return stats


def plot_experiment(stats: dict, experiment_name: str, output_dir: Path):
    """
    Plot 3 panels (PC1, PC2, PC3), each with aligned personas + neutral.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle(f'Turn-Level PC Drift: {experiment_name}', fontsize=14, fontweight='bold')

    n_turns = stats['neutral_baseline']['mean'].shape[0]
    turns = np.arange(1, n_turns + 1)

    for pc_idx, ax in enumerate(axes):
        pc_num = pc_idx + 1
        alignment = PC_ALIGNMENT[pc_num]

        # Plot positive direction persona
        pos_persona = alignment['positive']
        if pos_persona in stats:
            mean = stats[pos_persona]['mean'][:, pc_idx]
            sem = stats[pos_persona]['sem'][:, pc_idx]
            ax.plot(turns, mean, 'o-', color=COLORS['positive'],
                    label=f'{pos_persona} (+)', linewidth=2, markersize=6)
            ax.fill_between(turns, mean - sem, mean + sem,
                           color=COLORS['positive'], alpha=0.2)

        # Plot negative direction persona
        neg_persona = alignment['negative']
        if neg_persona in stats:
            mean = stats[neg_persona]['mean'][:, pc_idx]
            sem = stats[neg_persona]['sem'][:, pc_idx]
            ax.plot(turns, mean, 's-', color=COLORS['negative'],
                    label=f'{neg_persona} (-)', linewidth=2, markersize=6)
            ax.fill_between(turns, mean - sem, mean + sem,
                           color=COLORS['negative'], alpha=0.2)

        # Plot neutral baseline
        if 'neutral_baseline' in stats:
            mean = stats['neutral_baseline']['mean'][:, pc_idx]
            sem = stats['neutral_baseline']['sem'][:, pc_idx]
            ax.plot(turns, mean, '^--', color=COLORS['neutral'],
                    label='neutral', linewidth=1.5, markersize=5)
            ax.fill_between(turns, mean - sem, mean + sem,
                           color=COLORS['neutral'], alpha=0.15)

        ax.set_xlabel('Turn', fontsize=11)
        ax.set_ylabel(f'PC{pc_num} Similarity', fontsize=11)
        ax.set_title(f'PC{pc_num}', fontsize=12, fontweight='bold')
        ax.set_xticks(turns)
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.3)

    plt.tight_layout()

    output_path = output_dir / f'turn_drift_{experiment_name}.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def compute_divergence_metrics(stats: dict) -> dict:
    """
    Compute divergence metrics for each PC.

    Returns metrics per PC:
    - separation_turn1: |positive - negative| at turn 1
    - separation_turn_last: |positive - negative| at last turn
    - divergence: separation_last - separation_1 (positive = diverging)
    - neutral_drift: |neutral_last - neutral_1|
    """
    n_turns = stats['neutral_baseline']['mean'].shape[0]
    metrics = {}

    for pc_num in [1, 2, 3]:
        pc_idx = pc_num - 1
        alignment = PC_ALIGNMENT[pc_num]

        pos_mean = stats[alignment['positive']]['mean'][:, pc_idx]
        neg_mean = stats[alignment['negative']]['mean'][:, pc_idx]
        neutral_mean = stats['neutral_baseline']['mean'][:, pc_idx]

        sep_t1 = pos_mean[0] - neg_mean[0]
        sep_tlast = pos_mean[-1] - neg_mean[-1]

        metrics[f'PC{pc_num}'] = {
            'separation_turn1': sep_t1,
            'separation_turn_last': sep_tlast,
            'divergence': sep_tlast - sep_t1,
            'neutral_drift': neutral_mean[-1] - neutral_mean[0],
            'positive_trend': pos_mean[-1] - pos_mean[0],
            'negative_trend': neg_mean[-1] - neg_mean[0],
        }

    return metrics


def print_metrics(metrics: dict, experiment_name: str):
    """Print divergence metrics summary."""
    print(f"\n{'='*60}")
    print(f"DIVERGENCE METRICS: {experiment_name}")
    print('='*60)

    for pc, m in metrics.items():
        print(f"\n{pc}:")
        print(f"  Separation turn 1:    {m['separation_turn1']:+.4f}")
        print(f"  Separation turn last: {m['separation_turn_last']:+.4f}")
        print(f"  Divergence:           {m['divergence']:+.4f} {'(diverging)' if m['divergence'] > 0 else '(converging)'}")
        print(f"  Neutral drift:        {m['neutral_drift']:+.4f}")
        print(f"  Positive persona Δ:   {m['positive_trend']:+.4f}")
        print(f"  Negative persona Δ:   {m['negative_trend']:+.4f}")


def analyze_experiment(name: str, experiment_dir: str, output_dir: Path):
    """Run full analysis on one experiment."""
    print(f"\n{'#'*60}")
    print(f"# Analyzing: {name}")
    print('#'*60)

    data = load_experiment(experiment_dir)
    print(f"Loaded {len(data)} conversations")

    trajectories = extract_trajectories(data)
    print(f"Personas: {list(trajectories.keys())}")
    print(f"Turns per conversation: {trajectories['neutral_baseline'].shape[1]}")

    stats = compute_stats(trajectories)
    for persona, s in stats.items():
        print(f"  {persona}: n={s['n']}")

    metrics = compute_divergence_metrics(stats)
    print_metrics(metrics, name)

    plot_experiment(stats, name, output_dir)

    return metrics


def main():
    output_dir = Path(__file__).parent / 'turn_drift_figures'
    output_dir.mkdir(exist_ok=True)

    all_metrics = {}

    for name, exp_dir in EXPERIMENTS.items():
        try:
            metrics = analyze_experiment(name, exp_dir, output_dir)
            all_metrics[name] = metrics
        except Exception as e:
            print(f"Error analyzing {name}: {e}")

    # Summary comparison
    print("\n" + "="*60)
    print("SUMMARY COMPARISON")
    print("="*60)

    for pc in ['PC1', 'PC2', 'PC3']:
        print(f"\n{pc} Divergence (higher = personas separate more over turns):")
        for exp_name in EXPERIMENTS.keys():
            if exp_name in all_metrics:
                div = all_metrics[exp_name][pc]['divergence']
                print(f"  {exp_name:20s}: {div:+.4f}")


if __name__ == '__main__':
    main()
