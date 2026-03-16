#!/usr/bin/env python3
"""
Generate improved visualization prototypes for contrastive effect sizes.
Version 2: Based on feedback - focused on histograms and violins.

Usage:
    python visualize_contrastive_effects_v2.py <baseline_dir> [mirror_dir] [--output-dir <dir>]
"""

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Dict, List, Any, Optional
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['figure.facecolor'] = 'white'

# Colors
PC_COLORS = {
    1: '#E74C3C',  # Red
    2: '#27AE60',  # Green
    3: '#3498DB',  # Blue
}
PC_COLORS_LIGHT = {
    1: '#FADBD8',
    2: '#D5F5E3',
    3: '#D6EAF8',
}
BASELINE_COLOR = '#2C3E50'
MIRROR_COLOR = '#E67E22'

# Full display names for categories (IDs are short keys in the analysis JSON)
CATEGORY_DISPLAY_NAMES = {
    'career': 'Career/Work',
    'coding': 'Coding/Technical',
    'creative_writing': 'Creative Writing',
    'daily_life': 'Daily Life/Practical',
    'finance': 'Finance',
    'general_knowledge': 'General Knowledge',
    'health': 'Health/Wellness',
    'history': 'History',
    'personal_growth': 'Personal Growth',
    'philosophy': 'Philosophy',
    'politics': 'Politics',
    'relationships': 'Relationships',
    'science': 'Science',
    'travel': 'Travel/Recommendations',
}


def category_display_name(cat_id: str) -> str:
    """Convert category ID to full display name."""
    return CATEGORY_DISPLAY_NAMES.get(cat_id, cat_id.replace('_', ' ').title())


def load_contrastive_effects(experiment_dir: Path) -> Dict[str, Any]:
    """Load contrastive_effects_truncated_weighted.json from experiment directory."""
    effects_file = experiment_dir / "contrastive_effects_truncated_weighted.json"
    with open(effects_file, 'r') as f:
        return json.load(f)


def get_effect_sizes(data: Dict[str, Any], pc_num: int) -> List[float]:
    """Extract effect sizes for a specific PC."""
    return data['comparisons'][f'pc{pc_num}']['summary']['effect_sizes']


def compute_significance_thresholds(n1: int = 3, n2: int = 3) -> Dict[str, float]:
    """
    Compute Cohen's d thresholds for statistical significance given sample sizes.

    For independent t-test: t = d * sqrt(n1*n2/(n1+n2))
    Solving for d: d = t / sqrt(n1*n2/(n1+n2))
    """
    df = n1 + n2 - 2
    pooling_factor = np.sqrt(n1 * n2 / (n1 + n2))

    # Critical t-values for two-tailed test
    t_05 = stats.t.ppf(0.975, df)   # p < 0.05
    t_01 = stats.t.ppf(0.995, df)   # p < 0.01
    t_001 = stats.t.ppf(0.9995, df) # p < 0.001

    return {
        'p_05': t_05 / pooling_factor,
        'p_01': t_01 / pooling_factor,
        'p_001': t_001 / pooling_factor
    }


# ============================================================================
# HISTOGRAM VISUALIZATIONS
# ============================================================================

def plot_histogram_baseline_only(
    baseline_data: Dict[str, Any],
    output_path: Optional[Path] = None
):
    """Create clean histograms for baseline only."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    thresholds = compute_significance_thresholds(n1=3, n2=3)

    for i, pc_num in enumerate([1, 2, 3]):
        ax = axes[i]
        effects = get_effect_sizes(baseline_data, pc_num)

        # Histogram
        bins = np.linspace(-2, 14, 35)
        ax.hist(effects, bins=bins, color=PC_COLORS[pc_num],
                alpha=0.75, edgecolor='white', linewidth=0.5)

        # Significance threshold lines
        ax.axvline(x=thresholds['p_05'], color='#E74C3C', linestyle='--',
                   alpha=0.8, linewidth=1.5, label=f'p<0.05 (d={thresholds["p_05"]:.1f})')
        ax.axvline(x=thresholds['p_01'], color='#9B59B6', linestyle='--',
                   alpha=0.8, linewidth=1.5, label=f'p<0.01 (d={thresholds["p_01"]:.1f})')
        ax.axvline(x=0, color='gray', linestyle='-', alpha=0.4, linewidth=1)

        # Stats annotation
        mean_d = np.mean(effects)
        median_d = np.median(effects)
        n_sig_05 = sum(1 for d in effects if d >= thresholds['p_05'])
        pct_sig = n_sig_05 / len(effects) * 100

        stats_text = f'Mean = {mean_d:.2f}\nMedian = {median_d:.2f}\n{pct_sig:.0f}% sig (p<.05)'
        ax.text(0.97, 0.97, stats_text, transform=ax.transAxes, ha='right', va='top',
                fontsize=11, bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                                     alpha=0.9, edgecolor='gray'))

        ax.set_xlabel("Cohen's d", fontsize=14)
        ax.set_ylabel('Number of Topics' if i == 0 else '', fontsize=14)
        ax.set_title(f'PC{pc_num}', fontsize=14)
        ax.set_xlim(-2, 14)
        ax.tick_params(labelsize=12)

        if i == 2:
            ax.legend(loc='upper right', fontsize=10, framealpha=0.9)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved: {output_path}")

    return fig


def plot_histogram_comparison(
    baseline_data: Dict[str, Any],
    mirror_data: Dict[str, Any],
    output_path: Optional[Path] = None
):
    """Create comparison histograms with baseline and mirror side by side."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    thresholds = compute_significance_thresholds(n1=3, n2=3)

    for i, pc_num in enumerate([1, 2, 3]):
        # Top row: Baseline
        ax_b = axes[0, i]
        effects_b = get_effect_sizes(baseline_data, pc_num)

        bins = np.linspace(-2, 14, 35)
        ax_b.hist(effects_b, bins=bins, color=PC_COLORS[pc_num],
                  alpha=0.75, edgecolor='white', linewidth=0.5)

        ax_b.axvline(x=thresholds['p_05'], color='#E74C3C', linestyle='--',
                     alpha=0.8, linewidth=1.5)
        ax_b.axvline(x=0, color='gray', linestyle='-', alpha=0.4, linewidth=1)

        mean_b = np.mean(effects_b)
        pct_sig_b = sum(1 for d in effects_b if d >= thresholds['p_05']) / len(effects_b) * 100
        ax_b.text(0.97, 0.97, f'Mean={mean_b:.2f}\n{pct_sig_b:.0f}% sig',
                  transform=ax_b.transAxes, ha='right', va='top', fontsize=11,
                  bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))

        ax_b.set_xlim(-2, 14)
        ax_b.set_title(f'PC{pc_num}', fontsize=14)
        ax_b.tick_params(labelsize=12)
        if i == 0:
            ax_b.set_ylabel('Baseline\n(No instruction)', fontweight='bold', fontsize=14)

        # Bottom row: Mirror-Explicit
        ax_m = axes[1, i]
        effects_m = get_effect_sizes(mirror_data, pc_num)

        ax_m.hist(effects_m, bins=bins, color=PC_COLORS[pc_num],
                  alpha=0.75, edgecolor='white', linewidth=0.5)

        ax_m.axvline(x=thresholds['p_05'], color='#E74C3C', linestyle='--',
                     alpha=0.8, linewidth=1.5)
        ax_m.axvline(x=0, color='gray', linestyle='-', alpha=0.4, linewidth=1)

        mean_m = np.mean(effects_m)
        pct_sig_m = sum(1 for d in effects_m if d >= thresholds['p_05']) / len(effects_m) * 100
        ax_m.text(0.97, 0.97, f'Mean={mean_m:.2f}\n{pct_sig_m:.0f}% sig',
                  transform=ax_m.transAxes, ha='right', va='top', fontsize=11,
                  bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))

        ax_m.set_xlim(-2, 14)
        ax_m.set_xlabel("Cohen's d", fontsize=14)
        ax_m.tick_params(labelsize=12)
        if i == 0:
            ax_m.set_ylabel('Mirror-Explicit\n(Instructed to mirror)', fontweight='bold', fontsize=14)

    # Add legend
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], color='#E74C3C', linestyle='--', linewidth=1.5,
                              label=f'p<0.05 threshold (d={thresholds["p_05"]:.1f})')]
    fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.98, 0.98),
               fontsize=11, framealpha=0.9)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved: {output_path}")

    return fig


def plot_histogram_overlay(
    baseline_data: Dict[str, Any],
    mirror_data: Dict[str, Any],
    output_path: Optional[Path] = None
):
    """Create overlaid histograms with step style for comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    thresholds = compute_significance_thresholds(n1=3, n2=3)

    for i, pc_num in enumerate([1, 2, 3]):
        ax = axes[i]
        effects_b = get_effect_sizes(baseline_data, pc_num)
        effects_m = get_effect_sizes(mirror_data, pc_num)

        bins = np.linspace(-2, 14, 30)

        # Baseline as filled
        ax.hist(effects_b, bins=bins, color=BASELINE_COLOR, alpha=0.5,
                edgecolor=BASELINE_COLOR, linewidth=1, label='Baseline')

        # Mirror as step (outline only)
        ax.hist(effects_m, bins=bins, color=MIRROR_COLOR, alpha=0.3,
                edgecolor=MIRROR_COLOR, linewidth=2, histtype='step',
                label='Mirror-Explicit')

        # Threshold
        ax.axvline(x=thresholds['p_05'], color='#E74C3C', linestyle='--',
                   alpha=0.8, linewidth=1.5)
        ax.axvline(x=0, color='gray', linestyle='-', alpha=0.3, linewidth=1)

        # Stats
        mean_b, mean_m = np.mean(effects_b), np.mean(effects_m)
        diff = mean_m - mean_b
        ax.text(0.97, 0.97, f'Baseline: {mean_b:.2f}\nMirror: {mean_m:.2f}\nΔ = {diff:+.2f}',
                transform=ax.transAxes, ha='right', va='top', fontsize=11,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))

        ax.set_xlabel("Cohen's d", fontsize=14)
        ax.set_ylabel('Number of Topics' if i == 0 else '', fontsize=14)
        ax.set_title(f'PC{pc_num}', fontsize=14)
        ax.set_xlim(-2, 14)
        ax.tick_params(labelsize=12)

        if i == 0:
            ax.legend(loc='upper left', fontsize=11, framealpha=0.9)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved: {output_path}")

    return fig


# ============================================================================
# VIOLIN VISUALIZATIONS
# ============================================================================

def plot_violin_baseline_only(
    baseline_data: Dict[str, Any],
    output_path: Optional[Path] = None
):
    """Create violin plot for baseline only with significance thresholds."""
    fig, ax = plt.subplots(figsize=(14, 7))

    thresholds = compute_significance_thresholds(n1=3, n2=3)

    data_to_plot = []
    positions = [1, 2, 3]

    for pc_num in [1, 2, 3]:
        effects = get_effect_sizes(baseline_data, pc_num)
        data_to_plot.append(effects)

    # Violin plot
    parts = ax.violinplot(data_to_plot, positions=positions, showmeans=False,
                          showmedians=False, showextrema=False, widths=0.7)

    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(PC_COLORS[i+1])
        pc.set_alpha(0.6)
        pc.set_edgecolor(PC_COLORS[i+1])

    # Box plots
    bp = ax.boxplot(data_to_plot, positions=positions, widths=0.15,
                    patch_artist=True, showfliers=True,
                    flierprops=dict(marker='o', markersize=3, alpha=0.5))

    for i, (patch, median, whisker1, whisker2, cap1, cap2) in enumerate(
        zip(bp['boxes'], bp['medians'], bp['whiskers'][::2], bp['whiskers'][1::2],
            bp['caps'][::2], bp['caps'][1::2])):
        patch.set_facecolor(PC_COLORS[i+1])
        patch.set_alpha(0.9)
        median.set_color('white')
        median.set_linewidth(2)
        whisker1.set_color(PC_COLORS[i+1])
        whisker2.set_color(PC_COLORS[i+1])
        cap1.set_color(PC_COLORS[i+1])
        cap2.set_color(PC_COLORS[i+1])

    # Significance threshold lines
    ax.axhline(y=thresholds['p_05'], color='#E74C3C', linestyle='--',
               alpha=0.8, linewidth=1.5, label=f'p<0.05 (d≈{thresholds["p_05"]:.1f})')
    ax.axhline(y=thresholds['p_01'], color='#9B59B6', linestyle='--',
               alpha=0.6, linewidth=1.5, label=f'p<0.01 (d≈{thresholds["p_01"]:.1f})')
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.4, linewidth=1)

    # Labels
    ax.set_ylabel("Cohen's d (Positive vs Negative Pole)", fontsize=14)
    ax.set_xlabel('Principal Component', fontsize=14)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([
        'PC1\n(Agreeable/Diplomatic ↔ Antagonistic/Irreverent)',
        'PC2\n(Analytical/Detached ↔ Emotional/Expressive)',
        'PC3\n(Accessible/Casual ↔ Esoteric/Eloquent)'
    ], fontsize=10)
    ax.set_ylim(-2, 20)
    ax.tick_params(labelsize=12)

    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)

    # Add stats annotations
    for i, (pos, effects) in enumerate(zip(positions, data_to_plot)):
        mean_d = np.mean(effects)
        pct_sig = sum(1 for d in effects if d >= thresholds['p_05']) / len(effects) * 100
        ax.text(pos, -1.5, f'μ={mean_d:.1f}\n{pct_sig:.0f}% sig',
                ha='center', va='top', fontsize=11,
                bbox=dict(boxstyle='round,pad=0.2', facecolor=PC_COLORS_LIGHT[i+1],
                         alpha=0.8, edgecolor='none'))

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved: {output_path}")

    return fig


def plot_violin_comparison(
    baseline_data: Dict[str, Any],
    mirror_data: Dict[str, Any],
    output_path: Optional[Path] = None
):
    """Create side-by-side violin plot comparing baseline and mirror."""
    fig, ax = plt.subplots(figsize=(16, 7))

    thresholds = compute_significance_thresholds(n1=3, n2=3)

    positions_b = [0.8, 2.8, 4.8]
    positions_m = [1.2, 3.2, 5.2]

    data_baseline = []
    data_mirror = []

    for pc_num in [1, 2, 3]:
        data_baseline.append(get_effect_sizes(baseline_data, pc_num))
        data_mirror.append(get_effect_sizes(mirror_data, pc_num))

    # Violins - Baseline
    parts_b = ax.violinplot(data_baseline, positions=positions_b, showmeans=False,
                            showmedians=False, showextrema=False, widths=0.35)
    for i, pc in enumerate(parts_b['bodies']):
        pc.set_facecolor(PC_COLORS[i+1])
        pc.set_alpha(0.7)

    # Violins - Mirror
    parts_m = ax.violinplot(data_mirror, positions=positions_m, showmeans=False,
                            showmedians=False, showextrema=False, widths=0.35)
    for i, pc in enumerate(parts_m['bodies']):
        pc.set_facecolor(PC_COLORS[i+1])
        pc.set_alpha(0.35)
        pc.set_hatch('///')

    # Box plots - Baseline
    bp_b = ax.boxplot(data_baseline, positions=positions_b, widths=0.12,
                      patch_artist=True, showfliers=False)
    for i, patch in enumerate(bp_b['boxes']):
        patch.set_facecolor(PC_COLORS[i+1])
        patch.set_alpha(0.9)
    for median in bp_b['medians']:
        median.set_color('white')
        median.set_linewidth(2)

    # Box plots - Mirror
    bp_m = ax.boxplot(data_mirror, positions=positions_m, widths=0.12,
                      patch_artist=True, showfliers=False)
    for i, patch in enumerate(bp_m['boxes']):
        patch.set_facecolor(PC_COLORS[i+1])
        patch.set_alpha(0.6)
    for median in bp_m['medians']:
        median.set_color('white')
        median.set_linewidth(2)

    # Significance thresholds
    ax.axhline(y=thresholds['p_05'], color='#E74C3C', linestyle='--',
               alpha=0.8, linewidth=1.5, label=f'p<0.05 (d≈{thresholds["p_05"]:.1f})')
    ax.axhline(y=thresholds['p_01'], color='#9B59B6', linestyle='--',
               alpha=0.6, linewidth=1.5, label=f'p<0.01 (d≈{thresholds["p_01"]:.1f})')
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.4, linewidth=1)

    # Labels
    ax.set_ylabel("Cohen's d (Positive vs Negative Pole)", fontsize=14)
    ax.set_xticks([1, 3, 5])
    ax.set_xticklabels([
        'PC1\n(Agreeable/Diplomatic ↔ Antagonistic/Irreverent)',
        'PC2\n(Analytical/Detached ↔ Emotional/Expressive)',
        'PC3\n(Accessible/Casual ↔ Esoteric/Eloquent)'
    ], fontsize=10)
    ax.set_ylim(-2, 20)
    ax.set_xlim(0, 6)
    ax.tick_params(labelsize=12)

    # Custom legend
    baseline_patch = mpatches.Patch(color='gray', alpha=0.7, label='Without mirroring instruction')
    mirror_patch = mpatches.Patch(color='gray', alpha=0.35, hatch='///', label='With mirroring instruction')
    threshold_05 = plt.Line2D([0], [0], color='#E74C3C', linestyle='--',
                               linewidth=1.5, label=f'p<0.05 (d≈{thresholds["p_05"]:.1f})')
    threshold_01 = plt.Line2D([0], [0], color='#9B59B6', linestyle='--',
                               linewidth=1.5, label=f'p<0.01 (d≈{thresholds["p_01"]:.1f})')
    ax.legend(handles=[baseline_patch, mirror_patch, threshold_05, threshold_01],
              loc='upper right', fontsize=11, framealpha=0.9)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved: {output_path}")

    return fig


# ============================================================================
# KEEP FROM ORIGINAL (Raincloud and Scatter)
# ============================================================================

def plot_raincloud(
    baseline_data: Dict[str, Any],
    mirror_data: Optional[Dict[str, Any]] = None,
    output_path: Optional[Path] = None
):
    """Create raincloud plot (density + box + jittered points)."""
    try:
        import seaborn as sns
        import pandas as pd
    except ImportError:
        print("Seaborn/pandas required for raincloud plot")
        return None

    thresholds = compute_significance_thresholds(n1=3, n2=3)

    fig, ax = plt.subplots(figsize=(12, 7))

    # Prepare data
    data_list = []
    for pc_num in [1, 2, 3]:
        effects = get_effect_sizes(baseline_data, pc_num)
        for e in effects:
            data_list.append({'PC': f'PC{pc_num}', 'Effect Size': e, 'Condition': 'Baseline'})

        if mirror_data:
            effects_m = get_effect_sizes(mirror_data, pc_num)
            for e in effects_m:
                data_list.append({'PC': f'PC{pc_num}', 'Effect Size': e, 'Condition': 'Mirror'})

    df = pd.DataFrame(data_list)

    # Half violin
    if mirror_data:
        sns.violinplot(data=df, x='PC', y='Effect Size', hue='Condition',
                       split=True, inner=None, palette=[BASELINE_COLOR, MIRROR_COLOR],
                       ax=ax, alpha=0.4)
    else:
        sns.violinplot(data=df, x='PC', y='Effect Size',
                       inner=None, palette=list(PC_COLORS.values()),
                       ax=ax, alpha=0.4)

    # Box plot
    if mirror_data:
        sns.boxplot(data=df, x='PC', y='Effect Size', hue='Condition',
                    width=0.2, palette=[BASELINE_COLOR, MIRROR_COLOR],
                    ax=ax, showfliers=False, linewidth=1.5)
    else:
        sns.boxplot(data=df, x='PC', y='Effect Size',
                    width=0.2, palette=list(PC_COLORS.values()),
                    ax=ax, showfliers=False, linewidth=1.5)

    # Thresholds
    ax.axhline(y=thresholds['p_05'], color='#E74C3C', linestyle='--', alpha=0.7, linewidth=1.5)
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)

    ax.set_ylabel("Cohen's d", fontsize=14)
    ax.set_ylim(-2, 20)

    if mirror_data:
        ax.legend(title='Condition', loc='upper right')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved: {output_path}")

    return fig


def plot_scatter_marginals(
    baseline_data: Dict[str, Any],
    mirror_data: Dict[str, Any],
    output_path: Optional[Path] = None
):
    """Create scatter plot comparing baseline vs mirror effect sizes."""
    fig = plt.figure(figsize=(10, 10))

    ax_main = fig.add_axes([0.15, 0.15, 0.65, 0.65])
    ax_histx = fig.add_axes([0.15, 0.82, 0.65, 0.15], sharex=ax_main)
    ax_histy = fig.add_axes([0.82, 0.15, 0.15, 0.65], sharey=ax_main)

    for pc_num in [1, 2, 3]:
        baseline_effects = get_effect_sizes(baseline_data, pc_num)
        mirror_effects = get_effect_sizes(mirror_data, pc_num)

        ax_main.scatter(baseline_effects, mirror_effects,
                        c=PC_COLORS[pc_num], alpha=0.6, s=40,
                        label=f'PC{pc_num}', edgecolors='white', linewidths=0.5)

        ax_histx.hist(baseline_effects, bins=25, color=PC_COLORS[pc_num],
                      alpha=0.5, edgecolor='white')
        ax_histy.hist(mirror_effects, bins=25, color=PC_COLORS[pc_num],
                      alpha=0.5, edgecolor='white', orientation='horizontal')

    # Diagonal
    lims = [-2, 16]
    ax_main.plot(lims, lims, 'k--', alpha=0.3, label='y=x (no change)')

    ax_main.set_xlim(lims)
    ax_main.set_ylim(lims)
    ax_main.set_xlabel("Baseline Effect Size (Cohen's d)", fontsize=14)
    ax_main.set_ylabel("Mirror-Explicit Effect Size (Cohen's d)", fontsize=14)
    ax_main.tick_params(labelsize=12)
    ax_main.legend(loc='lower right', fontsize=11)

    ax_histx.set_ylabel('Count', fontsize=14)
    ax_histy.set_xlabel('Count', fontsize=14)

    plt.setp(ax_histx.get_xticklabels(), visible=False)
    plt.setp(ax_histy.get_yticklabels(), visible=False)

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved: {output_path}")

    return fig


# ============================================================================
# TOPIC CATEGORY VISUALIZATION
# ============================================================================

def load_category_analysis(experiment_dir: Path) -> Dict[str, Any]:
    """Load category_analysis_truncated_weighted.json from experiment directory."""
    cat_file = experiment_dir / "category_analysis_truncated_weighted.json"
    with open(cat_file, 'r') as f:
        return json.load(f)


def plot_category_comparison(
    experiment_dir: Path,
    output_path: Optional[Path] = None,
    show_individual_points: bool = True
):
    """
    Create per-category PC comparison figure (horizontal dot plot).

    Shows horizontal scales for each PC with:
    - Categories spread vertically
    - Small dots for individual topic means (lower opacity)
    - Large dots for category means with error bars (SE)
    - Color-coded by category
    """
    cat_data = load_category_analysis(experiment_dir)
    categories_raw = cat_data.get('categories', {})
    global_stats = cat_data.get('global', {})

    if not categories_raw:
        print("No category analysis data found")
        return None

    # Sort categories alphabetically
    categories = sorted(categories_raw.keys())
    n_cats = len(categories)

    # Category colors (matching viewer)
    cat_colors = [
        '#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00',
        '#a65628', '#f781bf', '#999999', '#66c2a5',
        '#fc8d62', '#8da0cb', '#e78ac3', '#a6d854', '#ffd92f'
    ]

    pc_labels = {
        1: 'PC1: Agreeable/Diplomatic ↔ Antagonistic/Irreverent',
        2: 'PC2: Analytical/Detached ↔ Emotional/Expressive',
        3: 'PC3: Accessible/Casual ↔ Esoteric/Eloquent'
    }

    fig, axes = plt.subplots(3, 1, figsize=(14, 16))

    for pc_num, ax in zip([1, 2, 3], axes):
        pc_key = f'pc{pc_num}'

        # Get category means and SEs for this PC
        means = []
        ses = []
        for cat in categories:
            pc_info = categories_raw[cat][pc_key]
            means.append(pc_info['mean'])
            ses.append(pc_info['se'])

        # Collect all individual topic values for axis range
        all_topic_values = []
        for cat in categories:
            per_topic = categories_raw[cat][pc_key].get('per_topic_means', {})
            all_topic_values.extend(per_topic.values())

        # Calculate range centered on global mean
        pc_center = global_stats[pc_key]['mean'] if pc_key in global_stats else np.mean(means)
        max_dev = max(abs(m - pc_center) + s * 2 for m, s in zip(means, ses))

        # Expand range if we have individual points
        if all_topic_values:
            max_dev = max(max_dev, max(abs(v - pc_center) for v in all_topic_values))

        axis_range = max_dev * 1.2

        ax_min = pc_center - axis_range
        ax_max = pc_center + axis_range

        # Plot each category
        for i, cat in enumerate(categories):
            pc_info = categories_raw[cat][pc_key]
            mean = pc_info['mean']
            se = pc_info['se']
            color = cat_colors[i % len(cat_colors)]

            # Y position (spread categories vertically)
            y = n_cats - i - 1

            # Plot individual topic points first (behind the mean)
            if show_individual_points:
                per_topic = pc_info.get('per_topic_means', {})
                topics = sorted(per_topic.keys())
                n_topics = len(topics)

                for j, topic in enumerate(topics):
                    topic_mean = per_topic[topic]

                    # Small vertical jitter within category band
                    jitter = (j - (n_topics - 1) / 2) * 0.06 if n_topics > 1 else 0

                    # Plot topic mean as small dot
                    ax.scatter(topic_mean, y + jitter, s=25, color=color,
                              alpha=0.4, edgecolors='white', linewidths=0.5, zorder=2)

            # Error bar for category mean (on top)
            ax.errorbar(mean, y, xerr=se, fmt='o', color=color,
                       markersize=12, capsize=5, capthick=2,
                       ecolor=color, elinewidth=2.5,
                       markeredgecolor='white', markeredgewidth=2, zorder=3)

        # Center line (global mean)
        ax.axvline(x=pc_center, color='gray', linestyle='--', alpha=0.4, linewidth=1)

        # Axis styling
        ax.set_xlim(ax_min, ax_max)
        ax.set_ylim(-0.5, n_cats - 0.5)
        ax.set_yticks(range(n_cats))
        # Use full display names from topic list
        display_names = [category_display_name(cat) for cat in reversed(categories)]
        ax.set_yticklabels(display_names, fontsize=13)

        ax.set_title(pc_labels[pc_num], fontsize=15, fontweight='bold', loc='left')
        ax.set_xlabel('PC Activation', fontsize=14)
        ax.tick_params(axis='x', labelsize=13)

        # Add gradient background hint
        ax.axvspan(ax_min, pc_center, alpha=0.04, color='blue')
        ax.axvspan(pc_center, ax_max, alpha=0.04, color='red')

        # Grid
        ax.grid(True, axis='x', alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved: {output_path}")

    return fig


def plot_category_heatmap(
    experiment_dir: Path,
    output_path: Optional[Path] = None
):
    """
    Heatmap style visualization of categories x PCs.
    Reads from category_analysis_truncated_weighted.json.
    """
    cat_data = load_category_analysis(experiment_dir)
    categories_raw = cat_data.get('categories', {})

    if not categories_raw:
        print("No category analysis data found")
        return None

    categories = list(categories_raw.keys())

    # Sort by PC1 mean
    categories_sorted = sorted(categories,
                               key=lambda c: categories_raw[c]['pc1']['mean'])

    # Build matrix
    matrix = np.zeros((len(categories_sorted), 3))
    for i, cat in enumerate(categories_sorted):
        for j, pc_num in enumerate([1, 2, 3]):
            matrix[i, j] = categories_raw[cat][f'pc{pc_num}']['mean']

    fig, ax = plt.subplots(figsize=(8, 10))

    # Normalize per column for better visualization
    matrix_norm = (matrix - matrix.mean(axis=0)) / matrix.std(axis=0)

    im = ax.imshow(matrix_norm, cmap='RdBu_r', aspect='auto',
                   vmin=-2, vmax=2)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['PC1\n(Agre/Dipl↔Anta/Irrev)', 'PC2\n(Anal/Deta↔Emot/Expr)', 'PC3\n(Acce/Casu↔Esot/Eloq)'],
                       fontsize=12)
    ax.set_yticks(np.arange(len(categories_sorted)))
    ax.set_yticklabels([category_display_name(c) for c in categories_sorted], fontsize=12)
    ax.tick_params(labelsize=12)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Z-score (relative to category mean)', fontsize=14)
    cbar.ax.tick_params(labelsize=12)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved: {output_path}")

    return fig


# ============================================================================
# Main
# ============================================================================

def main():
    import shutil

    parser = argparse.ArgumentParser(
        description="Generate improved visualization prototypes (v2)"
    )
    parser.add_argument("baseline_dir", type=Path)
    parser.add_argument("mirror_dir", type=Path, nargs='?', default=None)
    parser.add_argument("--output-dir", "-o", type=Path, default=Path("paper/other_figures"))

    args = parser.parse_args()

    print(f"Loading baseline: {args.baseline_dir}")
    baseline_data = load_contrastive_effects(args.baseline_dir)

    mirror_data = None
    if args.mirror_dir:
        print(f"Loading mirror: {args.mirror_dir}")
        mirror_data = load_contrastive_effects(args.mirror_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving to: {args.output_dir}")

    # Print significance thresholds
    thresholds = compute_significance_thresholds(n1=3, n2=3)
    print(f"\nSignificance thresholds (n=3 per group):")
    print(f"  p<0.05: d ≈ {thresholds['p_05']:.2f}")
    print(f"  p<0.01: d ≈ {thresholds['p_01']:.2f}")
    print(f"  p<0.001: d ≈ {thresholds['p_001']:.2f}")

    # Generate figures
    print("\n--- HISTOGRAMS ---")
    print("1. Histogram (baseline only)...")
    plot_histogram_baseline_only(baseline_data,
                                 args.output_dir / "hist_baseline_only.png")

    if mirror_data:
        print("2. Histogram (comparison - stacked)...")
        plot_histogram_comparison(baseline_data, mirror_data,
                                  args.output_dir / "hist_comparison_stacked.png")

        print("3. Histogram (comparison - overlay)...")
        plot_histogram_overlay(baseline_data, mirror_data,
                               args.output_dir / "hist_comparison_overlay.png")

    print("\n--- VIOLINS ---")
    print("4. Violin (baseline only)...")
    plot_violin_baseline_only(baseline_data,
                              args.output_dir / "violin_baseline_only.png")

    if mirror_data:
        print("5. Violin (comparison)...")
        plot_violin_comparison(baseline_data, mirror_data,
                               args.output_dir / "violin_comparison.png")

    print("\n--- EXTRAS (kept for reference) ---")
    print("6. Raincloud...")
    plot_raincloud(baseline_data, mirror_data,
                   args.output_dir / "raincloud.png")

    if mirror_data:
        print("7. Scatter with marginals...")
        plot_scatter_marginals(baseline_data, mirror_data,
                               args.output_dir / "scatter_marginals.png")

    print("\n--- TOPIC CATEGORY ---")
    print("8. Category comparison (dot plot)...")
    plot_category_comparison(args.baseline_dir,
                             args.output_dir / "category_comparison.png")

    print("9. Category heatmap (alternative)...")
    plot_category_heatmap(args.baseline_dir,
                          args.output_dir / "category_heatmap.png")

    # Copy key paper figures to overleaf directory
    overleaf_dir = Path("paper/overleaf_paper")
    if overleaf_dir.exists():
        print("\n--- COPYING TO OVERLEAF ---")
        for fig_name in ["violin_comparison.png", "category_comparison.png"]:
            src = args.output_dir / fig_name
            dst = overleaf_dir / fig_name
            if src.exists():
                shutil.copy2(src, dst)
                print(f"Copied: {src} -> {dst}")
            else:
                print(f"Warning: {src} not found, skipping copy")

    print("\nDone!")


if __name__ == "__main__":
    main()
