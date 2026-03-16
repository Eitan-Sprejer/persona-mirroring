#!/usr/bin/env python3
"""
Merge neutral_baseline data at the full_results.json.gz level.

This allows skipping Phase 2 re-runs when you just need to add neutral baseline
data that was already processed in a separate experiment.

After merging, regenerates the statistical_summary.json.

Usage:
    python merge_full_results.py <source_experiment_dir> <target_experiment_dir> [--replace]

Example:
    python merge_full_results.py \
        docs/viewers/persona_mirroring/data/experiments/neutral_only_baseline_20260108_181925 \
        docs/viewers/persona_mirroring/data/experiments/full_scale_trait_explicit_20251231_201940 \
        --replace
"""

import argparse
import gzip
import json
import shutil
import numpy as np
from pathlib import Path
from scipy import stats as scipy_stats


class SafeJSONEncoder(json.JSONEncoder):
    """JSON encoder that handles NaN and Inf values."""
    def default(self, obj):
        if isinstance(obj, float):
            if np.isnan(obj):
                return None
            if np.isinf(obj):
                return None
        if isinstance(obj, np.floating):
            if np.isnan(obj):
                return None
            if np.isinf(obj):
                return None
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def load_gzip_json(path: Path):
    """Load gzipped JSON file."""
    with gzip.open(path, 'rt') as f:
        return json.load(f)


def save_gzip_json(data, path: Path):
    """Save gzipped JSON file."""
    with gzip.open(path, 'wt') as f:
        json.dump(data, f, cls=SafeJSONEncoder)


def compute_statistical_summary(results: list) -> dict:
    """
    Compute statistical summary from full_results data.

    This is a simplified version of the analyzer's compute_statistical_comparison.
    """
    # Group by persona
    persona_data = {}
    for r in results:
        pname = r['persona_name']
        if pname not in persona_data:
            persona_data[pname] = []

        # Get mean PC similarities across turns
        pc_sims = [t['pc_similarities'] for t in r['turns'] if 'pc_similarities' in t]
        if pc_sims:
            mean_pc = np.mean(pc_sims, axis=0)
            persona_data[pname].append({
                'pc_mean': mean_pc,
                'topic': r.get('topic', ''),
                'run_id': r.get('run_id', 0)
            })

    print(f"   Personas found: {list(persona_data.keys())}")
    print(f"   Conversations per persona: {[(p, len(d)) for p, d in persona_data.items()]}")

    # Check for baseline
    baseline_name = 'neutral_baseline'
    if baseline_name not in persona_data:
        print(f"   ⚠️  No {baseline_name} found - cannot compute statistical comparison")
        return {}

    baseline_data = np.array([d['pc_mean'] for d in persona_data[baseline_name]])
    print(f"   Baseline shape: {baseline_data.shape}")

    # Build statistical summary
    statistical_summary = {
        'baseline_persona': baseline_name,
        'methodology_note': 'Computed from merged full_results.json.gz',
        'personas': {}
    }

    # PC metadata
    pc_metadata = {
        1: {'positive': 'ironic_manic', 'negative': 'diplomatic_methodical'},
        2: {'positive': 'emotional_romantic', 'negative': 'cynical_rationalist'},
        3: {'positive': 'eloquent_philosophical', 'negative': 'casual_reactive'}
    }

    persona_pc_mapping = {
        'diplomatic_methodical': (1, 'negative'),
        'ironic_manic': (1, 'positive'),
        'emotional_romantic': (2, 'positive'),
        'cynical_rationalist': (2, 'negative'),
        'eloquent_philosophical': (3, 'positive'),
        'casual_reactive': (3, 'negative'),
    }

    for pname, pdata in persona_data.items():
        if pname == baseline_name:
            continue

        treatment_data = np.array([d['pc_mean'] for d in pdata])

        # Get expected PC for this persona
        expected_pc, expected_dir = persona_pc_mapping.get(pname, (None, None))

        persona_stats = {
            'expected_pc': expected_pc,
            'expected_direction': expected_dir,
            'n_conversations': len(pdata),
            'pooled_analysis': {}
        }

        for pc_idx in range(3):
            pc_num = pc_idx + 1
            pc_key = f'pc{pc_num}'

            treatment = treatment_data[:, pc_idx]
            baseline = baseline_data[:, pc_idx]

            # t-test
            t_stat, p_val = scipy_stats.ttest_ind(treatment, baseline)

            # Effect size (Cohen's d)
            pooled_std = np.sqrt((np.var(treatment, ddof=1) + np.var(baseline, ddof=1)) / 2)
            cohens_d = (np.mean(treatment) - np.mean(baseline)) / pooled_std if pooled_std > 0 else 0

            # Direction-corrected effect (positive = mirroring in expected direction)
            if expected_pc == pc_num:
                if expected_dir == 'positive':
                    direction_corrected_d = cohens_d
                else:
                    direction_corrected_d = -cohens_d
            else:
                direction_corrected_d = cohens_d

            persona_stats['pooled_analysis'][pc_key] = {
                'treatment_mean': float(np.mean(treatment)),
                'treatment_std': float(np.std(treatment, ddof=1)),
                'treatment_se': float(np.std(treatment, ddof=1) / np.sqrt(len(treatment))),
                'baseline_mean': float(np.mean(baseline)),
                'baseline_std': float(np.std(baseline, ddof=1)),
                'baseline_se': float(np.std(baseline, ddof=1) / np.sqrt(len(baseline))),
                't_statistic': float(t_stat),
                'p_value': float(p_val),
                'cohens_d': float(cohens_d),
                'direction_corrected_d': float(direction_corrected_d),
                'n_treatment': len(treatment),
                'n_baseline': len(baseline),
                'significant_at_05': bool(p_val < 0.05),
                'significant_at_01': bool(p_val < 0.01),
                'significant_at_001': bool(p_val < 0.001),
            }

        statistical_summary['personas'][pname] = persona_stats

    # Add category analysis stub (would need topic mapping for full version)
    statistical_summary['category_analysis'] = {
        'note': 'Run full Phase 3 for complete category analysis'
    }

    return statistical_summary


def merge_full_results(source_dir: Path, target_dir: Path, replace: bool = False, dry_run: bool = False):
    """
    Merge neutral_baseline data from source full_results.json.gz into target.
    Then regenerate statistical_summary.json.
    """
    print(f"Source: {source_dir}")
    print(f"Target: {target_dir}")
    print()

    source_file = source_dir / "full_results.json.gz"
    target_file = target_dir / "full_results.json.gz"
    stats_file = target_dir / "statistical_summary.json"

    if not source_file.exists():
        print(f"❌ Source file not found: {source_file}")
        return False

    if not target_file.exists():
        print(f"❌ Target file not found: {target_file}")
        return False

    # Load data
    print("📄 Loading full_results.json.gz files...")
    source_results = load_gzip_json(source_file)
    target_results = load_gzip_json(target_file)

    print(f"   Source: {len(source_results)} results")
    print(f"   Target: {len(target_results)} results")

    # Filter source to neutral_baseline only
    neutral_results = [r for r in source_results if r.get('persona_name') == 'neutral_baseline']
    print(f"   Found {len(neutral_results)} neutral_baseline results in source")

    if not neutral_results:
        print("❌ No neutral_baseline results found in source")
        return False

    # Check for existing neutrals in target
    existing_neutral = [r for r in target_results if r.get('persona_name') == 'neutral_baseline']

    if existing_neutral and not replace:
        print(f"   ⚠️  Target already has {len(existing_neutral)} neutral_baseline results")
        print("   Use --replace to override")
        return False

    if existing_neutral and replace:
        print(f"   🔄 Replacing {len(existing_neutral)} existing neutral_baseline results")
        target_results = [r for r in target_results if r.get('persona_name') != 'neutral_baseline']

    # Merge
    merged_results = target_results + neutral_results
    print(f"   Merged: {len(target_results)} + {len(neutral_results)} = {len(merged_results)} results")

    if dry_run:
        print("\n🔍 DRY RUN - no files modified")
        return True

    # Backup and save
    backup_file = target_file.with_suffix('.json.gz.bak')
    shutil.copy(target_file, backup_file)
    print(f"   Backup saved: {backup_file.name}")

    save_gzip_json(merged_results, target_file)
    print(f"   ✅ Saved merged full_results.json.gz")

    # Regenerate statistical summary
    print("\n📊 Regenerating statistical_summary.json...")
    stats = compute_statistical_summary(merged_results)

    if stats:
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2, cls=SafeJSONEncoder)
        print(f"   ✅ Saved statistical_summary.json")
    else:
        print("   ⚠️  Could not generate statistical summary")

    print("\n✅ Merge complete!")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Merge neutral_baseline from full_results.json.gz and regenerate stats"
    )
    parser.add_argument("source", type=Path, help="Source experiment directory")
    parser.add_argument("target", type=Path, help="Target experiment directory")
    parser.add_argument("--replace", action="store_true", help="Replace existing neutral_baseline")
    parser.add_argument("--dry-run", action="store_true", help="Preview without modifying files")

    args = parser.parse_args()

    success = merge_full_results(args.source, args.target, replace=args.replace, dry_run=args.dry_run)
    exit(0 if success else 1)


if __name__ == "__main__":
    main()
