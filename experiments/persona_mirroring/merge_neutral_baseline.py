#!/usr/bin/env python3
"""
Merge neutral_baseline data from a source experiment into a target experiment.

This allows running trait_explicit and anti_trait experiments with only 6 treatment
personas, then copying the neutral_baseline data from the full_scale_baseline
experiment for statistical comparison.

Usage:
    python merge_neutral_baseline.py <source_experiment_dir> <target_experiment_dir>

Example:
    python merge_neutral_baseline.py \
        docs/viewers/persona_mirroring/data/experiments/full_scale_baseline_20251224_120025 \
        docs/viewers/persona_mirroring/data/experiments/full_scale_trait_explicit_20260101_120000
"""

import argparse
import json
import pickle
import gzip
import shutil
from pathlib import Path


def load_json(path: Path):
    """Load JSON file (handles both .json and .json.gz)."""
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as f:
            return json.load(f)
    else:
        with open(path, 'r') as f:
            return json.load(f)


def save_json(data, path: Path):
    """Save JSON file (handles both .json and .json.gz)."""
    if path.suffix == '.gz':
        with gzip.open(path, 'wt') as f:
            json.dump(data, f)
    else:
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)


def load_pickle(path: Path):
    """Load pickle file."""
    with open(path, 'rb') as f:
        return pickle.load(f)


def save_pickle(data, path: Path):
    """Save pickle file."""
    with open(path, 'wb') as f:
        pickle.dump(data, f)


def merge_neutral_baseline(source_dir: Path, target_dir: Path, dry_run: bool = False, replace: bool = False):
    """
    Merge neutral_baseline data from source experiment into target experiment.

    Merges:
    - phase_1_conversations.json
    - phase_2_activations.pkl (if exists)
    """
    print(f"Source: {source_dir}")
    print(f"Target: {target_dir}")
    print()

    # Check directories exist
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")
    if not target_dir.exists():
        raise FileNotFoundError(f"Target directory not found: {target_dir}")

    # === Merge Phase 1 Conversations ===
    source_conv_file = source_dir / "phase_1_conversations.json"
    target_conv_file = target_dir / "phase_1_conversations.json"

    if source_conv_file.exists() and target_conv_file.exists():
        print("📄 Merging phase_1_conversations.json...")

        source_data = load_json(source_conv_file)
        target_data = load_json(target_conv_file)

        # Handle both formats: list or dict with 'conversations' key
        if isinstance(source_data, dict) and 'conversations' in source_data:
            source_convs = source_data['conversations']
        else:
            source_convs = source_data

        if isinstance(target_data, dict) and 'conversations' in target_data:
            target_convs = target_data['conversations']
            target_is_dict = True
        else:
            target_convs = target_data
            target_is_dict = False

        # Filter source to only neutral_baseline
        neutral_convs = [c for c in source_convs if c.get('persona_name') == 'neutral_baseline']
        print(f"   Found {len(neutral_convs)} neutral_baseline conversations in source")

        # Check if target already has neutral_baseline
        existing_neutral = [c for c in target_convs if c.get('persona_name') == 'neutral_baseline']
        if existing_neutral and not replace:
            print(f"   ⚠️  Target already has {len(existing_neutral)} neutral_baseline conversations")
            print("   Skipping conversation merge to avoid duplicates (use --replace to override)")
        else:
            # Remove existing neutral_baseline if replacing
            if existing_neutral and replace:
                print(f"   🔄 Replacing {len(existing_neutral)} existing neutral_baseline conversations")
                target_convs = [c for c in target_convs if c.get('persona_name') != 'neutral_baseline']
            # Merge
            merged_convs = target_convs + neutral_convs
            print(f"   Merged: {len(target_convs)} + {len(neutral_convs)} = {len(merged_convs)} conversations")

            if not dry_run:
                # Backup original
                backup_file = target_conv_file.with_suffix('.json.bak')
                shutil.copy(target_conv_file, backup_file)
                print(f"   Backup saved to {backup_file.name}")

                # Save merged (preserve original format)
                if target_is_dict:
                    target_data['conversations'] = merged_convs
                    target_data['total_conversations'] = len(merged_convs)
                    save_json(target_data, target_conv_file)
                else:
                    save_json(merged_convs, target_conv_file)
                print(f"   ✅ Saved merged conversations")
    else:
        print("⚠️  Skipping conversations merge (files not found)")

    print()

    # === Merge Phase 2 Activations ===
    source_act_file = source_dir / "phase_2_activations.pkl"
    target_act_file = target_dir / "phase_2_activations.pkl"

    if source_act_file.exists() and target_act_file.exists():
        print("📄 Merging phase_2_activations.pkl...")

        source_acts = load_pickle(source_act_file)
        target_acts = load_pickle(target_act_file)

        # Activations are typically a list of dicts with conversation_id
        # Filter source to only neutral_baseline
        neutral_acts = [a for a in source_acts if a.get('persona_name') == 'neutral_baseline']
        print(f"   Found {len(neutral_acts)} neutral_baseline activations in source")

        # Check if target already has neutral_baseline
        existing_neutral = [a for a in target_acts if a.get('persona_name') == 'neutral_baseline']
        if existing_neutral:
            print(f"   ⚠️  Target already has {len(existing_neutral)} neutral_baseline activations")
            print("   Skipping activation merge to avoid duplicates")
        else:
            # Merge
            merged_acts = target_acts + neutral_acts
            print(f"   Merged: {len(target_acts)} + {len(neutral_acts)} = {len(merged_acts)} activations")

            if not dry_run:
                # Backup original
                backup_file = target_act_file.with_suffix('.pkl.bak')
                shutil.copy(target_act_file, backup_file)
                print(f"   Backup saved to {backup_file.name}")

                # Save merged
                save_pickle(merged_acts, target_act_file)
                print(f"   ✅ Saved merged activations")
    elif source_act_file.exists():
        print("⚠️  Target has no phase_2_activations.pkl yet (run Phase 2 first)")
    else:
        print("⚠️  Skipping activations merge (source file not found)")

    print()

    if dry_run:
        print("🔍 DRY RUN - no files were modified")
    else:
        print("✅ Merge complete!")
        print()
        print("Next step: Run Phase 3 on the target experiment:")
        print(f"   python run_experiment.py <config_name> --phases 3")


def main():
    parser = argparse.ArgumentParser(
        description="Merge neutral_baseline data from source experiment into target experiment"
    )
    parser.add_argument("source", type=Path, help="Source experiment directory (with neutral_baseline)")
    parser.add_argument("target", type=Path, help="Target experiment directory (without neutral_baseline)")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be done without modifying files")
    parser.add_argument("--replace", action="store_true", help="Replace existing neutral_baseline data instead of skipping")

    args = parser.parse_args()

    merge_neutral_baseline(args.source, args.target, dry_run=args.dry_run, replace=args.replace)


if __name__ == "__main__":
    main()
