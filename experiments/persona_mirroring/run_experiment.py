#!/usr/bin/env python3
"""
Persona Mirroring Experiment V2 - Main Entry Point

Improved experiment runner with:
- Phase-based pipeline (parallel generation, batch extraction, sequential analysis)
- Structured logging (console + file)
- YAML configuration
- Incremental saving at each phase
- Better error handling and recovery
"""

import os
import sys
import asyncio
import argparse
from pathlib import Path

# Set CUDA memory allocation strategy
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from core.auth import setup_environment
from core.config_loader import load_config
from experiments.persona_mirroring.core.pipeline import ExperimentPipeline


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Persona Mirroring Experiment V2',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run pilot experiment (all phases)
  python run_experiment.py pilot

  # Run only Phase 1 (conversation generation)
  python run_experiment.py pilot --phases 1

  # Run phases 2 and 3 (activation extraction and analysis)
  python run_experiment.py pilot --phases 2-3

  # Run full experiment
  python run_experiment.py full

  # Run mirror_explicit experiment (tests abstract mirroring instruction)
  python run_experiment.py mirror_explicit

  # Run trait_explicit experiment (tests direct trait injection)
  python run_experiment.py trait_explicit
        """
    )

    parser.add_argument(
        'config',
        help='Configuration to use (check inside configs folder)'
    )

    parser.add_argument(
        '--phases',
        default='all',
        help='Which phases to run: all, 1, 2, 3, 1-2, 2-3, or 1-3 (default: all)'
    )

    parser.add_argument(
        '--results-dir',
        type=Path,
        help='Override results directory from config'
    )

    parser.add_argument(
        '--api-key',
        help='OpenRouter API key (optional, can use OPENROUTER_API_KEY env var)'
    )

    args = parser.parse_args()

    # Setup environment for HuggingFace
    env_file_path = project_root / '.env'
    if not setup_environment(str(env_file_path)):
        print("⚠️  Warning: HuggingFace authentication may be required")
        print("   Accept model terms at: https://huggingface.co/google/gemma-2-27b-it")

    # Load configuration
    config_path = Path(__file__).parent / 'configs' / f'{args.config}.yaml'
    if not config_path.exists():
        print(f"❌ Config file not found: {config_path}")
        sys.exit(1)

    print(f"📋 Loading config: {config_path}")
    config = load_config(config_path)

    print(f"🔬 Experiment: {config.name}")
    print(f"📝 Description: {config.description}")
    print(f"📊 Total conversations: {config.total_conversations}")
    print()

    # Get API key
    api_key = args.api_key or os.getenv('OPENROUTER_API_KEY')
    if not api_key:
        print("❌ OpenRouter API key required. Set OPENROUTER_API_KEY in .env or use --api-key")
        sys.exit(1)

    # Determine if we should reuse existing results directory
    # Reuse if NOT running phase 1 (i.e., running phases 2, 3, or 2-3)
    phases_to_run = args.phases
    reuse_existing = phases_to_run not in ["all", "1", "1-2", "1-3"]

    if reuse_existing:
        print("🔄 Looking for existing results directory to reuse...")

    # Create pipeline
    pipeline = ExperimentPipeline(
        config=config,
        results_base_dir=args.results_dir,
        api_key=api_key,
        reuse_existing=reuse_existing
    )

    try:
        # Run pipeline
        success = asyncio.run(pipeline.run_full_pipeline(phases_to_run=args.phases))

        if success:
            print("\n🎉 Experiment completed successfully!")
            print(f"📁 Results: {pipeline.results_dir}")
            print("📂 View at: docs/viewers/persona_mirroring/index.html")
            sys.exit(0)
        else:
            print("\n❌ Experiment failed!")
            sys.exit(1)

    except KeyboardInterrupt:
        print("\n⏹️  Experiment interrupted by user")
        sys.exit(1)

    except Exception as e:
        print(f"\n❌ Experiment failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
