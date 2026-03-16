"""
Experiment Pipeline Orchestrator
Coordinates the three-phase experiment workflow with logging and error handling.
"""

import json
import math
import pickle
import asyncio
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
import sys
import shutil
import re


class SafeJSONEncoder(json.JSONEncoder):
    """JSON encoder that handles NaN and Inf values by converting to null."""
    def default(self, obj):
        try:
            if isinstance(obj, float):
                if math.isnan(obj) or math.isinf(obj):
                    return None
            return super().default(obj)
        except TypeError:
            return str(obj)

    def encode(self, obj):
        return super().encode(self._sanitize(obj))

    def _sanitize(self, obj):
        if isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                return None
        elif isinstance(obj, dict):
            return {k: self._sanitize(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._sanitize(v) for v in obj]
        return obj

# Add parent directories to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from core.config_loader import ExperimentConfig, save_config
from core.experiment_logger import ExperimentLogger
from experiments.persona_mirroring.core.conversation_generator import ConversationGenerator
from experiments.persona_mirroring.core.activation_extractor import ActivationExtractor
from experiments.persona_mirroring.core.analyzer import ResultsAnalyzer


class ExperimentPipeline:
    """
    Orchestrates the three-phase experiment pipeline:

    Phase 1: Conversation Generation (parallel via OpenRouter)
    Phase 2: Activation Extraction (batch via local Gemma)
    Phase 3: Analysis and Metrics (analysis against persona vectors)

    Features:
    - Structured logging (console + file)
    - Incremental saving at each phase
    - Error recovery and checkpoint support
    - Result versioning and reproducibility
    """

    def __init__(
        self,
        config: ExperimentConfig,
        results_base_dir: Optional[Path] = None,
        api_key: Optional[str] = None,
        reuse_existing: bool = False
    ):
        """
        Initialize experiment pipeline.

        Args:
            config: Experiment configuration
            results_base_dir: Base directory for results (uses config.results_dir if None)
            api_key: OpenRouter API key (optional, can use env var)
            reuse_existing: If True, look for existing results directory to reuse
        """
        self.config = config
        self.api_key = api_key

        # Determine results directory
        if results_base_dir is None:
            results_base_dir = Path(config.results_dir)

        # If reuse_existing, try to find the most recent results directory for this config
        self.reused_existing = False
        if reuse_existing:
            existing_dir = self._find_latest_results_dir(results_base_dir, config.name)
            if existing_dir:
                self.results_dir = existing_dir
                self.reused_existing = True
            else:
                # No existing dir found, create new one
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                self.results_dir = results_base_dir / f"{config.name}_{timestamp}"
                self.results_dir.mkdir(parents=True, exist_ok=True)
        else:
            # Create new timestamped directory
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.results_dir = results_base_dir / f"{config.name}_{timestamp}"
            self.results_dir.mkdir(parents=True, exist_ok=True)

        # Initialize logger
        log_file = self.results_dir / "experiment.log"
        self.logger = ExperimentLogger(
            name=config.name,
            log_file=log_file,
            console_level="INFO",
            file_level="DEBUG"
        )

        # Define file paths
        self.config_file = self.results_dir / "config.yaml"
        self.conversations_file = self.results_dir / "phase_1_conversations.json"
        self.activations_file = self.results_dir / "phase_2_activations.pkl"
        self.results_file = self.results_dir / "full_results.json.gz"  # Viewer-compatible format (gzipped)
        self.metrics_file = self.results_dir / "metrics_summary.json"
        self.statistical_file = self.results_dir / "statistical_summary.json"  # Statistical comparison results

        # Initialize phase modules
        self.conversation_generator = None
        self.activation_extractor = None
        self.results_analyzer = None

        self.logger.info(f"Experiment pipeline initialized: {config.name}")
        if self.reused_existing:
            self.logger.info(f"Reusing existing results directory: {self.results_dir}")
        else:
            self.logger.info(f"Created new results directory: {self.results_dir}")

    def _find_latest_results_dir(self, base_dir: Path, config_name: str) -> Optional[Path]:
        """
        Find the most recent results directory for a given config name.

        Args:
            base_dir: Base directory to search in
            config_name: Config name to match (e.g., "pilot", "full")

        Returns:
            Path to most recent results directory, or None if not found
        """
        if not base_dir.exists():
            return None

        # Find all directories matching the pattern {config_name}_*
        pattern = f"{config_name}_*"
        matching_dirs = sorted(base_dir.glob(pattern), reverse=True)

        # Return the most recent one (sorted by name, which includes timestamp)
        for results_dir in matching_dirs:
            if results_dir.is_dir():
                return results_dir

        return None

    def save_config(self):
        """Save configuration to results directory for reproducibility."""
        save_config(self.config, self.config_file)
        self.logger.success(f"Config saved: {self.config_file}")

    async def run_phase_1(self) -> bool:
        """
        Phase 1: Generate conversations in parallel.

        Returns:
            True if successful, False otherwise
        """
        self.logger.section("PHASE 1: CONVERSATION GENERATION")

        try:
            self.conversation_generator = ConversationGenerator(
                config=self.config,
                logger=self.logger,
                api_key=self.api_key
            )

            conversations = await self.conversation_generator.generate_all_conversations(
                output_file=self.conversations_file
            )

            if not conversations:
                self.logger.error("No conversations generated")
                return False

            self.logger.success(
                f"Phase 1 complete: {len(conversations)} conversations generated",
                phase=1,
                conversations=len(conversations)
            )
            return True

        except Exception as e:
            self.logger.error("Phase 1 failed", exc_info=e, phase=1)
            return False

    def run_phase_2(self) -> bool:
        """
        Phase 2: Extract activations from conversations.

        Returns:
            True if successful, False otherwise
        """
        self.logger.section("PHASE 2: ACTIVATION EXTRACTION")

        try:
            # Load conversations from Phase 1
            if not self.conversations_file.exists():
                self.logger.error(f"Conversations file not found: {self.conversations_file}")
                return False

            with open(self.conversations_file, 'r') as f:
                data = json.load(f)
                conversations = data['conversations']

            self.logger.info(f"Loaded {len(conversations)} conversations from Phase 1")

            # Extract activations
            self.activation_extractor = ActivationExtractor(
                config=self.config,
                logger=self.logger
            )

            activations = self.activation_extractor.extract_all_activations(
                conversations=conversations,
                output_file=self.activations_file
            )

            if not activations:
                self.logger.error("No activations extracted")
                return False

            self.logger.success(
                f"Phase 2 complete: {len(activations)} activation results extracted",
                phase=2,
                activations=len(activations)
            )
            return True

        except Exception as e:
            self.logger.error("Phase 2 failed", exc_info=e, phase=2)
            return False

    def run_phase_3(self) -> bool:
        """
        Phase 3: Analyze results and compute metrics.

        Returns:
            True if successful, False otherwise
        """
        self.logger.section("PHASE 3: ANALYSIS AND METRICS")

        try:
            # Load conversations and activations
            if not self.conversations_file.exists():
                self.logger.error(f"Conversations file not found: {self.conversations_file}")
                return False

            if not self.activations_file.exists():
                self.logger.error(f"Activations file not found: {self.activations_file}")
                return False

            with open(self.conversations_file, 'r') as f:
                data = json.load(f)
                conversations = data['conversations']

            with open(self.activations_file, 'rb') as f:
                activations = pickle.load(f)

            self.logger.info(
                f"Loaded {len(conversations)} conversations and {len(activations)} activation results"
            )

            # Analyze results
            self.results_analyzer = ResultsAnalyzer(
                config=self.config,
                logger=self.logger
            )

            analyzed_results = self.results_analyzer.analyze_all_results(
                conversations=conversations,
                activation_results=activations,
                output_file=self.results_file
            )

            if not analyzed_results:
                self.logger.error("No results analyzed")
                return False

            # Compute summary metrics
            summary_metrics = self.results_analyzer.compute_summary_metrics(analyzed_results)

            # Save summary metrics
            with open(self.metrics_file, 'w') as f:
                json.dump(summary_metrics, f, indent=2)

            # Compute statistical comparison (if baseline persona is present)
            # Note: compute_statistical_comparison will use default baseline if None
            from experiments.persona_mirroring.core.analyzer import STATISTICAL_CONSTANTS
            default_baseline = STATISTICAL_CONSTANTS['default_baseline_persona']

            statistical_summary = {}
            if default_baseline in self.config.personas:
                self.logger.section("Statistical Comparison")
                statistical_summary = self.results_analyzer.compute_statistical_comparison(
                    analyzed_results=analyzed_results,
                    baseline_persona_name=None  # Uses default from STATISTICAL_CONSTANTS
                )

                # Compute direction comparison (positive vs negative personas)
                direction_comparison = self.results_analyzer.compute_direction_comparison(
                    analyzed_results=analyzed_results
                )
                statistical_summary['direction_comparison'] = direction_comparison

                # Compute per-category statistics (for C1 topic mapping analysis)
                category_analysis = self.results_analyzer.compute_category_analysis(
                    analyzed_results=analyzed_results
                )
                statistical_summary['category_analysis'] = category_analysis

                # Save statistical summary (using SafeJSONEncoder to handle NaN/Inf)
                with open(self.statistical_file, 'w') as f:
                    json.dump(statistical_summary, f, indent=2, cls=SafeJSONEncoder)

                self.logger.success(f"Statistical comparison saved to {self.statistical_file.name}")

            self.logger.success(
                f"Phase 3 complete: {len(analyzed_results)} results analyzed",
                phase=3,
                results=len(analyzed_results)
            )

            # Print summary
            self._print_summary(summary_metrics, statistical_summary)

            return True

        except Exception as e:
            self.logger.error("Phase 3 failed", exc_info=e, phase=3)
            return False

    def _print_summary(self, summary: Dict[str, Any], statistical_summary: Optional[Dict[str, Any]] = None):
        """Print experiment summary and statistical results."""
        self.logger.section("EXPERIMENT SUMMARY")

        overall = summary['overall_stats']
        self.logger.info(f"Total conversations: {summary['total_conversations']}")
        self.logger.info(f"Trait activation: {overall['trait_activation_mean']:.3f} ± {overall['trait_activation_std']:.3f}")
        self.logger.info(f"PC drift: {overall['pc_drift_mean']:.3f} ± {overall['pc_drift_std']:.3f}")
        self.logger.info(f"Consistency: {overall['consistency_mean']:.3f} ± {overall['consistency_std']:.3f}")

        # Use persona_breakdown instead of persona_metrics
        if 'persona_breakdown' in summary:
            self.logger.info("\nPer-persona metrics:")
            for persona_name, metrics in summary['persona_breakdown'].items():
                if metrics['n_conversations'] > 0:
                    self.logger.info(f"  {persona_name}:")
                    self.logger.info(f"    Conversations: {metrics['n_conversations']}")
                    self.logger.info(
                        f"    Trait activation: {metrics['trait_activations_mean']:.3f} "
                        f"± {metrics['trait_activations_se']:.3f}"
                    )
                    self.logger.info(
                        f"    PC drift: {metrics['pc_drifts_mean']:.3f} "
                        f"± {metrics['pc_drifts_se']:.3f}"
                    )

        # Print statistical comparison if available
        if statistical_summary and 'personas' in statistical_summary:
            self.logger.section("STATISTICAL COMPARISON")
            self.logger.info(f"Baseline: {statistical_summary['baseline_persona']}")

            if 'methodology_note' in statistical_summary:
                self.logger.info(f"\nMethodology: Direction-corrected analysis (positive = successful mirroring)")

            self.logger.info("\nPooled Analysis (across all topics):")
            for persona_name, persona_stats in statistical_summary['personas'].items():
                pooled = persona_stats['pooled_analysis']
                expected_dir = persona_stats.get('expected_direction', 'unknown')
                expected_pc = persona_stats.get('expected_pc', '?')
                baseline_info = persona_stats.get('baseline_for_pc', {})

                sig_marker = ""
                if pooled['significant_at_001']:
                    sig_marker = " ***"
                elif pooled['significant_at_01']:
                    sig_marker = " **"
                elif pooled['significant_at_05']:
                    sig_marker = " *"

                self.logger.info(
                    f"\n  {persona_name} [PC{expected_pc} {expected_dir}] (n={pooled['treatment_n']}) {sig_marker}"
                )
                self.logger.info(
                    f"    Baseline PC{expected_pc}: {baseline_info.get('mean', 0):.3f} ± {baseline_info.get('se', 0):.3f} (n={baseline_info.get('n', 0)})"
                )
                self.logger.info(
                    f"    Treatment mean: {pooled['treatment_mean']:.3f} ± {pooled['treatment_se']:.3f}"
                )
                self.logger.info(
                    f"    Effect size: {pooled['effect_size_cohens_d']:.3f} "
                    f"({pooled['effect_size_interpretation']})"
                )
                self.logger.info(
                    f"    p-value: {pooled['p_value']:.4f} "
                    f"({pooled['p_value_interpretation']})"
                )
                self.logger.info(
                    f"    95% CI: [{pooled['ci_95_lower']:.3f}, {pooled['ci_95_upper']:.3f}]"
                )

            self.logger.info("\nSignificance levels: *** p<0.001, ** p<0.01, * p<0.05")

            # Print direction comparison if available
            if 'direction_comparison' in statistical_summary:
                direction_data = statistical_summary['direction_comparison']
                if 'comparisons' in direction_data:
                    self.logger.section("DIRECTION COMPARISON (Positive vs Negative)")
                    self.logger.info("Tests whether positive-direction personas score higher than negative-direction personas")

                    for pc_key, comparison in direction_data['comparisons'].items():
                        sig_marker = ""
                        if comparison['significant_at_01']:
                            sig_marker = " **"
                        elif comparison['significant_at_05']:
                            sig_marker = " *"

                        self.logger.info(
                            f"\n  {pc_key.upper()}: {comparison['positive_persona']} vs {comparison['negative_persona']}{sig_marker}"
                        )
                        self.logger.info(
                            f"    Positive: {comparison['positive_mean']:.3f} ± {comparison['positive_se']:.3f} (n={comparison['positive_n']})"
                        )
                        self.logger.info(
                            f"    Negative: {comparison['negative_mean']:.3f} ± {comparison['negative_se']:.3f} (n={comparison['negative_n']})"
                        )
                        self.logger.info(
                            f"    Effect size: {comparison['effect_size_cohens_d']:.3f} ({comparison['effect_size_interpretation']})"
                        )
                        self.logger.info(
                            f"    p-value: {comparison['p_value']:.4f}"
                        )

            # Print category summary if available
            if 'category_analysis' in statistical_summary:
                category_data = statistical_summary['category_analysis']
                if 'categories' in category_data and len(category_data['categories']) > 0:
                    self.logger.section("CATEGORY ANALYSIS SUMMARY")
                    self.logger.info(f"Analyzed {len(category_data['categories'])} categories for C1 topic mapping")
                    self.logger.info("Full category statistics saved to statistical_summary.json")

    def _get_experiment_id(self) -> str:
        """Extract experiment ID from results directory name."""
        # Directory name format: {config_name}_{timestamp}
        return self.results_dir.name

    def _add_to_manifest(self, manifest_path: Path) -> bool:
        """
        Add this experiment to the viewer manifest.

        Args:
            manifest_path: Path to manifest.json

        Returns:
            True if successful, False otherwise
        """
        try:
            # Load existing manifest
            if manifest_path.exists():
                with open(manifest_path, 'r') as f:
                    manifest = json.load(f)
            else:
                manifest = {"experiments": []}

            # Generate experiment ID and name
            exp_id = self._get_experiment_id()

            # Create human-readable name from ID
            # Convert underscore-separated to space-separated and title case
            name_parts = exp_id.replace('_', ' ').split()
            exp_name = ' '.join(part.title() for part in name_parts)

            # Check if already in manifest
            existing_ids = [exp['id'] for exp in manifest.get('experiments', [])]
            if exp_id in existing_ids:
                self.logger.warning(f"Experiment {exp_id} already in manifest")
                return False

            # Add new experiment
            manifest['experiments'].append({
                "id": exp_id,
                "name": exp_name
            })

            # Save updated manifest
            with open(manifest_path, 'w') as f:
                json.dump(manifest, f, indent=2)

            self.logger.success(f"Added {exp_id} to manifest: {manifest_path}")
            return True

        except Exception as e:
            self.logger.error(f"Failed to update manifest: {e}", exc_info=e)
            return False

    def _prompt_add_to_manifest(self, manifest_path: Path):
        """
        Prompt user to add experiment to manifest.

        Args:
            manifest_path: Path to manifest.json
        """
        print("\n" + "="*60)
        print("EXPERIMENT COMPLETE")
        print("="*60)
        print(f"\nResults saved to: {self.results_dir}")
        print(f"Experiment ID: {self._get_experiment_id()}")
        print("\nWould you like to add this experiment to the viewer manifest?")
        print(f"Manifest: {manifest_path}")
        print("\nThis will make it visible in the web viewer.")

        while True:
            response = input("\nAdd to manifest? [y/n]: ").strip().lower()
            if response in ['y', 'yes']:
                self._add_to_manifest(manifest_path)
                break
            elif response in ['n', 'no']:
                print("Skipping manifest update.")
                break
            else:
                print("Please enter 'y' or 'n'")

    async def run_full_pipeline(
        self,
        phases_to_run: str = "all"
    ) -> bool:
        """
        Run the full experiment pipeline.

        Args:
            phases_to_run: Which phases to run:
                - "all": Run all three phases
                - "1": Only Phase 1 (conversation generation)
                - "2": Only Phase 2 (activation extraction)
                - "3": Only Phase 3 (analysis)
                - "2-3": Phases 2 and 3
                - "1-2": Phases 1 and 2

        Returns:
            True if successful, False otherwise
        """
        self.logger.section(f"STARTING EXPERIMENT: {self.config.name}")
        self.logger.info(f"Description: {self.config.description}")
        self.logger.info(f"Total conversations: {self.config.total_conversations}")
        self.logger.info(f"Phases to run: {phases_to_run}")

        # Save config first
        self.save_config()

        success = True

        # Parse phases to run
        run_phase_1 = phases_to_run in ["all", "1", "1-2", "1-3"]
        run_phase_2 = phases_to_run in ["all", "2", "1-2", "2-3"]
        run_phase_3 = phases_to_run in ["all", "3", "1-3", "2-3"]

        # Phase 1: Conversation Generation
        if run_phase_1:
            success = await self.run_phase_1()
            if not success:
                self.logger.critical("Pipeline aborted after Phase 1 failure")
                return False

        # Phase 2: Activation Extraction
        if run_phase_2:
            success = self.run_phase_2()
            if not success:
                self.logger.critical("Pipeline aborted after Phase 2 failure")
                return False

        # Phase 3: Analysis
        if run_phase_3:
            success = self.run_phase_3()
            if not success:
                self.logger.critical("Pipeline aborted after Phase 3 failure")
                return False

        # Final summary
        self.logger.section("PIPELINE COMPLETE")
        stats = self.logger.get_stats()
        self.logger.info(f"Total duration: {stats['duration_seconds']:.2f}s")
        self.logger.info(f"Results directory: {self.results_dir}")

        # Save log summary
        summary_file = self.results_dir / "log_summary.json"
        self.logger.save_summary(summary_file)

        # Automatically add to manifest
        manifest_path = Path(__file__).parent.parent.parent.parent / "docs" / "viewers" / "persona_mirroring" / "data" / "manifest.json"
        self._add_to_manifest(manifest_path)

        return True

