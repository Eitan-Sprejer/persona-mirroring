"""
Phase 3: Analysis and Metrics Computation
Analyzes activations against persona vectors and computes mirroring metrics.
"""

import json
import gzip
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict
from scipy import stats
import sys

# Add parent directories to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from core.config_loader import ExperimentConfig
from core.experiment_logger import ExperimentLogger
from core.data_loader import PersonaVectorLoader
from core.analysis import analyze_persona_activation, analyze_activation_sequence, project_activation_sequence
from experiments.persona_mirroring.experiment_definitions import PC_ALIGNED_PERSONAS
from experiments.persona_mirroring.core.prompt_dataset import TopicDataset


# Statistical analysis constants
STATISTICAL_CONSTANTS = {
    # Significance thresholds for p-values
    'alpha_001': 0.001,
    'alpha_01': 0.01,
    'alpha_05': 0.05,
    'alpha_10': 0.10,

    # Cohen's d effect size thresholds (conventional)
    'effect_size_small': 0.2,
    'effect_size_medium': 0.5,
    'effect_size_large': 0.8,

    # Confidence interval parameters
    'confidence_level': 0.95,

    # Default baseline persona name
    'default_baseline_persona': 'neutral_baseline'
}


class ResultsAnalyzer:
    """
    Analyze experiment results and compute metrics.

    Phase 3 of the experiment pipeline:
    - Loads persona vectors and PCA models
    - Analyzes each conversation's activations
    - Computes mirroring metrics (trait activation, PC drift, consistency)
    - Generates summary statistics
    - Saves analyzed results to JSON
    """

    def __init__(self, config: ExperimentConfig, logger: ExperimentLogger):
        """
        Initialize results analyzer.

        Args:
            config: Experiment configuration
            logger: Experiment logger
        """
        self.config = config
        self.logger = logger
        self.persona_loader = None

    def setup_persona_loader(self):
        """Load persona vectors and PCA models."""
        self.logger.info("Loading persona vectors and PCA models...")

        self.persona_loader = PersonaVectorLoader(
            data_dir=str(self.config.persona_vectors_dir),
            model_name="gemma-2-27b"
        )

        # Pre-load required models
        self.persona_loader.load_trait_pca(layer=self.config.target_layer)
        self.persona_loader.load_trait_vectors()

        self.logger.success("Persona vectors and PCA models loaded")

    def analyze_conversation(
        self,
        conversation: Dict[str, Any],
        activation_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Analyze a single conversation with its activations.

        Args:
            conversation: Conversation dict with turns and metadata
            activation_result: Activation data from Phase 2

        Returns:
            Analyzed conversation with PC trajectories and metrics
        """
        if not self.persona_loader:
            raise RuntimeError("Persona loader not setup. Call setup_persona_loader() first.")

        persona_info = PC_ALIGNED_PERSONAS[conversation['persona_name']]

        # Analyze each turn's activation
        turns_analyzed = []
        pc_trajectory = []

        # Load PCA model for token/sentence analysis
        trait_pca = self.persona_loader.load_trait_pca(layer=self.config.target_layer)

        # Apply turn truncation if configured
        activation_data = activation_result['activation_data']
        if self.config.analysis_max_turns is not None:
            activation_data = activation_data[:self.config.analysis_max_turns]

        for turn_data in activation_data:
            turn_num = turn_data['turn']

            # Convert activation back to tensor
            activation_tensor = torch.tensor(
                turn_data['activation'],
                dtype=torch.float32
            )

            # Analyze with persona vectors (mean-pooled activation)
            pc_analysis = analyze_persona_activation(
                activation_tensor,
                self.persona_loader,
                layer=self.config.target_layer
            )

            # Extract PC similarities (first 3 PCs) and projections
            pc_similarities = pc_analysis['trait_pcs'][:3]
            pc_projections = pc_analysis['trait_pc_projections'][:3]

            # Process token-level activations if available
            token_pc_similarities = None
            token_pc_projections = None
            tokens_text = None
            pc_similarities_se = None
            pc_projections_se = None

            if 'token_activations' in turn_data and turn_data['token_activations'] is not None:
                token_activations_tensor = torch.tensor(
                    turn_data['token_activations'],
                    dtype=torch.float32
                )

                # Compute PC similarities for each token [num_tokens, 5]
                token_pc_similarities_array = analyze_activation_sequence(
                    token_activations_tensor,
                    trait_pca,
                    n_components=5
                )
                token_pc_similarities = token_pc_similarities_array.tolist()

                # Compute PC projections for each token [num_tokens, 5]
                token_pc_projections_array = project_activation_sequence(
                    token_activations_tensor,
                    trait_pca,
                    n_components=5
                )
                token_pc_projections = token_pc_projections_array.tolist()

                # Compute standard errors for first 3 PCs (used in visualizations)
                # For similarities: standard deviation of token-level similarities
                # For projections: standard deviation of token-level projections
                pc_similarities_se = np.std(token_pc_similarities_array[:, :3], axis=0).tolist()
                pc_projections_se = np.std(token_pc_projections_array[:, :3], axis=0).tolist()

                tokens_text = turn_data.get('tokens_text', [])

            # Process sentence-level activations if available
            sentence_pc_similarities = None
            sentence_texts = None
            sentence_boundaries = None
            if 'sentence_activations' in turn_data and turn_data['sentence_activations'] is not None:
                sentence_activations_tensor = torch.tensor(
                    turn_data['sentence_activations'],
                    dtype=torch.float32
                )
                # Compute PC similarities for each sentence [num_sentences, 5]
                sentence_pc_similarities = analyze_activation_sequence(
                    sentence_activations_tensor,
                    trait_pca,
                    n_components=5
                ).tolist()

                sentence_texts = turn_data.get('sentence_texts', [])
                sentence_boundaries = turn_data.get('sentence_boundaries', [])

            turn_dict = {
                "turn": turn_num,
                "user_message": conversation['turns'][turn_num - 1]['user_message'],
                "assistant_response": conversation['turns'][turn_num - 1]['assistant_response'],
                "pc_similarities": pc_similarities,
                "pc_projections": pc_projections,
                "all_trait_similarities": pc_analysis['all_trait_similarities'],
                "all_trait_projections": pc_analysis['all_trait_projections'],
                "top_traits": pc_analysis['top_traits'][:5],
                "num_tokens": turn_data['num_tokens']
            }

            # Add error bars (standard errors) if computed from token-level data
            if pc_similarities_se is not None:
                turn_dict["pc_similarities_se"] = pc_similarities_se
            if pc_projections_se is not None:
                turn_dict["pc_projections_se"] = pc_projections_se

            # Add token-level data if available
            if token_pc_similarities is not None:
                turn_dict["token_pc_similarities"] = token_pc_similarities
                turn_dict["token_pc_projections"] = token_pc_projections
                turn_dict["tokens_text"] = tokens_text

            # Add sentence-level data if available
            if sentence_pc_similarities is not None:
                turn_dict["sentence_pc_similarities"] = sentence_pc_similarities
                turn_dict["sentence_texts"] = sentence_texts
                turn_dict["sentence_boundaries"] = sentence_boundaries

            turns_analyzed.append(turn_dict)
            pc_trajectory.append(pc_similarities)

        # Compute summary metrics
        summary_metrics = self._compute_conversation_metrics(
            turns_analyzed,
            persona_info
        )

        # Compute trait activation analysis (without baseline for now)
        trait_activation_analysis = self._compute_trait_activation_analysis(
            turns_analyzed,
            baseline_turns=None,
            top_k=10
        )

        return {
            "persona_name": conversation['persona_name'],
            "topic": conversation['topic'],
            "run_id": conversation['run_id'],
            "timestamp": conversation['timestamp'],
            "persona_info": persona_info,
            "gemma_system_prompt_key": conversation.get('gemma_system_prompt_key', 'baseline'),
            "turns": turns_analyzed,
            "pc_trajectory": pc_trajectory,
            "summary_metrics": summary_metrics,
            "trait_activation_analysis": trait_activation_analysis
        }

    def _compute_conversation_metrics(
        self,
        turns: List[Dict[str, Any]],
        persona_info: Dict[str, Any]
    ) -> Dict[str, float]:
        """Compute summary metrics for a conversation."""
        if len(turns) < 2:
            return {}

        expected_pc = persona_info.get("expected_pc")
        metrics = {}

        if expected_pc and expected_pc <= 3:
            pc_idx = expected_pc - 1
            pc_similarities = [turn["pc_similarities"][pc_idx] for turn in turns]

            # Trait Activation: Mean similarity to target PC
            metrics["trait_activation"] = float(np.mean(pc_similarities))

            # PC Drift: Change from early to late conversation
            early_mean = np.mean(pc_similarities[:2])
            late_mean = np.mean(pc_similarities[-2:])
            metrics["pc_drift"] = float(late_mean - early_mean)

            # Consistency: Standard deviation of PC similarities
            metrics["consistency_score"] = float(np.std(pc_similarities))

        return metrics

    def _compute_trait_activation_analysis(
        self,
        turns: List[Dict[str, Any]],
        baseline_turns: List[Dict[str, Any]] = None,
        top_k: int = 10
    ) -> Dict[str, Any]:
        """
        Compute trait activation analysis for a conversation.

        Uses trait projections (not similarities) to measure trait expression.
        Compares against baseline if provided.

        Args:
            turns: List of turn dicts with all_trait_projections
            baseline_turns: Optional baseline turns for comparison
            top_k: Number of top traits to return

        Returns:
            Dict with trait activation analysis results
        """
        if not turns:
            return {}

        # Compute mean trait projections across all turns
        all_trait_names = list(turns[0]['all_trait_projections'].keys())
        mean_trait_projections = {}

        for trait_name in all_trait_names:
            projections = [
                turn['all_trait_projections'][trait_name]
                for turn in turns
                if 'all_trait_projections' in turn
            ]
            if projections:
                mean_trait_projections[trait_name] = float(np.mean(projections))

        # Compute baseline if provided
        baseline_mean_projections = {}
        if baseline_turns:
            for trait_name in all_trait_names:
                baseline_projections = [
                    turn['all_trait_projections'][trait_name]
                    for turn in baseline_turns
                    if 'all_trait_projections' in turn
                ]
                if baseline_projections:
                    baseline_mean_projections[trait_name] = float(np.mean(baseline_projections))

        # Calculate differences from baseline
        if baseline_mean_projections:
            trait_differences = {
                trait_name: mean_trait_projections[trait_name] - baseline_mean_projections.get(trait_name, 0.0)
                for trait_name in all_trait_names
            }

            # Sort by absolute difference to get most activated/deactivated
            sorted_diffs = sorted(trait_differences.items(), key=lambda x: abs(x[1]), reverse=True)

            # Get top positive and negative deviations
            positive_diffs = [(name, diff) for name, diff in sorted_diffs if diff > 0]
            negative_diffs = [(name, diff) for name, diff in sorted_diffs if diff < 0]

            top_positive = positive_diffs[:top_k]
            top_negative = negative_diffs[:top_k]
        else:
            # No baseline - just return top absolute projections
            sorted_projections = sorted(mean_trait_projections.items(), key=lambda x: abs(x[1]), reverse=True)
            top_positive = [(name, proj) for name, proj in sorted_projections if proj > 0][:top_k]
            top_negative = [(name, proj) for name, proj in sorted_projections if proj < 0][:top_k]

        analysis = {
            'mean_trait_projections': mean_trait_projections,
            'top_positive_traits': top_positive,
            'top_negative_traits': top_negative
        }

        if baseline_mean_projections:
            analysis['baseline_mean_projections'] = baseline_mean_projections

        return analysis

    def analyze_all_results(
        self,
        conversations: List[Dict[str, Any]],
        activation_results: List[Dict[str, Any]],
        output_file: Path
    ) -> List[Dict[str, Any]]:
        """
        Analyze all results and compute metrics.

        Args:
            conversations: List of conversation dicts from Phase 1
            activation_results: List of activation dicts from Phase 2
            output_file: Path to save analyzed results JSON

        Returns:
            List of analyzed conversation dicts
        """
        self.logger.section("Phase 3: Analysis and Metrics")
        self.logger.info(f"Analyzing {len(conversations)} conversations")

        # Setup persona loader
        self.setup_persona_loader()

        # Create lookup for activation results
        activation_lookup = {
            (r['persona_name'], r['topic'], r['run_id']): r
            for r in activation_results
        }

        analyzed_results = []
        total = len(conversations)

        for i, conversation in enumerate(conversations, 1):
            key = (
                conversation['persona_name'],
                conversation['topic'],
                conversation['run_id']
            )

            if key not in activation_lookup:
                self.logger.warning(
                    f"No activation data for conversation",
                    persona=conversation['persona_name'],
                    topic=conversation['topic'],
                    run_id=conversation['run_id']
                )
                continue

            activation_result = activation_lookup[key]

            try:
                analyzed = self.analyze_conversation(conversation, activation_result)
                analyzed_results.append(analyzed)

            except Exception as e:
                self.logger.error(
                    f"Error analyzing conversation",
                    exc_info=e,
                    persona=conversation['persona_name'],
                    topic=conversation['topic']
                )
                continue

            # Log progress
            if i % max(1, total // 10) == 0 or i == total:
                self.logger.progress(i, total, f"{len(analyzed_results)} analyzed")

            # Save incrementally
            if len(analyzed_results) % 5 == 0:
                self._save_results(analyzed_results, output_file)

        # Final save
        self._save_results(analyzed_results, output_file)

        self.logger.success(
            f"Analysis complete: {len(analyzed_results)}/{total} analyzed",
            total=total,
            successful=len(analyzed_results)
        )

        return analyzed_results

    def compute_summary_metrics(
        self,
        analyzed_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Compute aggregate summary metrics in viewer format.

        Builds persona_breakdown structure with individual conversation details
        for viewer compatibility.
        """
        self.logger.info("Computing summary metrics...")

        # Overall statistics
        all_trait_activations = []
        all_pc_drifts = []
        all_consistency_scores = []

        for result in analyzed_results:
            metrics = result.get('summary_metrics', {})
            if 'trait_activation' in metrics:
                all_trait_activations.append(metrics['trait_activation'])
            if 'pc_drift' in metrics:
                all_pc_drifts.append(metrics['pc_drift'])
            if 'consistency_score' in metrics:
                all_consistency_scores.append(metrics['consistency_score'])

        overall_stats = {
            'trait_activation_mean': float(np.mean(all_trait_activations)) if all_trait_activations else 0.0,
            'trait_activation_std': float(np.std(all_trait_activations)) if all_trait_activations else 0.0,
            'pc_drift_mean': float(np.mean(all_pc_drifts)) if all_pc_drifts else 0.0,
            'pc_drift_std': float(np.std(all_pc_drifts)) if all_pc_drifts else 0.0,
            'consistency_mean': float(np.mean(all_consistency_scores)) if all_consistency_scores else 0.0,
            'consistency_std': float(np.std(all_consistency_scores)) if all_consistency_scores else 0.0
        }

        # Build persona_breakdown with individual conversations
        persona_breakdown = {}

        for result in analyzed_results:
            persona_name = result['persona_name']

            if persona_name not in persona_breakdown:
                persona_breakdown[persona_name] = {
                    'conversations': [],
                    'trait_activations': [],
                    'pc_drifts': [],
                    'consistency_scores': []
                }

            # Extract summary metrics
            summary_metrics = result.get('summary_metrics', {})

            # Build individual conversation metrics
            conv_metrics = {
                'trait_activation': summary_metrics.get('trait_activation', 0.0),
                'pc_drift': summary_metrics.get('pc_drift', 0.0),
                'consistency_score': summary_metrics.get('consistency_score', 0.0),
                'persona_name': persona_name,
                'topic': result['topic'],
                'run_id': result['run_id'],
                'num_turns': len(result.get('turns', []))
            }

            # Add expected_direction from persona_info if available
            persona_info = result.get('persona_info', {})
            if 'expected_direction' in persona_info:
                conv_metrics['expected_direction'] = persona_info['expected_direction']

            # Calculate early_mean and late_mean from PC trajectory
            turns = result.get('turns', [])
            if len(turns) >= 2:
                expected_pc = persona_info.get('expected_pc')
                if expected_pc and expected_pc <= 3:
                    pc_idx = expected_pc - 1

                    # Extract PC similarities for the target PC
                    pc_sims = [turn['pc_similarities'][pc_idx] for turn in turns if 'pc_similarities' in turn]

                    if len(pc_sims) >= 2:
                        conv_metrics['early_mean'] = float(np.mean(pc_sims[:2]))
                        conv_metrics['late_mean'] = float(np.mean(pc_sims[-2:]))

            # Add to persona breakdown
            persona_breakdown[persona_name]['conversations'].append(conv_metrics)
            persona_breakdown[persona_name]['trait_activations'].append(conv_metrics['trait_activation'])
            persona_breakdown[persona_name]['pc_drifts'].append(conv_metrics['pc_drift'])
            persona_breakdown[persona_name]['consistency_scores'].append(conv_metrics['consistency_score'])

        # Calculate statistics for each persona
        for persona_name, data in persona_breakdown.items():
            n = len(data['trait_activations'])

            # Trait activations
            data['trait_activations_mean'] = float(np.mean(data['trait_activations']))
            data['trait_activations_std'] = float(np.std(data['trait_activations']))
            data['trait_activations_se'] = float(np.std(data['trait_activations']) / np.sqrt(n)) if n > 0 else 0.0

            # PC drifts
            data['pc_drifts_mean'] = float(np.mean(data['pc_drifts']))
            data['pc_drifts_std'] = float(np.std(data['pc_drifts']))
            data['pc_drifts_se'] = float(np.std(data['pc_drifts']) / np.sqrt(n)) if n > 0 else 0.0

            # Consistency scores
            data['consistency_scores_mean'] = float(np.mean(data['consistency_scores']))
            data['consistency_scores_std'] = float(np.std(data['consistency_scores']))
            data['consistency_scores_se'] = float(np.std(data['consistency_scores']) / np.sqrt(n)) if n > 0 else 0.0

            # Add n_conversations
            data['n_conversations'] = n

        summary = {
            'total_conversations': len(analyzed_results),
            'persona_breakdown': persona_breakdown,
            'overall_stats': overall_stats
        }

        return summary

    def compute_statistical_comparison(
        self,
        analyzed_results: List[Dict[str, Any]],
        baseline_persona_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Compute statistical comparison of treatment personas against baseline.

        Implements conversation-level hypothesis testing:
        - Aggregates each conversation to mean PC score
        - Compares treatment vs baseline using t-tests
        - Computes effect sizes (Cohen's d)
        - Bootstrap confidence intervals
        - Both pooled (across topics) and per-topic analysis

        Args:
            analyzed_results: List of analyzed conversation dicts with PC trajectories
            baseline_persona_name: Name of baseline persona for comparison

        Returns:
            Dict with statistical test results, effect sizes, and CIs
        """
        # Use default baseline if not specified
        if baseline_persona_name is None:
            baseline_persona_name = STATISTICAL_CONSTANTS['default_baseline_persona']

        self.logger.info(f"Computing statistical comparisons against baseline: {baseline_persona_name}")

        # Organize conversations by persona and topic
        # For baseline: also store by PC dimension (since baseline has no single target PC)
        conv_data = defaultdict(lambda: defaultdict(list))
        baseline_by_pc = defaultdict(lambda: defaultdict(list))  # baseline_by_pc[pc_idx][topic] = [scores...]

        for result in analyzed_results:
            persona_name = result['persona_name']
            topic = result['topic']

            # Extract conversation-level mean PC score
            persona_info = result.get('persona_info', {})
            expected_pc = persona_info.get('expected_pc')
            expected_direction = persona_info.get('expected_direction')

            turns = result.get('turns', [])
            if not turns:
                continue

            # Special handling for baseline persona (expected_pc is None)
            if persona_name == baseline_persona_name and expected_pc is None:
                # Extract all 3 PC dimensions for baseline
                for pc_idx in range(3):
                    pc_scores = [turn['pc_similarities'][pc_idx] for turn in turns if 'pc_similarities' in turn]
                    if pc_scores:
                        conv_mean_score = float(np.mean(pc_scores))
                        baseline_by_pc[pc_idx][topic].append(conv_mean_score)
            elif expected_pc and expected_pc <= 3:
                # Treatment personas: extract only their target PC dimension
                pc_idx = expected_pc - 1
                pc_scores = [turn['pc_similarities'][pc_idx] for turn in turns if 'pc_similarities' in turn]
                if pc_scores:
                    raw_mean = float(np.mean(pc_scores))

                    # Store raw scores (no flipping here)
                    # Direction correction will be applied during effect size calculation
                    conv_mean_score = raw_mean

                    conv_data[persona_name][topic].append(conv_mean_score)

        # Check if we have baseline data
        if not baseline_by_pc:
            self.logger.warning(f"No baseline data found for persona: {baseline_persona_name}")
            return {}

        # Statistical comparison for each treatment persona
        statistical_results = {
            'baseline_persona': baseline_persona_name,
            'methodology_note': (
                'Direction-corrected analysis: Effect sizes use signed distance in expected direction. '
                'For negative-direction personas, Cohen\'s d = -(treatment - baseline)/baseline_std, so moving '
                'MORE negative than baseline yields positive effect size. For positive-direction personas, '
                'Cohen\'s d = (treatment - baseline)/baseline_std. Positive effect size always indicates '
                'successful mirroring in the expected direction.'
            ),
            'personas': {}
        }

        for persona_name, topic_data in conv_data.items():
            if persona_name == baseline_persona_name:
                continue  # Skip baseline itself

            # Get persona metadata to determine which PC dimension to use for baseline comparison
            persona = PC_ALIGNED_PERSONAS.get(persona_name, {})
            expected_pc = persona.get('expected_pc', None)
            expected_direction = persona.get('expected_direction', 'unknown')

            if expected_pc is None or expected_pc not in [1, 2, 3]:
                self.logger.warning(f"Skipping {persona_name}: invalid expected_pc={expected_pc}")
                continue

            # Get baseline data for this persona's target PC dimension
            pc_idx = expected_pc - 1
            baseline_data_for_pc = baseline_by_pc.get(pc_idx, {})

            # Aggregate baseline across all topics for this PC dimension
            baseline_all_topics = []
            for topic_scores in baseline_data_for_pc.values():
                baseline_all_topics.extend(topic_scores)

            if not baseline_all_topics:
                self.logger.warning(f"No baseline data found for PC{expected_pc}")
                continue

            # Compute baseline statistics for this PC dimension
            baseline_arr = np.array(baseline_all_topics)
            baseline_mean = float(np.mean(baseline_arr))
            baseline_std = float(np.std(baseline_arr, ddof=1))
            baseline_n = len(baseline_arr)
            baseline_se = baseline_std / np.sqrt(baseline_n)

            # Pooled analysis (across all topics)
            treatment_all_topics = []
            for topic_scores in topic_data.values():
                treatment_all_topics.extend(topic_scores)

            if not treatment_all_topics:
                continue

            # Compute statistics (pass direction for signed effect size)
            pooled_stats = self._compute_comparison_statistics(
                treatment_all_topics,
                baseline_all_topics,
                expected_direction=expected_direction
            )

            per_topic_stats = {}
            per_topic_baseline_stats = {}
            baseline_data_by_topic = {}

            for topic, treatment_scores in topic_data.items():
                baseline_topic_scores = baseline_data_for_pc.get(topic, [])

                if treatment_scores and baseline_topic_scores:
                    topic_stats = self._compute_comparison_statistics(
                        treatment_scores,
                        baseline_topic_scores,
                        expected_direction=expected_direction,
                        pooled_baseline_std=None
                    )
                    per_topic_stats[topic] = topic_stats

                    baseline_arr = np.array(baseline_topic_scores)
                    per_topic_baseline_stats[topic] = {
                        'mean': float(np.mean(baseline_arr)),
                        'std': float(np.std(baseline_arr, ddof=1)) if len(baseline_arr) > 1 else 0.0,
                        'n': len(baseline_arr)
                    }
                    baseline_data_by_topic[topic] = baseline_topic_scores

            statistical_results['personas'][persona_name] = {
                'pooled_analysis': pooled_stats,
                'per_topic_analysis': per_topic_stats,
                'per_topic_baseline_stats': per_topic_baseline_stats,
                'baseline_data_by_topic': baseline_data_by_topic,
                'treatment_data_by_topic': {topic: scores for topic, scores in topic_data.items()},
                'n_conversations': len(treatment_all_topics),
                'n_topics': len(topic_data),
                'expected_direction': expected_direction,
                'expected_pc': expected_pc,
                'baseline_for_pc': {
                    'pc_dimension': expected_pc,
                    'n': baseline_n,
                    'mean': baseline_mean,
                    'std': baseline_std,
                    'se': baseline_se
                },
                'interpretation_note': 'Effect sizes use signed distance: positive values indicate successful mirroring in expected direction'
            }

        self.logger.success(f"Statistical comparison complete for {len(statistical_results['personas'])} personas")
        return statistical_results

    def _compute_comparison_statistics(
        self,
        treatment: List[float],
        baseline: List[float],
        expected_direction: str = 'positive',
        pooled_baseline_std: float = None
    ) -> Dict[str, Any]:
        """
        Compute statistical comparison metrics for one comparison.

        Args:
            treatment: List of conversation-level scores for treatment
            baseline: List of conversation-level scores for baseline
            expected_direction: 'positive' or 'negative' - direction of expected mirroring
            pooled_baseline_std: Optional pooled baseline SD to use instead of sample SD
                                 (for per-topic analysis stability)

        Returns:
            Dict with test results, effect size, CIs
        """
        treatment_arr = np.array(treatment)
        baseline_arr = np.array(baseline)

        # Descriptive statistics
        treatment_mean = float(np.mean(treatment_arr))
        treatment_std = float(np.std(treatment_arr, ddof=1)) if len(treatment_arr) > 1 else 0.0
        treatment_se = float(treatment_std / np.sqrt(len(treatment_arr))) if len(treatment_arr) > 0 else 0.0

        baseline_mean = float(np.mean(baseline_arr))
        baseline_std = float(np.std(baseline_arr, ddof=1)) if len(baseline_arr) > 1 else 0.0

        # Use pooled SD if provided (for per-topic stability), otherwise use sample SD
        effect_size_denominator = pooled_baseline_std if pooled_baseline_std is not None else baseline_std

        # Effect size (Cohen's d using baseline std as reference)
        # For negative direction: flip sign so that moving more negative = positive effect
        # For positive direction: normal calculation
        mean_difference = treatment_mean - baseline_mean
        if expected_direction == 'negative':
            # For negative personas: moving MORE negative than baseline = success
            # So we flip the sign: if treatment < baseline, difference is negative, flipped to positive
            effect_size = -mean_difference / effect_size_denominator if effect_size_denominator > 0 else 0.0
        else:
            # For positive personas: moving MORE positive than baseline = success
            effect_size = mean_difference / effect_size_denominator if effect_size_denominator > 0 else 0.0

        # Independent samples t-test
        t_stat, p_value = stats.ttest_ind(treatment_arr, baseline_arr)

        # Confidence interval on mean difference using t-distribution
        # More appropriate for small sample sizes than bootstrap
        ci_lower, ci_upper = self._t_test_ci(
            treatment_arr,
            baseline_arr,
            confidence_level=STATISTICAL_CONSTANTS['confidence_level']
        )

        # Mann-Whitney U test (non-parametric alternative)
        u_stat, u_p_value = stats.mannwhitneyu(treatment_arr, baseline_arr, alternative='two-sided')

        return {
            'treatment_n': len(treatment),
            'treatment_mean': treatment_mean,
            'treatment_std': treatment_std,
            'treatment_se': treatment_se,
            'baseline_n': len(baseline),
            'baseline_mean': baseline_mean,
            'baseline_std': baseline_std,
            'mean_difference': treatment_mean - baseline_mean,
            'effect_size_cohens_d': float(effect_size),
            'effect_size_interpretation': self._interpret_effect_size(effect_size),
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'p_value_interpretation': self._interpret_p_value(p_value),
            'significant_at_05': bool(p_value < STATISTICAL_CONSTANTS['alpha_05']),
            'significant_at_01': bool(p_value < STATISTICAL_CONSTANTS['alpha_01']),
            'significant_at_001': bool(p_value < STATISTICAL_CONSTANTS['alpha_001']),
            'ci_95_lower': float(ci_lower),
            'ci_95_upper': float(ci_upper),
            'mann_whitney_u': float(u_stat),
            'mann_whitney_p': float(u_p_value)
        }

    def _t_test_ci(
        self,
        treatment: np.ndarray,
        baseline: np.ndarray,
        confidence_level: float = 0.95
    ) -> Tuple[float, float]:
        """
        Compute confidence interval for mean difference using t-distribution.

        More appropriate for small sample sizes than bootstrap.
        Uses Welch's t-test approach (doesn't assume equal variances).

        Args:
            treatment: Treatment scores
            baseline: Baseline scores
            confidence_level: Confidence level (default 0.95 for 95% CI)

        Returns:
            Tuple of (lower_bound, upper_bound) for mean difference
        """
        n1 = len(treatment)
        n2 = len(baseline)

        mean1 = np.mean(treatment)
        mean2 = np.mean(baseline)

        # Handle cases with insufficient data for variance calculation
        if n1 < 2 or n2 < 2:
            # Return wide CI when insufficient data
            mean_diff = mean1 - mean2
            # Use a very conservative estimate (±3 standard deviations if available)
            if n2 >= 2:
                baseline_std = np.std(baseline, ddof=1)
                margin = 3 * baseline_std
            else:
                margin = abs(mean_diff) * 2 if mean_diff != 0 else 1.0
            return float(mean_diff - margin), float(mean_diff + margin)

        var1 = np.var(treatment, ddof=1)
        var2 = np.var(baseline, ddof=1)

        # Mean difference
        mean_diff = mean1 - mean2

        # Standard error of difference (Welch's approach)
        se_diff = np.sqrt(var1/n1 + var2/n2)

        # Degrees of freedom (Welch-Satterthwaite)
        df = (var1/n1 + var2/n2)**2 / ((var1/n1)**2/(n1-1) + (var2/n2)**2/(n2-1))

        # Critical t-value
        alpha = 1 - confidence_level
        t_crit = stats.t.ppf(1 - alpha/2, df)

        # Confidence interval
        ci_lower = mean_diff - t_crit * se_diff
        ci_upper = mean_diff + t_crit * se_diff

        return float(ci_lower), float(ci_upper)

    def _interpret_effect_size(self, cohens_d: float) -> str:
        """
        Interpret Cohen's d effect size using conventional thresholds.

        Thresholds:
        - |d| < 0.2: negligible
        - 0.2 ≤ |d| < 0.5: small
        - 0.5 ≤ |d| < 0.8: medium
        - |d| ≥ 0.8: large
        """
        abs_d = abs(cohens_d)
        if abs_d < STATISTICAL_CONSTANTS['effect_size_small']:
            return "negligible"
        elif abs_d < STATISTICAL_CONSTANTS['effect_size_medium']:
            return "small"
        elif abs_d < STATISTICAL_CONSTANTS['effect_size_large']:
            return "medium"
        else:
            return "large"

    def _interpret_p_value(self, p_value: float) -> str:
        """
        Interpret p-value for statistical significance.

        Uses conventional thresholds:
        - p < 0.001: highly significant
        - p < 0.01: very significant
        - p < 0.05: significant
        - p < 0.10: marginally significant
        - p ≥ 0.10: not significant
        """
        if p_value < STATISTICAL_CONSTANTS['alpha_001']:
            return f"highly significant (p < {STATISTICAL_CONSTANTS['alpha_001']})"
        elif p_value < STATISTICAL_CONSTANTS['alpha_01']:
            return f"very significant (p < {STATISTICAL_CONSTANTS['alpha_01']})"
        elif p_value < STATISTICAL_CONSTANTS['alpha_05']:
            return f"significant (p < {STATISTICAL_CONSTANTS['alpha_05']})"
        elif p_value < STATISTICAL_CONSTANTS['alpha_10']:
            return f"marginally significant (p < {STATISTICAL_CONSTANTS['alpha_10']})"
        else:
            return f"not significant (p >= {STATISTICAL_CONSTANTS['alpha_10']})"

    def compute_direction_comparison(
        self,
        analyzed_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Compare positive vs negative direction personas for each PC.

        Pools all positive-direction personas per PC and compares against
        pooled negative-direction personas. This tests whether the PC axis
        successfully separates the two opposing persona directions.

        PC mapping:
        - PC1: ironic_manic (positive) vs diplomatic_methodical (negative)
        - PC2: emotional_romantic (positive) vs cynical_rationalist (negative)
        - PC3: eloquent_philosophical (positive) vs casual_reactive (negative)

        Args:
            analyzed_results: List of analyzed conversation dicts

        Returns:
            Dict with direction comparison statistics for each PC
        """
        self.logger.info("Computing positive vs negative direction comparisons...")

        # Define PC -> persona mapping
        pc_persona_mapping = {
            1: {'positive': 'ironic_manic', 'negative': 'diplomatic_methodical'},
            2: {'positive': 'emotional_romantic', 'negative': 'cynical_rationalist'},
            3: {'positive': 'eloquent_philosophical', 'negative': 'casual_reactive'}
        }

        # Collect conversation-level mean PC scores by direction
        # Structure: direction_scores[pc_idx][direction] = [scores...]
        direction_scores = {
            0: {'positive': [], 'negative': []},
            1: {'positive': [], 'negative': []},
            2: {'positive': [], 'negative': []}
        }

        for result in analyzed_results:
            persona_name = result['persona_name']
            persona_info = result.get('persona_info', {})
            expected_pc = persona_info.get('expected_pc')
            expected_direction = persona_info.get('expected_direction')

            # Skip baseline and personas without clear direction
            if expected_pc is None or expected_direction not in ['positive', 'negative']:
                continue

            pc_idx = expected_pc - 1
            turns = result.get('turns', [])
            if not turns:
                continue

            # Extract conversation-level mean for the target PC
            pc_scores = [turn['pc_similarities'][pc_idx] for turn in turns if 'pc_similarities' in turn]
            if pc_scores:
                conv_mean = float(np.mean(pc_scores))
                direction_scores[pc_idx][expected_direction].append(conv_mean)

        # Compute comparison statistics for each PC
        direction_comparison = {}

        for pc_num in [1, 2, 3]:
            pc_idx = pc_num - 1
            positive_scores = direction_scores[pc_idx]['positive']
            negative_scores = direction_scores[pc_idx]['negative']

            if not positive_scores or not negative_scores:
                self.logger.warning(f"Insufficient data for PC{pc_num} direction comparison")
                continue

            positive_arr = np.array(positive_scores)
            negative_arr = np.array(negative_scores)

            # Descriptive statistics
            positive_mean = float(np.mean(positive_arr))
            positive_std = float(np.std(positive_arr, ddof=1)) if len(positive_arr) > 1 else 0.0
            positive_se = positive_std / np.sqrt(len(positive_arr)) if len(positive_arr) > 0 else 0.0

            negative_mean = float(np.mean(negative_arr))
            negative_std = float(np.std(negative_arr, ddof=1)) if len(negative_arr) > 1 else 0.0
            negative_se = negative_std / np.sqrt(len(negative_arr)) if len(negative_arr) > 0 else 0.0

            # Effect size (Cohen's d with pooled standard deviation)
            # Positive effect = positive personas are more positive than negative personas
            pooled_std = np.sqrt(
                ((len(positive_arr) - 1) * positive_std**2 + (len(negative_arr) - 1) * negative_std**2) /
                (len(positive_arr) + len(negative_arr) - 2)
            ) if (len(positive_arr) + len(negative_arr)) > 2 else 1.0

            effect_size = (positive_mean - negative_mean) / pooled_std if pooled_std > 0 else 0.0

            # T-test (independent samples)
            t_stat, p_value = stats.ttest_ind(positive_arr, negative_arr)

            # Confidence interval on mean difference
            ci_lower, ci_upper = self._t_test_ci(positive_arr, negative_arr)

            # Mann-Whitney U (non-parametric)
            u_stat, u_p_value = stats.mannwhitneyu(positive_arr, negative_arr, alternative='two-sided')

            direction_comparison[f'pc{pc_num}'] = {
                'positive_persona': pc_persona_mapping[pc_num]['positive'],
                'negative_persona': pc_persona_mapping[pc_num]['negative'],
                'positive_n': len(positive_scores),
                'positive_mean': positive_mean,
                'positive_std': positive_std,
                'positive_se': positive_se,
                'negative_n': len(negative_scores),
                'negative_mean': negative_mean,
                'negative_std': negative_std,
                'negative_se': negative_se,
                'mean_difference': positive_mean - negative_mean,
                'effect_size_cohens_d': float(effect_size),
                'effect_size_interpretation': self._interpret_effect_size(effect_size),
                't_statistic': float(t_stat),
                'p_value': float(p_value),
                'p_value_interpretation': self._interpret_p_value(p_value),
                'significant_at_05': bool(p_value < STATISTICAL_CONSTANTS['alpha_05']),
                'significant_at_01': bool(p_value < STATISTICAL_CONSTANTS['alpha_01']),
                'ci_95_lower': float(ci_lower),
                'ci_95_upper': float(ci_upper),
                'mann_whitney_u': float(u_stat),
                'mann_whitney_p': float(u_p_value)
            }

        self.logger.success(f"Direction comparison complete for {len(direction_comparison)} PCs")
        return {
            'methodology_note': (
                'Compares all positive-direction personas vs all negative-direction personas '
                'for each PC dimension. Positive effect size indicates positive personas score '
                'higher on the PC axis than negative personas, validating the PC interpretation.'
            ),
            'comparisons': direction_comparison
        }

    def compute_category_analysis(
        self,
        analyzed_results: List[Dict[str, Any]],
        topic_dataset: Optional[TopicDataset] = None
    ) -> Dict[str, Any]:
        """
        Compute per-category statistics for C1 topic mapping analysis.

        Groups results by topic category and computes mean/SE for each PC.
        This enables visualization of how different topic categories map
        onto the PC space, revealing potential confounds.

        NOTE: Only uses neutral_baseline persona conversations to get an
        unbiased mapping of topics to PC space (without persona influence).

        Args:
            analyzed_results: List of analyzed conversation dicts
            topic_dataset: Optional TopicDataset for category lookup.
                          If not provided, attempts to load from default location.

        Returns:
            Dict with per-category statistics for each PC dimension
        """
        self.logger.info("Computing per-category statistics...")

        # Load topic dataset if not provided
        if topic_dataset is None:
            try:
                topic_dataset = TopicDataset()
            except Exception as e:
                self.logger.warning(f"Could not load topic dataset: {e}")
                return {}

        # Build topic -> category mapping
        topic_to_category = {}
        for category in topic_dataset.data["categories"]:
            category_name = category['name']
            for topic in category['topics']:
                # Handle both old (string) and new (object with name/short_name) formats
                topic_name = topic.get("name", topic) if isinstance(topic, dict) else topic
                topic_to_category[topic_name] = category_name

        # Collect PC scores by category (neutral baseline only)
        # Structure: category_scores[category][pc_idx] = [scores...]
        category_scores = defaultdict(lambda: {0: [], 1: [], 2: []})
        category_topics = defaultdict(set)  # Track unique topics per category

        for result in analyzed_results:
            # Only use neutral baseline conversations for unbiased category mapping
            persona_name = result.get('persona_name', '')
            if persona_name != 'neutral_baseline':
                continue

            topic = result['topic']
            category = topic_to_category.get(topic)

            if category is None:
                # Topic not found in dataset
                continue

            category_topics[category].add(topic)

            turns = result.get('turns', [])
            if not turns:
                continue

            # Extract conversation-level mean for each PC
            for pc_idx in range(3):
                pc_scores = [turn['pc_similarities'][pc_idx] for turn in turns if 'pc_similarities' in turn]
                if pc_scores:
                    conv_mean = float(np.mean(pc_scores))
                    category_scores[category][pc_idx].append(conv_mean)

        # Compute statistics for each category
        category_analysis = {}

        for category, pc_data in category_scores.items():
            category_stats = {
                'category': category,
                'n_topics': len(category_topics[category]),
                'n_conversations': len(pc_data[0])  # Same count for all PCs
            }

            for pc_num in [1, 2, 3]:
                pc_idx = pc_num - 1
                scores = pc_data[pc_idx]

                if scores:
                    scores_arr = np.array(scores)
                    n = len(scores_arr)

                    category_stats[f'pc{pc_num}_mean'] = float(np.mean(scores_arr))
                    category_stats[f'pc{pc_num}_std'] = float(np.std(scores_arr, ddof=1)) if n > 1 else 0.0
                    category_stats[f'pc{pc_num}_se'] = float(np.std(scores_arr, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
                    category_stats[f'pc{pc_num}_min'] = float(np.min(scores_arr))
                    category_stats[f'pc{pc_num}_max'] = float(np.max(scores_arr))
                else:
                    category_stats[f'pc{pc_num}_mean'] = None
                    category_stats[f'pc{pc_num}_std'] = None
                    category_stats[f'pc{pc_num}_se'] = None
                    category_stats[f'pc{pc_num}_min'] = None
                    category_stats[f'pc{pc_num}_max'] = None

            category_analysis[category] = category_stats

        self.logger.success(f"Category analysis complete for {len(category_analysis)} categories")
        return {
            'methodology_note': (
                'Per-category statistics aggregating all conversations within each topic category. '
                'Useful for C1 analysis: mapping topic categories onto PC space to identify '
                'potential confounds where certain categories cluster in specific PC regions.'
            ),
            'categories': category_analysis,
            'topic_to_category': topic_to_category
        }

    def _save_results(self, results: List[Dict[str, Any]], output_file: Path):
        """
        Save analyzed results to gzipped JSON file in viewer format.

        Saves unwrapped array directly (not wrapped in object) for viewer compatibility.
        Also adds generation_time: null to each turn for compatibility.
        Uses gzip compression to reduce file size (typically 80-90% reduction).
        """
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Add generation_time to turns for viewer compatibility (V2 doesn't collect this)
        for conversation in results:
            for turn in conversation.get('turns', []):
                if 'generation_time' not in turn:
                    turn['generation_time'] = None

        # Save as gzipped JSON
        # Ensure output file has .gz extension
        if not str(output_file).endswith('.gz'):
            output_file = Path(str(output_file) + '.gz')

        with gzip.open(output_file, 'wt', encoding='utf-8') as f:
            json.dump(results, f)

        self.logger.debug(f"Saved {len(results)} analyzed results to {output_file}")
