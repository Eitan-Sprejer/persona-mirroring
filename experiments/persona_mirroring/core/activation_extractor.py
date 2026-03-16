"""
Phase 2: Batch Activation Extraction
Extracts activations from all conversations using local Gemma model.
"""

import pickle
import torch
import gc
import time
from pathlib import Path
from typing import Dict, List, Any
import sys

# Add parent directories to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from core.config_loader import ExperimentConfig
from core.experiment_logger import ExperimentLogger
from core.model_loader import GemmaActivationExtractor


class ActivationExtractor:
    """
    Extract activations from conversations using local Gemma model.

    Phase 2 of the experiment pipeline:
    - Loads local Gemma model with quantization
    - Processes conversations in batch
    - Extracts per-turn activations
    - Saves activations to pickle file incrementally
    """

    def __init__(self, config: ExperimentConfig, logger: ExperimentLogger):
        """
        Initialize activation extractor.

        Args:
            config: Experiment configuration
            logger: Experiment logger
        """
        self.config = config
        self.logger = logger
        self.gemma_extractor = None

    def setup_gemma(self):
        """Initialize Gemma model and setup hooks."""
        self.logger.info(f"Loading {self.config.gemma_model}...")

        # Initialize Gemma activation extractor
        self.gemma_extractor = GemmaActivationExtractor(
            model_name=self.config.gemma_model
        )

        # Load model with quantization
        self.gemma_extractor.load_model(
            load_in_8bit=self.config.load_in_8bit,
            load_in_4bit=self.config.load_in_4bit
        )

        # Setup hooks for target layer
        self.gemma_extractor.setup_hooks([self.config.target_layer])

        self.logger.success("Gemma model loaded and hooks setup")

    def extract_conversation_activations(
        self,
        conversation: Dict[str, Any],
        max_retries: int = 3,
        retry_delay: float = 2.0
    ) -> Dict[str, Any]:
        """
        Extract activations for a single conversation with retry logic for OOM errors.

        Args:
            conversation: Conversation dict with turns
            max_retries: Maximum number of retry attempts for OOM errors
            retry_delay: Seconds to wait between retries

        Returns:
            Dict with conversation metadata and activation data
        """
        if not self.gemma_extractor:
            raise RuntimeError("Gemma model not loaded. Call setup_gemma() first.")

        last_error = None

        for attempt in range(max_retries):
            try:
                # Get system prompt if present
                system_prompt = conversation.get('gemma_system_prompt', None)

                # Extract per-turn activations (with system prompt context)
                # Truncate at extraction time to reduce memory (analysis only uses first N turns anyway)
                result = self.gemma_extractor.extract_per_turn_activations(
                    conversation['turns'],
                    system_prompt=system_prompt,
                    max_turns=self.config.analysis_max_turns
                )

                layer_key = f'layer_{self.config.target_layer}'

                # Process each turn's activations
                activation_data = []
                for turn_result in result['turns']:
                    turn_num = turn_result['turn_number']

                    # Get activations for this turn
                    if layer_key not in turn_result['activations']:
                        self.logger.warning(
                            f"No activations for {layer_key} in turn {turn_num}",
                            persona=conversation['persona_name'],
                            turn=turn_num
                        )
                        continue

                    turn_activations = turn_result['activations'][layer_key]
                    num_tokens = turn_result['num_tokens']

                    # Mean-pool across tokens (keep for backward compatibility)
                    mean_activation = turn_activations.mean(dim=0)  # [hidden_dim]

                    # Get per-token activations [num_tokens, hidden_dim]
                    token_activations = turn_activations.detach().float().cpu().numpy()

                    # Get token texts
                    tokens_text = turn_result.get('tokens_text', [])

                    # Segment assistant response into sentences
                    assistant_response = turn_result['assistant_response']
                    sentence_texts = self._segment_sentences(assistant_response)

                    # Compute sentence-level activations and boundaries
                    sentence_activations, sentence_boundaries = self._compute_sentence_activations(
                        turn_activations,
                        tokens_text,
                        sentence_texts,
                        assistant_response
                    )

                    # Store activation data
                    activation_data.append({
                        "turn": turn_num,
                        "num_tokens": num_tokens,
                        "activation": mean_activation.detach().float().cpu().numpy(),  # Keep for backward compat
                        # "token_activations": token_activations,  # NEW: [num_tokens, hidden_dim]
                        "tokens_text": tokens_text,  # NEW: Token strings
                        "sentence_activations": sentence_activations,  # NEW: [num_sentences, hidden_dim]
                        "sentence_boundaries": sentence_boundaries,  # NEW: [(start_idx, end_idx), ...]
                        "sentence_texts": sentence_texts  # NEW: Sentence strings
                    })

                return {
                    "persona_name": conversation['persona_name'],
                    "topic": conversation['topic'],
                    "run_id": conversation['run_id'],
                    "timestamp": conversation['timestamp'],
                    "activation_data": activation_data
                }

            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                # Check if it's a memory-related error
                is_oom = (
                    isinstance(e, torch.cuda.OutOfMemoryError) or
                    "out of memory" in str(e).lower() or
                    "CUDA" in str(e) and "memory" in str(e).lower()
                )

                if is_oom and attempt < max_retries - 1:
                    self.logger.warning(
                        f"OOM error on attempt {attempt + 1}/{max_retries}, cleaning up and retrying...",
                        persona=conversation.get('persona_name'),
                        topic=conversation.get('topic')
                    )

                    # Aggressive memory cleanup
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                    gc.collect()

                    # Wait for memory to settle
                    time.sleep(retry_delay)
                    last_error = e
                    continue
                else:
                    # Not OOM or max retries exhausted
                    self.logger.error(
                        f"Error extracting activations (attempt {attempt + 1}/{max_retries})",
                        exc_info=e,
                        persona=conversation.get('persona_name'),
                        topic=conversation.get('topic')
                    )
                    return None

            except Exception as e:
                # Non-memory errors: fail immediately without retry
                self.logger.error(
                    f"Error extracting activations for conversation",
                    exc_info=e,
                    persona=conversation.get('persona_name'),
                    topic=conversation.get('topic')
                )
                return None

        # Should not reach here, but just in case
        self.logger.error(
            f"Max retries ({max_retries}) exhausted for conversation",
            persona=conversation.get('persona_name'),
            topic=conversation.get('topic')
        )
        return None

    def extract_all_activations(
        self,
        conversations: List[Dict[str, Any]],
        output_file: Path
    ) -> List[Dict[str, Any]]:
        """
        Extract activations from all conversations.

        Args:
            conversations: List of conversation dicts
            output_file: Path to save activations pickle

        Returns:
            List of activation results
        """
        self.logger.section("Phase 2: Activation Extraction")
        self.logger.info(f"Processing {len(conversations)} conversations")

        # Setup Gemma model
        self.setup_gemma()

        activation_results = []
        total = len(conversations)

        for i, conversation in enumerate(conversations, 1):
            self.logger.debug(
                f"Extracting activations {i}/{total}",
                persona=conversation['persona_name'],
                topic=conversation['topic'],
                run_id=conversation['run_id']
            )

            result = self.extract_conversation_activations(conversation)

            if result is not None:
                activation_results.append(result)

            # Log progress
            if i % max(1, total // 10) == 0 or i == total:
                self.logger.progress(
                    i, total,
                    f"{len(activation_results)} successful"
                )

            # Save incrementally every 5 conversations
            if len(activation_results) % 5 == 0:
                self._save_activations(activation_results, output_file)

            # Aggressive GPU memory cleanup
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                gc.collect()

        # Final save
        self._save_activations(activation_results, output_file)

        self.logger.success(
            f"Activation extraction complete: {len(activation_results)}/{total} successful",
            total=total,
            successful=len(activation_results),
            failed=total - len(activation_results)
        )

        # Cleanup
        self.cleanup()

        return activation_results

    def _save_activations(self, activations: List[Dict[str, Any]], output_file: Path):
        """Save activations to pickle file."""
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'wb') as f:
            pickle.dump(activations, f)

        self.logger.debug(f"Saved {len(activations)} activation results to {output_file}")

    def _segment_sentences(self, text: str) -> List[str]:
        """
        Simple rule-based sentence segmentation.

        Args:
            text: Input text to segment

        Returns:
            List of sentence strings
        """
        import re

        # Simple sentence boundary detection: split on .!? followed by space or end
        sentence_pattern = r'[.!?]+[\s]+'

        # Split while keeping the delimiters
        parts = re.split(f'({sentence_pattern})', text)

        # Reconstruct sentences by combining text with their terminators
        sentences = []
        current_sentence = ""

        for i, part in enumerate(parts):
            if re.match(sentence_pattern, part):
                # This is a delimiter, add it to current sentence
                current_sentence += part.strip()
                if current_sentence:
                    sentences.append(current_sentence)
                    current_sentence = ""
            else:
                # This is text content
                current_sentence += part

        # Add remaining text as last sentence if non-empty
        if current_sentence.strip():
            sentences.append(current_sentence.strip())

        # Fallback: if no sentences detected, return the whole text
        if not sentences:
            sentences = [text]

        return sentences

    def _compute_sentence_activations(
        self,
        token_activations: torch.Tensor,
        tokens_text: List[str],
        sentence_texts: List[str],
        assistant_response: str
    ):
        """
        Compute sentence-level activations by mapping sentences to token ranges.

        Args:
            token_activations: Token activations [num_tokens, hidden_dim]
            tokens_text: List of token strings
            sentence_texts: List of sentence strings
            assistant_response: Full assistant response text

        Returns:
            Tuple of (sentence_activations, sentence_boundaries)
                - sentence_activations: np.ndarray [num_sentences, hidden_dim]
                - sentence_boundaries: List of (start_idx, end_idx) tuples
        """
        import numpy as np

        # Reconstruct text from tokens to find boundaries
        # Note: This is approximate due to tokenizer artifacts
        reconstructed_text = "".join(tokens_text).replace("▁", " ")

        sentence_activations = []
        sentence_boundaries = []

        current_char_pos = 0
        current_token_idx = 0

        for sentence in sentence_texts:
            # Find approximate token range for this sentence
            sentence_start_token = current_token_idx
            sentence_length = len(sentence)

            # Advance through tokens until we cover the sentence
            chars_covered = 0
            while current_token_idx < len(tokens_text) and chars_covered < sentence_length:
                token = tokens_text[current_token_idx].replace("▁", " ")
                chars_covered += len(token)
                current_token_idx += 1

            sentence_end_token = current_token_idx

            # Extract activations for this sentence's token range
            if sentence_start_token < len(token_activations):
                sentence_token_acts = token_activations[sentence_start_token:sentence_end_token]

                # Mean-pool across tokens in this sentence
                if len(sentence_token_acts) > 0:
                    sentence_act = sentence_token_acts.mean(dim=0).detach().float().cpu().numpy()
                else:
                    # Fallback: use mean of all activations
                    sentence_act = token_activations.mean(dim=0).detach().float().cpu().numpy()

                sentence_activations.append(sentence_act)
                sentence_boundaries.append((sentence_start_token, sentence_end_token))

        # Convert to numpy array
        if sentence_activations:
            sentence_activations = np.stack(sentence_activations)
        else:
            # Fallback: single sentence with mean activation
            sentence_activations = token_activations.mean(dim=0).detach().float().cpu().numpy().reshape(1, -1)
            sentence_boundaries = [(0, len(tokens_text))]

        return sentence_activations, sentence_boundaries

    def cleanup(self):
        """Clean up Gemma model and free memory."""
        if self.gemma_extractor:
            self.logger.info("Cleaning up Gemma model...")
            self.gemma_extractor.cleanup()
            self.gemma_extractor = None

            # Additional cleanup
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                gc.collect()

            self.logger.debug("Gemma model cleaned up")
