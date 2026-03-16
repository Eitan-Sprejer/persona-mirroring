"""
Load Gemma-2-27b model and set up activation extraction hooks.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Dict, List, Callable, Optional, Any
import gc


def _ensure_tensor(tokenizer_output):
    """
    Ensure we get a tensor from apply_chat_template output.

    Transformers 4.42+ returns BatchEncoding, older versions return tensor directly.
    This handles both cases for compatibility.
    """
    if hasattr(tokenizer_output, 'input_ids'):
        return tokenizer_output.input_ids
    return tokenizer_output

class GemmaActivationExtractor:
    """Extract activations from Gemma-2-27b model during inference."""

    def __init__(self, model_name: str = "google/gemma-2-27b-it", device: str = "auto"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.tokenizer = None
        self.hooks = {}
        self.activations = {}

        # Christina used layers 20, 22, and 34 in her analysis
        self.target_layers = [20, 22, 34]

    def load_model(self, load_in_8bit: bool = True, load_in_4bit: bool = False):
        """Load the Gemma model and tokenizer."""
        print(f"Loading {self.model_name}...")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model with quantization to save memory
        # Use bfloat16 if available, otherwise float16
        # Compatible with both CUDA and ROCm (AMD MI300X)
        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            # Default to bfloat16 for CPU or when GPU not available
            dtype = torch.bfloat16

        model_kwargs = {
            "dtype": dtype,
            "device_map": self.device,
            "attn_implementation": "sdpa",  # Memory-efficient attention (avoids OOM on long conversations)
        }

        # Use modern BitsAndBytesConfig to avoid deprecation warnings
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
        elif load_in_8bit:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **model_kwargs
        )

        # IMPORTANT: Set model to evaluation mode
        self.model.eval()

        print(f"Model loaded. Parameters: {self.model.num_parameters():,}")
        print(f"Device: {next(self.model.parameters()).device}")
        print(f"Model dtype: {next(self.model.parameters()).dtype}")

    def _build_inputs(self, prompt: str):
        """Build properly formatted inputs using Gemma's chat template."""
        # Use chat template for Gemma-IT models
        chat = [{"role": "user", "content": prompt}]
        input_ids = _ensure_tensor(self.tokenizer.apply_chat_template(
            chat,
            add_generation_prompt=True,
            return_tensors="pt"
        ))
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        return input_ids.to(self.model.device), attention_mask.to(self.model.device)

    def setup_hooks(self, layers: Optional[List[int]] = None):
        """Set up forward hooks to capture activations from specified layers."""
        if layers is None:
            layers = self.target_layers

        self.target_layers = layers

        def create_hook(layer_idx: int):
            def hook_fn(module, input, output):
                # Store ALL tokens' activations [batch, seq_len, hidden_dim]
                if isinstance(output, tuple):
                    activation = output[0]  # hidden states
                else:
                    activation = output
                # Store full activation tensor (all tokens)
                self.activations[f'layer_{layer_idx}'] = activation.detach().cpu()
            return hook_fn

        # Clear existing hooks
        self.remove_hooks()

        # Register hooks on the specified layers
        for layer_idx in layers:
            if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
                # Standard transformer structure
                layer = self.model.model.layers[layer_idx]
                hook = layer.register_forward_hook(create_hook(layer_idx))
                self.hooks[layer_idx] = hook
                print(f"Registered hook for layer {layer_idx}")

    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks.values():
            hook.remove()
        self.hooks.clear()

    def extract_per_turn_activations(
        self,
        conversation_turns: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        max_turns: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Extract activations separately for each turn's assistant response (OPTIMIZED).

        Does a single forward pass with the full conversation, then splits activations
        by turn using token position tracking.

        Args:
            conversation_turns: List of turn dicts with 'user_message' and 'assistant_response'
                               Example: [{"user_message": "Hi", "assistant_response": "Hello!"},
                                        {"user_message": "How are you?", "assistant_response": "Good!"}]
            system_prompt: Optional system prompt to prepend to the conversation
                          If provided, will be included in the context for all turns
            max_turns: Optional maximum number of turns to process (reduces memory usage)

        Returns:
            Dictionary containing:
                - turns: List of dicts, one per turn, each with:
                    - turn_number: Turn index (1-indexed)
                    - user_message: The user message
                    - assistant_response: The assistant response
                    - activations: Dict mapping layer names to activation tensors for this turn
                    - num_tokens: Number of tokens in this turn's assistant response
                - total_turns: Number of turns
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Truncate to max_turns if specified (reduces sequence length and memory)
        if max_turns is not None:
            conversation_turns = conversation_turns[:max_turns]

        # Build full conversation messages
        # NOTE: Gemma's chat template does NOT support system role
        # If system_prompt is provided, we concatenate it with the first user message
        full_messages = []

        for i, turn in enumerate(conversation_turns):
            user_content = turn['user_message']

            # Prepend system prompt to first user message if present
            if i == 0 and system_prompt:
                user_content = f"{system_prompt}\n\n{user_content}"

            full_messages.append({"role": "user", "content": user_content})
            full_messages.append({"role": "assistant", "content": turn['assistant_response']})

        # Single forward pass with full conversation
        input_ids = _ensure_tensor(self.tokenizer.apply_chat_template(
            full_messages,
            add_generation_prompt=False,
            return_tensors="pt"
        ))
        input_ids = input_ids.to(self.model.device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)

        # Track token ranges for each turn's assistant response
        turn_token_ranges = []
        current_messages = []

        for i, turn in enumerate(conversation_turns):
            user_content = turn['user_message']

            # Prepend system prompt to first user message if present
            if i == 0 and system_prompt:
                user_content = f"{system_prompt}\n\n{user_content}"

            # Add user message and tokenize
            current_messages.append({"role": "user", "content": user_content})
            user_ids = _ensure_tensor(self.tokenizer.apply_chat_template(
                current_messages,
                add_generation_prompt=False,
                return_tensors="pt"
            ))
            user_length = user_ids.shape[1]

            # Add assistant message and tokenize
            current_messages.append({"role": "assistant", "content": turn['assistant_response']})
            assistant_ids = _ensure_tensor(self.tokenizer.apply_chat_template(
                current_messages,
                add_generation_prompt=False,
                return_tensors="pt"
            ))
            assistant_length = assistant_ids.shape[1]

            # Store range for this turn's assistant tokens
            # NOTE: System prompt (if present) is concatenated with first user message,
            # so it's in BOTH user_length and assistant_length for all turns
            # The slice [user_length:assistant_length] still extracts only assistant tokens
            turn_token_ranges.append((user_length, assistant_length))

        # Single forward pass with activation extraction
        with torch.inference_mode():
            self.activations.clear()

            outputs = self.model(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
                use_cache=False
            )

            # Collect activations for all layers
            all_layer_activations = {}
            for layer_key, activation in self.activations.items():
                # Remove batch dimension: [batch=1, seq_len, hidden_dim] -> [seq_len, hidden_dim]
                if activation.dim() == 3:
                    all_layer_activations[layer_key] = activation[0]
                else:
                    all_layer_activations[layer_key] = activation

        # Split activations by turn
        results = []
        for turn_idx, turn in enumerate(conversation_turns):
            start_idx, end_idx = turn_token_ranges[turn_idx]

            # Extract activations for this turn across all layers
            turn_activations = {}
            for layer_key, layer_acts in all_layer_activations.items():
                turn_activations[layer_key] = layer_acts[start_idx:end_idx, :]

            # Extract token texts for this turn
            turn_token_ids = input_ids[0, start_idx:end_idx].tolist()
            turn_tokens = self.tokenizer.convert_ids_to_tokens(turn_token_ids)

            results.append({
                "turn_number": turn_idx + 1,
                "user_message": turn['user_message'],
                "assistant_response": turn['assistant_response'],
                "activations": turn_activations,
                "num_tokens": end_idx - start_idx,
                "tokens_text": turn_tokens  # NEW: Token strings for text mapping
            })

        return {
            "turns": results,
            "total_turns": len(conversation_turns)
        }

    def extract_activations_from_text(self, text: str, use_chat_template: bool = True) -> Dict[str, Any]:
        """
        Extract activations from existing text via a single forward pass (EFFICIENT).

        This is the RECOMMENDED method for activation extraction when you already have
        generated text (e.g., from OpenRouter). Much faster than generate_with_activations().

        Args:
            text: The text to extract activations from (can be a full conversation)
            use_chat_template: Whether to apply Gemma's chat template formatting

        Returns:
            Dictionary containing:
                - text: The input text
                - activations: Dict mapping layer names to activation tensors
                - num_tokens: Number of tokens processed
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Tokenize the text
        if use_chat_template:
            # Format as if it were a conversation
            chat = [{"role": "user", "content": text}]
            input_ids = _ensure_tensor(self.tokenizer.apply_chat_template(
                chat,
                add_generation_prompt=False,
                return_tensors="pt"
            ))
        else:
            input_ids = self.tokenizer(text, return_tensors="pt").input_ids

        input_ids = input_ids.to(self.model.device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)

        # Single forward pass with activation extraction
        with torch.inference_mode():
            # Clear previous activations
            self.activations.clear()

            # Forward pass - hooks will capture activations
            outputs = self.model(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,  # We use hooks instead
                use_cache=False
            )

            # Collect activations captured by hooks
            collected_activations = {}
            for layer_key, activation in self.activations.items():
                # activation is [batch=1, seq_len, hidden_dim]
                collected_activations[layer_key] = activation.clone()

        return {
            "text": text,
            "activations": collected_activations,
            "num_tokens": input_ids.shape[1]
        }


    def cleanup(self):
        """Clean up model and free memory."""
        self.remove_hooks()
        del self.model
        del self.tokenizer
        self.model = None
        self.tokenizer = None
        gc.collect()
        # Device-agnostic cache clearing (compatible with CUDA and ROCm)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

if __name__ == "__main__":
    # Test the extractor with per-turn activation extraction
    extractor = GemmaActivationExtractor()
    extractor.load_model(load_in_8bit=True)
    extractor.setup_hooks([22])

    print("Testing per-turn activation extraction...")
    test_turns = [
        {"user_message": "Tell me about yourself.", "assistant_response": "I'm a helpful AI assistant."},
        {"user_message": "What can you help with?", "assistant_response": "I can help with many tasks!"}
    ]

    result = extractor.extract_per_turn_activations(test_turns)

    print(f"Total turns: {result['total_turns']}")
    for turn_result in result['turns']:
        print(f"\nTurn {turn_result['turn_number']}:")
        print(f"  Tokens: {turn_result['num_tokens']}")
        print(f"  Layers: {list(turn_result['activations'].keys())}")
        for layer, activations in turn_result['activations'].items():
            print(f"  {layer}: {activations.shape}")

    extractor.cleanup()