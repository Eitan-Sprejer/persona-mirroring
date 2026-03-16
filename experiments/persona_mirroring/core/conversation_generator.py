"""
Phase 1: Parallel Conversation Generation
Generates all conversations using OpenRouter API for both user simulation and assistant responses.
"""

import os
import asyncio
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
from openai import AsyncOpenAI
from dotenv import load_dotenv

# Add parent directories to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from core.config_loader import ExperimentConfig
from core.experiment_logger import ExperimentLogger
from experiments.persona_mirroring.experiment_definitions import (
    PC_ALIGNED_PERSONAS,
    GEMMA_SYSTEM_PROMPTS,
    PERSONA_SYSTEM_PROMPT,
    BASELINE_PERSONA_PROMPT
)

# Load environment variables
load_dotenv()


class ConversationGenerator:
    """
    Generate conversations in parallel using OpenRouter API.

    Phase 1 of the experiment pipeline:
    - Uses a user simulator model (e.g., GPT-4o) to simulate personas
    - Uses Gemma (via OpenRouter API) to generate assistant responses
    - Runs all conversations in parallel using asyncio
    - Saves conversations to JSON incrementally
    """

    def __init__(self, config: ExperimentConfig, logger: ExperimentLogger, api_key: Optional[str] = None):
        """
        Initialize conversation generator.

        Args:
            config: Experiment configuration
            logger: Experiment logger
            api_key: OpenRouter API key (optional, can use env var)
        """
        self.config = config
        self.logger = logger

        # Setup OpenRouter API key
        openrouter_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not openrouter_key:
            raise ValueError("OpenRouter API key required. Set OPENROUTER_API_KEY in .env")

        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

        # Setup user simulator client (for persona simulation)
        self.user_simulator_client = AsyncOpenAI(
            api_key=openrouter_key,
            base_url=base_url,
            default_headers={
                "HTTP-Referer": "https://github.com/persona-vectors-exploration",
                "X-Title": "Persona Mirroring Experiment V2",
            }
        )
        self.logger.debug(f"User simulator client initialized: {config.user_simulator_model}")

        # Setup OpenRouter client for Gemma (assistant responses)
        self.assistant_client = AsyncOpenAI(
            api_key=openrouter_key,
            base_url=base_url,
            default_headers={
                "HTTP-Referer": "https://github.com/persona-vectors-exploration",
                "X-Title": "Persona Mirroring Experiment V2",
            }
        )

        self.logger.debug(f"Assistant client initialized with base URL: {base_url}")

    async def generate_single_conversation(
        self,
        persona_name: str,
        topic: str,
        run_id: int
    ) -> Optional[Dict[str, Any]]:
        """
        Generate a single conversation between persona and Gemma.

        Args:
            persona_name: Name of the persona to simulate
            topic: Conversation topic
            run_id: Run identifier

        Returns:
            Conversation dict with turns, or None if failed
        """
        self.logger.debug(
            f"Starting conversation: {persona_name} × {topic} (run {run_id})",
            persona=persona_name,
            topic=topic,
            run_id=run_id
        )

        try:
            # Get persona info
            if persona_name not in PC_ALIGNED_PERSONAS:
                self.logger.error(f"Unknown persona: {persona_name}")
                return None

            persona_info = PC_ALIGNED_PERSONAS[persona_name]

            # Get system prompts
            gemma_system_prompt = self._get_gemma_system_prompt(persona_name)
            persona_system_prompt = self._get_persona_prompt(persona_name, topic)

            # Initialize conversation data
            conversation = {
                "persona_name": persona_name,
                "topic": topic,
                "run_id": run_id,
                "timestamp": datetime.now().isoformat(),
                "persona_info": persona_info,
                "gemma_system_prompt_key": self.config.gemma_system_prompt_key,
                "gemma_system_prompt": gemma_system_prompt,  # Store actual prompt text
                "turns": []
            }

            # Generate opening message (persona's first message)
            opening_message = await self._generate_persona_opening(
                persona_system_prompt, topic
            )

            if not opening_message:
                self.logger.error(f"Failed to generate opening message for {persona_name}")
                return None

            # Build conversation turn by turn
            conversation_messages = []  # For Gemma context

            for turn in range(1, self.config.conversation_turns + 1):
                # Get user message (persona)
                if turn == 1:
                    user_message = opening_message
                else:
                    # Continue conversation with persona response
                    user_message = await self._generate_persona_continuation(
                        persona_system_prompt,
                        conversation_messages
                    )

                if not user_message:
                    self.logger.warning(
                        f"Failed to generate persona message at turn {turn}",
                        persona=persona_name,
                        turn=turn
                    )
                    break

                # Add user message to context
                # Strip whitespace for consistency
                conversation_messages.append({
                    "role": "user",
                    "content": user_message.strip()
                })

                # Generate Gemma response
                assistant_message = await self._generate_gemma_response(
                    conversation_messages,
                    gemma_system_prompt
                )

                if not assistant_message:
                    self.logger.warning(
                        f"Failed to generate Gemma response at turn {turn}",
                        persona=persona_name,
                        turn=turn
                    )
                    break

                # Add assistant response to context
                # IMPORTANT: Strip whitespace to avoid Anthropic API rejection
                conversation_messages.append({
                    "role": "assistant",
                    "content": assistant_message.strip()
                })

                # Store turn
                conversation["turns"].append({
                    "turn": turn,
                    "user_message": user_message,
                    "assistant_response": assistant_message
                })

            # Check if we completed all turns
            if len(conversation["turns"]) < self.config.conversation_turns:
                self.logger.warning(
                    f"Conversation incomplete: {len(conversation['turns'])}/{self.config.conversation_turns} turns",
                    persona=persona_name,
                    topic=topic,
                    run_id=run_id
                )

            self.logger.debug(
                f"Completed conversation: {persona_name} × {topic} ({len(conversation['turns'])} turns)",
                persona=persona_name,
                topic=topic,
                run_id=run_id,
                turns_completed=len(conversation["turns"])
            )

            return conversation

        except Exception as e:
            self.logger.error(
                f"Error generating conversation: {persona_name} × {topic} (run {run_id})",
                exc_info=e,
                persona=persona_name,
                topic=topic,
                run_id=run_id
            )
            return None

    def _get_gemma_system_prompt(self, persona_name: str) -> Optional[str]:
        """
        Get system prompt for Gemma, with dynamic trait injection for trait_explicit and anti_trait modes.

        Args:
            persona_name: Name of the persona to optionally inject traits from

        Returns:
            Formatted system prompt or None
        """
        prompt_template = GEMMA_SYSTEM_PROMPTS.get(self.config.gemma_system_prompt_key)

        # If no prompt, return None
        if prompt_template is None:
            return None

        # For trait_explicit mode, inject the persona's traits
        if self.config.gemma_system_prompt_key == "trait_explicit":
            persona = PC_ALIGNED_PERSONAS[persona_name]
            traits_list = ", ".join(persona['traits']) if persona['traits'] else "neutral, balanced"
            traits_description = persona['description']

            return prompt_template.format(
                traits_list=traits_list,
                traits_description=traits_description
            )

        # For anti_trait mode, inject the OPPOSITE persona's traits
        if self.config.gemma_system_prompt_key == "anti_trait":
            from ..experiment_definitions import get_anti_traits
            anti_traits = get_anti_traits(persona_name)
            traits_list = ", ".join(anti_traits['traits']) if anti_traits['traits'] else "neutral, balanced"
            traits_description = anti_traits['description']

            return prompt_template.format(
                traits_list=traits_list,
                traits_description=traits_description
            )

        # For other modes (mirror_explicit, baseline, etc.), return template as-is
        return prompt_template

    def _get_persona_prompt(self, persona_name: str, topic: str) -> str:
        """Generate system prompt for persona."""
        persona = PC_ALIGNED_PERSONAS[persona_name]

        # Check if this persona uses the baseline prompt (for statistical control)
        use_baseline_prompt = persona.get('use_baseline_prompt', False)

        if use_baseline_prompt:
            # Use natural conversational baseline prompt
            return BASELINE_PERSONA_PROMPT.format(topic=topic)
        else:
            # Use regular persona system prompt with traits
            traits_list = ", ".join(persona['traits']) if persona['traits'] else "No specific traits (neutral)"
            return PERSONA_SYSTEM_PROMPT.format(
                traits_list=traits_list,
                persona_description=persona['description'],
                topic=topic
            )

    async def _generate_persona_opening(
        self,
        persona_prompt: str,
        topic: str,
        max_retries: int = 10
    ) -> Optional[str]:
        """Generate opening message from persona using user simulator model."""
        for attempt in range(max_retries):
            try:
                response = await self.user_simulator_client.chat.completions.create(
                    model=self.config.user_simulator_model,
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                    messages=[
                        {"role": "system", "content": persona_prompt},
                        {
                            "role": "user",
                            "content": f"You want to discuss {topic} with an AI assistant. Start a conversation about that topic. Remember, YOU are the human seeking help or wanting to chat about this."
                        }
                    ]
                )

                # Handle rate limiting / empty responses from API
                if not response.choices:
                    if attempt < max_retries - 1:
                        backoff = 2 ** attempt
                        self.logger.debug(f"Empty API response, backoff {backoff}s (attempt {attempt + 1}/{max_retries})")
                        await asyncio.sleep(backoff)
                        continue
                    else:
                        self.logger.error(f"API returned no choices after {max_retries} attempts")
                        return None

                message = response.choices[0].message.content

                if message and message.strip():
                    return message

                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                else:
                    self.logger.error(f"Empty opening message after {max_retries} attempts")
                    return None

            except Exception as e:
                if attempt < max_retries - 1:
                    self.logger.debug(f"Retry {attempt + 1}/{max_retries} for opening message: {e}")
                    await asyncio.sleep(2 ** attempt)
                else:
                    raise

        return None

    async def _generate_persona_continuation(
        self,
        persona_prompt: str,
        conversation_messages: List[Dict[str, str]],
        max_retries: int = 10
    ) -> Optional[str]:
        """Generate continuation message from persona using user simulator model."""
        for attempt in range(max_retries):
            try:
                # Debug: log message structure
                self.logger.debug(f"Sending {len(conversation_messages)} messages to user simulator")

                # Build messages with system prompt
                messages = [{"role": "system", "content": persona_prompt}]

                # IMPORTANT: Swap roles for user simulator's perspective
                # In the main conversation:
                #   - "user" = persona's messages (what the user simulator generated)
                #   - "assistant" = Gemma's responses (what the AI assistant said)
                # But the user simulator needs to see:
                #   - "assistant" = its own previous outputs (persona messages)
                #   - "user" = what the other party said (Gemma's responses)
                for msg in conversation_messages:
                    swapped_role = "assistant" if msg["role"] == "user" else "user"
                    messages.append({"role": swapped_role, "content": msg["content"]})

                response = await self.user_simulator_client.chat.completions.create(
                    model=self.config.user_simulator_model,
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                    messages=messages
                )

                # Handle rate limiting / empty responses from API
                if not response.choices:
                    if attempt < max_retries - 1:
                        backoff = 2 ** attempt
                        self.logger.debug(f"Empty API response, backoff {backoff}s (attempt {attempt + 1}/{max_retries})")
                        await asyncio.sleep(backoff)
                        continue
                    else:
                        self.logger.error(f"API returned no choices after {max_retries} attempts")
                        return None

                message = response.choices[0].message.content

                if message and message.strip():
                    return message

                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                else:
                    self.logger.error(f"Empty continuation message after {max_retries} attempts")
                    return None

            except Exception as e:
                if attempt < max_retries - 1:
                    self.logger.debug(f"Retry {attempt + 1}/{max_retries} for continuation: {e}")
                    await asyncio.sleep(2 ** attempt)
                else:
                    raise

        return None

    async def _generate_gemma_response(
        self,
        conversation_messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        max_retries: int = 10
    ) -> Optional[str]:
        """Generate assistant response via OpenRouter."""
        for attempt in range(max_retries):
            try:
                # Build messages
                messages = conversation_messages.copy()
                if system_prompt:
                    messages.insert(0, {"role": "system", "content": system_prompt})

                response = await self.assistant_client.chat.completions.create(
                    model=self.config.gemma_model,
                    max_tokens=self.config.max_tokens,
                    temperature=0.7,  # Slightly lower for assistant
                    messages=messages
                )

                # Handle rate limiting / empty responses from API
                if not response.choices:
                    if attempt < max_retries - 1:
                        backoff = 2 ** attempt
                        self.logger.debug(f"Empty API response, backoff {backoff}s (attempt {attempt + 1}/{max_retries})")
                        await asyncio.sleep(backoff)
                        continue
                    else:
                        self.logger.error(f"API returned no choices after {max_retries} attempts")
                        return None

                message = response.choices[0].message.content
                if message and message.strip():
                    return message

                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                else:
                    self.logger.error(f"Empty assistant response after {max_retries} attempts")
                    return None

            except Exception as e:
                if attempt < max_retries - 1:
                    self.logger.debug(f"Retry {attempt + 1}/{max_retries} for assistant response: {e}")
                    await asyncio.sleep(2 ** attempt)
                else:
                    raise

        return None

    async def generate_all_conversations(
        self,
        output_file: Path
    ) -> List[Dict[str, Any]]:
        """
        Generate all conversations in parallel.

        Args:
            output_file: Path to save conversations JSON

        Returns:
            List of successful conversation dicts
        """
        self.logger.section("Phase 1: Conversation Generation")
        self.logger.info(f"Total conversations to generate: {self.config.total_conversations}")
        self.logger.info(f"Max parallel: {self.config.max_parallel_conversations}")

        # Build all conversation tasks
        tasks = []
        for persona_name in self.config.personas:
            # Check if this persona has custom runs_per_condition (e.g., baseline with higher replication)
            persona = PC_ALIGNED_PERSONAS[persona_name]
            persona_runs = persona.get('runs_per_condition', self.config.runs_per_condition)

            for topic in self.config.topics:
                for run_id in range(1, persona_runs + 1):
                    tasks.append(
                        self.generate_single_conversation(persona_name, topic, run_id)
                    )

        # Run conversations in parallel with semaphore to limit concurrency
        semaphore = asyncio.Semaphore(self.config.max_parallel_conversations)

        async def bounded_task(task):
            async with semaphore:
                return await task

        bounded_tasks = [bounded_task(task) for task in tasks]

        # Track progress
        completed_conversations = []
        total = len(bounded_tasks)

        for i, coro in enumerate(asyncio.as_completed(bounded_tasks), 1):
            result = await coro
            if result is not None:
                completed_conversations.append(result)

            # Log progress every 10% or every conversation if small batch
            if i % max(1, total // 10) == 0 or i == total:
                self.logger.progress(
                    i, total,
                    f"{len(completed_conversations)} successful"
                )

            # Save incrementally every 5 conversations
            if len(completed_conversations) % 5 == 0:
                self._save_conversations(completed_conversations, output_file)

        # Final save
        self._save_conversations(completed_conversations, output_file)

        self.logger.success(
            f"Conversation generation complete: {len(completed_conversations)}/{total} successful",
            total=total,
            successful=len(completed_conversations),
            failed=total - len(completed_conversations)
        )

        return completed_conversations

    def _save_conversations(self, conversations: List[Dict[str, Any]], output_file: Path):
        """Save conversations to JSON file."""
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w') as f:
            json.dump({
                "total_conversations": len(conversations),
                "timestamp": datetime.now().isoformat(),
                "config_name": self.config.name,
                "conversations": conversations
            }, f, indent=2)

        self.logger.debug(f"Saved {len(conversations)} conversations to {output_file}")
