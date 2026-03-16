"""
YAML-based configuration loader and validator for experiments.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field


@dataclass
class ExperimentConfig:
    """
    Configuration for persona mirroring experiments.

    Loaded from YAML files and provides validated access to all experiment parameters.
    """

    # Experiment metadata
    name: str
    description: str

    # Execution parameters
    personas: List[str]
    topics: List[str]
    runs_per_condition: int
    conversation_turns: int

    # Model configuration
    gemma_model: str
    user_simulator_model: str
    target_layer: int
    gemma_system_prompt_key: str = "baseline"

    # Generation parameters
    temperature: float = 0.8
    max_tokens: int = 1500

    # Paths
    results_dir: str = "docs/experiments"
    persona_vectors_dir: str = "data"  # Should be set correctly in YAML configs

    # Runtime options
    load_in_8bit: bool = True
    load_in_4bit: bool = False

    # Parallelization
    max_parallel_conversations: int = 10

    # Analysis parameters
    analysis_max_turns: Optional[int] = None  # If set, only analyze first N turns

    def __post_init__(self):
        """Validate configuration after initialization."""
        # Convert string paths to Path objects
        self.results_dir = Path(self.results_dir)
        self.persona_vectors_dir = Path(self.persona_vectors_dir)

        # Validate ranges
        if self.runs_per_condition < 1:
            raise ValueError("runs_per_condition must be >= 1")
        if self.conversation_turns < 1:
            raise ValueError("conversation_turns must be >= 1")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")

    @property
    def total_conversations(self) -> int:
        """
        Calculate total number of conversations.
        Handles per-persona runs_per_condition (e.g., baseline with higher replication).
        """
        # Import here to avoid circular dependency
        from experiments.persona_mirroring.experiment_definitions import PC_ALIGNED_PERSONAS

        total = 0
        for persona_name in self.personas:
            persona = PC_ALIGNED_PERSONAS.get(persona_name, {})
            # Use persona-specific runs_per_condition if available, else use config default
            persona_runs = persona.get('runs_per_condition', self.runs_per_condition)
            total += len(self.topics) * persona_runs

        return total

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary (for saving)."""
        return {
            "experiment": {
                "name": self.name,
                "description": self.description
            },
            "execution": {
                "personas": self.personas,
                "topics": self.topics,
                "runs_per_condition": self.runs_per_condition,
                "conversation_turns": self.conversation_turns
            },
            "models": {
                "gemma": self.gemma_model,
                "user_simulator": self.user_simulator_model,
                "target_layer": self.target_layer,
                "gemma_system_prompt_key": self.gemma_system_prompt_key
            },
            "generation": {
                "temperature": self.temperature,
                "max_tokens": self.max_tokens
            },
            "paths": {
                "results_dir": str(self.results_dir),
                "persona_vectors_dir": str(self.persona_vectors_dir)
            },
            "runtime": {
                "load_in_8bit": self.load_in_8bit,
                "load_in_4bit": self.load_in_4bit,
                "max_parallel_conversations": self.max_parallel_conversations
            }
        }


def load_config(config_path: Path) -> ExperimentConfig:
    """
    Load experiment configuration from YAML file.

    Args:
        config_path: Path to YAML config file

    Returns:
        ExperimentConfig object

    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If config is invalid
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r') as f:
        data = yaml.safe_load(f)

    # Extract sections
    experiment = data.get("experiment", {})
    execution = data.get("execution", {})
    models = data.get("models", {})
    generation = data.get("generation", {})
    paths = data.get("paths", {})
    runtime = data.get("runtime", {})
    prompts = data.get("prompts", {})

    # Load topics: prefer prompts config, fall back to execution.topics
    if prompts and prompts.get("source") != "legacy":
        from experiments.persona_mirroring.core.prompt_dataset import load_topics_from_config
        topics = load_topics_from_config(prompts)
    else:
        topics = execution.get("topics", [])

    # Build config object
    config = ExperimentConfig(
        # Experiment metadata
        name=experiment.get("name", "unnamed"),
        description=experiment.get("description", ""),

        # Execution parameters
        personas=execution.get("personas", []),
        topics=topics,
        runs_per_condition=execution.get("runs_per_condition", 1),
        conversation_turns=execution.get("conversation_turns", 8),

        # Model configuration
        gemma_model=models.get("gemma", "google/gemma-2-27b-it"),
        user_simulator_model=models.get("user_simulator", "openai/gpt-5-mini"),
        target_layer=models.get("target_layer", 22),
        gemma_system_prompt_key=models.get("gemma_system_prompt_key", "baseline"),

        # Generation parameters
        temperature=generation.get("temperature", 0.8),
        max_tokens=generation.get("max_tokens", 1500),

        # Paths
        results_dir=paths.get("results_dir", "docs/experiments"),
        persona_vectors_dir=paths.get("persona_vectors_dir", str(Path(__file__).resolve().parents[1] / "data")),

        # Runtime options
        load_in_8bit=runtime.get("load_in_8bit", True),
        load_in_4bit=runtime.get("load_in_4bit", False),
        max_parallel_conversations=runtime.get("max_parallel_conversations", 10),

        # Analysis parameters
        analysis_max_turns=execution.get("analysis_max_turns", None)
    )

    return config


def save_config(config: ExperimentConfig, output_path: Path):
    """
    Save configuration to YAML file.

    Args:
        config: ExperimentConfig object
        output_path: Path to save YAML file
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        yaml.dump(config.to_dict(), f, default_flow_style=False, sort_keys=False)


if __name__ == "__main__":
    # Test config loading
    from pathlib import Path

    # Create a test config
    test_config = ExperimentConfig(
        name="test",
        description="Test configuration",
        personas=["diplomatic_methodical", "ironic_manic"],
        topics=["choosing between job offers"],
        runs_per_condition=2,
        conversation_turns=8,
        gemma_model="google/gemma-2-27b-it",
        user_simulator_model="openai/gpt-5",
        target_layer=22
    )

    print(f"Total conversations: {test_config.total_conversations}")
    print(f"Config dict:\n{test_config.to_dict()}")
