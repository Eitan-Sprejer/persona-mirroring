"""
Conversation topic dataset loader for persona mirroring experiments.

Loads curated conversation topics from JSON, with optional filtering by category
and sampling capabilities.
"""

import json
import random
from pathlib import Path
from typing import List, Optional, Dict, Any


# Default path to conversation topics JSON
DEFAULT_TOPICS_PATH = Path(__file__).parent.parent / "data" / "conversation_topics.json"


class TopicDataset:
    """
    Loader for curated conversation topics.

    Supports:
    - Loading all topics or filtering by category
    - Sampling N topics per category
    - Random sampling with seed for reproducibility
    """

    def __init__(self, topics_path: Optional[Path] = None):
        """
        Initialize the topic dataset.

        Args:
            topics_path: Path to JSON file. Defaults to data/conversation_topics.json
        """
        self.topics_path = topics_path or DEFAULT_TOPICS_PATH
        self._data: Optional[Dict[str, Any]] = None

    @property
    def data(self) -> Dict[str, Any]:
        """Lazy load the topics data."""
        if self._data is None:
            self._load()
        return self._data

    def _load(self):
        """Load topics from JSON file."""
        if not self.topics_path.exists():
            raise FileNotFoundError(f"Topics file not found: {self.topics_path}")

        with open(self.topics_path, 'r') as f:
            self._data = json.load(f)

    @property
    def categories(self) -> List[str]:
        """Get list of available category IDs."""
        return [cat["id"] for cat in self.data["categories"]]

    @property
    def category_info(self) -> Dict[str, Dict[str, str]]:
        """Get category metadata (id -> {name, description})."""
        return {
            cat["id"]: {"name": cat["name"], "description": cat["description"]}
            for cat in self.data["categories"]
        }

    def _extract_topic_name(self, topic) -> str:
        """Extract topic name, handling both old (string) and new (object) formats."""
        if isinstance(topic, dict):
            return topic.get("name", str(topic))
        return str(topic)

    def get_topics_by_category(self, category_id: str) -> List[str]:
        """
        Get all topics for a specific category.

        Args:
            category_id: Category identifier (e.g., "philosophy", "relationships")

        Returns:
            List of topic strings

        Raises:
            ValueError: If category_id not found
        """
        for cat in self.data["categories"]:
            if cat["id"] == category_id:
                return [self._extract_topic_name(t) for t in cat["topics"]]

        raise ValueError(f"Category '{category_id}' not found. Available: {self.categories}")

    def get_all_topics(self) -> List[str]:
        """Get all topics from all categories as a flat list."""
        topics = []
        for cat in self.data["categories"]:
            topics.extend([self._extract_topic_name(t) for t in cat["topics"]])
        return topics

    def get_topics_with_metadata(self) -> List[Dict[str, str]]:
        """
        Get all topics with their category metadata.

        Returns:
            List of dicts with keys: topic, short_name, category_id, category_name
        """
        result = []
        for cat in self.data["categories"]:
            for topic in cat["topics"]:
                topic_name = self._extract_topic_name(topic)
                short_name = topic.get("short_name", topic_name) if isinstance(topic, dict) else topic_name
                result.append({
                    "topic": topic_name,
                    "short_name": short_name,
                    "category_id": cat["id"],
                    "category_name": cat["name"]
                })
        return result

    def get_topic_short_names(self) -> Dict[str, str]:
        """
        Get mapping from full topic name to short name.

        Returns:
            Dict mapping topic name -> short_name
        """
        result = {}
        for cat in self.data["categories"]:
            for topic in cat["topics"]:
                topic_name = self._extract_topic_name(topic)
                short_name = topic.get("short_name", topic_name) if isinstance(topic, dict) else topic_name
                result[topic_name] = short_name
        return result

    def sample_topics(
        self,
        categories: Optional[List[str]] = None,
        n_per_category: Optional[int] = None,
        total_n: Optional[int] = None,
        seed: Optional[int] = None
    ) -> List[str]:
        """
        Sample topics with various strategies.

        Args:
            categories: List of category IDs to include. None = all categories.
            n_per_category: Sample N topics from each category. None = all topics.
            total_n: Total number of topics to sample (across all categories).
                     Mutually exclusive with n_per_category.
            seed: Random seed for reproducibility.

        Returns:
            List of sampled topic strings

        Raises:
            ValueError: If both n_per_category and total_n specified
        """
        if n_per_category is not None and total_n is not None:
            raise ValueError("Cannot specify both n_per_category and total_n")

        if seed is not None:
            random.seed(seed)

        # Filter categories
        cats_to_use = categories or self.categories

        # Validate categories
        invalid_cats = set(cats_to_use) - set(self.categories)
        if invalid_cats:
            raise ValueError(f"Invalid categories: {invalid_cats}. Available: {self.categories}")

        # Collect topics
        if n_per_category is not None:
            # Sample N from each category
            topics = []
            for cat_id in cats_to_use:
                cat_topics = self.get_topics_by_category(cat_id)
                n = min(n_per_category, len(cat_topics))
                topics.extend(random.sample(cat_topics, n))
        else:
            # Get all topics from selected categories
            topics = []
            for cat_id in cats_to_use:
                topics.extend(self.get_topics_by_category(cat_id))

        # Apply total_n limit if specified
        if total_n is not None and total_n < len(topics):
            topics = random.sample(topics, total_n)

        return topics


def load_topics_from_config(prompts_config: Dict[str, Any]) -> List[str]:
    """
    Load topics based on a prompts config section from YAML.

    Expected config format:
        prompts:
          source: "curated"  # or "legacy" or "manual"
          categories: ["philosophy", "relationships"]  # optional, default all
          n_per_category: 5  # optional
          total_n: 100  # optional
          seed: 42  # optional
          manual_topics:  # only if source is "manual"
            - "topic 1"
            - "topic 2"

    Args:
        prompts_config: Dict from YAML prompts section

    Returns:
        List of topic strings
    """
    source = prompts_config.get("source", "curated")

    if source == "manual":
        # Use manually specified topics
        return prompts_config.get("manual_topics", [])

    if source == "legacy":
        # Return empty - let the config_loader fall back to execution.topics
        return []

    if source == "curated":
        dataset = TopicDataset()
        return dataset.sample_topics(
            categories=prompts_config.get("categories"),
            n_per_category=prompts_config.get("n_per_category"),
            total_n=prompts_config.get("total_n"),
            seed=prompts_config.get("seed")
        )

    raise ValueError(f"Unknown prompts source: {source}. Use 'curated', 'legacy', or 'manual'")


# Convenience function for quick access
def get_all_curated_topics() -> List[str]:
    """Get all curated topics as a flat list."""
    return TopicDataset().get_all_topics()


if __name__ == "__main__":
    # Test the loader
    dataset = TopicDataset()

    print(f"Available categories: {dataset.categories}")
    print(f"\nTotal topics: {len(dataset.get_all_topics())}")

    print("\n--- Sample: 2 topics per category ---")
    sample = dataset.sample_topics(n_per_category=2, seed=42)
    for topic in sample[:10]:
        print(f"  - {topic}")
    print(f"  ... ({len(sample)} total)")

    print("\n--- Sample: Philosophy + Relationships only ---")
    sample = dataset.sample_topics(categories=["philosophy", "relationships"])
    print(f"  {len(sample)} topics")

    print("\n--- Sample: 10 random topics ---")
    sample = dataset.sample_topics(total_n=10, seed=42)
    for topic in sample:
        print(f"  - {topic}")
