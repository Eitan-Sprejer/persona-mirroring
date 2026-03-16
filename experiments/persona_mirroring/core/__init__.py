"""
Core modules for persona mirroring experiment V2.
"""

from .conversation_generator import ConversationGenerator
from .activation_extractor import ActivationExtractor
from .analyzer import ResultsAnalyzer
from .pipeline import ExperimentPipeline
from .prompt_dataset import TopicDataset, load_topics_from_config, get_all_curated_topics

__all__ = [
    'ConversationGenerator',
    'ActivationExtractor',
    'ResultsAnalyzer',
    'ExperimentPipeline',
    'TopicDataset',
    'load_topics_from_config',
    'get_all_curated_topics'
]
