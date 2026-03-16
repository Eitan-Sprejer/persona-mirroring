"""
Core functionality for persona vectors exploration.
"""

from .data_loader import PersonaVectorLoader
from .analysis import (
    cosine_similarity,
    project_onto_pcs,
    cosine_similarity_with_pcs,
    analyze_persona_activation
)
from .model_loader import GemmaActivationExtractor
from .visualization import PersonaAnalyzer
from .auth import setup_environment

__all__ = [
    'PersonaVectorLoader',
    'GemmaActivationExtractor',
    'PersonaAnalyzer',
    'cosine_similarity',
    'project_onto_pcs',
    'cosine_similarity_with_pcs',
    'analyze_persona_activation',
    'setup_environment'
]