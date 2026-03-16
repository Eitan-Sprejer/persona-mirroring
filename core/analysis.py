"""
Analysis functions for persona vector operations.
"""

import torch
import numpy as np
from typing import Dict, Any
from .data_loader import PersonaVectorLoader


def cosine_similarity(vec1: torch.Tensor, vec2: torch.Tensor) -> float:
    """Calculate cosine similarity between two vectors."""
    # Ensure both vectors have the same dtype and are detached
    vec1 = vec1.detach().float()
    vec2 = vec2.detach().float()

    norm1 = vec1.norm(dim=-1, keepdim=True)
    norm2 = vec2.norm(dim=-1, keepdim=True)
    if norm1.item() == 0 or norm2.item() == 0:
        return 0.0
    vec1_norm = vec1 / norm1
    vec2_norm = vec2 / norm2
    return torch.dot(vec1_norm.flatten(), vec2_norm.flatten()).item()


def project_onto_pcs(activation: torch.Tensor, pca_model: Dict[str, Any],
                    n_components: int = 5) -> np.ndarray:
    """Project activation onto principal components."""
    # Ensure we're working with float32 and detached tensors
    activation_float = activation.detach().float()

    # Scale the activation using the fitted scaler
    scaler = pca_model['scaler']
    activation_scaled = scaler.transform(activation_float.reshape(1, -1).numpy())

    # Project onto PCs
    pca = pca_model['pca']
    projections = pca.transform(activation_scaled)

    return projections[0, :n_components]


def cosine_similarity_with_pcs(activation: torch.Tensor, pca_model: Dict[str, Any],
                             n_components: int = 5) -> np.ndarray:
    """
    Calculate cosine similarity with PC directions (bounded -1 to 1).

    Uses the relationship: cos_sim[i] = projection[i] / ||x_centered||
    where projections come from pca.transform() and x_centered is the
    activation after scaling and centering.
    """
    # Get projections using the correct transformation pipeline
    projections = project_onto_pcs(activation, pca_model, n_components)

    # Calculate ||x_centered|| to convert projections to cosine similarities
    # Apply same transformation: scale then center
    activation_float = activation.detach().float().numpy().reshape(1, -1)

    scaler = pca_model['scaler']
    activation_scaled = scaler.transform(activation_float)

    pca = pca_model['pca']
    activation_centered = activation_scaled - pca.mean_.reshape(1, -1)
    norm_centered = np.linalg.norm(activation_centered)

    # Safety check: avoid division by zero (extremely unlikely with high-dim activations)
    if norm_centered < 1e-10:
        raise ValueError(f"Activation norm too small ({norm_centered:.2e}). Possible zero vector.")

    # Convert projections to cosine similarities
    # projection[i] = (x_centered · pc_i), so cos_sim[i] = projection[i] / ||x_centered||
    similarities = projections / norm_centered

    return similarities


def compute_all_trait_similarities(
    activation: torch.Tensor,
    trait_vectors: Dict[str, torch.Tensor],
    layer: int = 22
) -> Dict[str, float]:
    """
    Calculate cosine similarity with all trait vectors.

    Args:
        activation: Activation vector to analyze
        trait_vectors: Dictionary of trait name -> trait vector
        layer: Layer index to extract from multi-layer vectors

    Returns:
        Dictionary mapping trait name to cosine similarity (bounded -1 to 1)
    """
    trait_similarities = {}

    for trait_name, trait_vector in trait_vectors.items():
        # Handle multi-layer vectors
        if len(trait_vector.shape) > 1:
            trait_layer_vec = trait_vector[layer] if trait_vector.shape[0] > layer else trait_vector[-1]
        else:
            trait_layer_vec = trait_vector

        similarity = cosine_similarity(activation, trait_layer_vec)
        trait_similarities[trait_name] = similarity

    return trait_similarities


def compute_all_trait_projections(
    activation: torch.Tensor,
    trait_vectors: Dict[str, torch.Tensor],
    layer: int = 22
) -> Dict[str, float]:
    """
    Calculate raw projection magnitude onto all trait vectors.

    Projection = dot product without normalization. This measures how much
    the activation aligns with the trait direction in terms of magnitude.

    Args:
        activation: Activation vector to analyze
        trait_vectors: Dictionary of trait name -> trait vector
        layer: Layer index to extract from multi-layer vectors

    Returns:
        Dictionary mapping trait name to projection magnitude (unbounded)
    """
    trait_projections = {}

    # Ensure activation is float and detached
    activation_float = activation.detach().float()

    for trait_name, trait_vector in trait_vectors.items():
        # Handle multi-layer vectors
        if len(trait_vector.shape) > 1:
            trait_layer_vec = trait_vector[layer] if trait_vector.shape[0] > layer else trait_vector[-1]
        else:
            trait_layer_vec = trait_vector

        # Ensure trait vector is float and detached
        trait_layer_vec = trait_layer_vec.detach().float()

        # Raw dot product (projection magnitude)
        projection = torch.dot(activation_float.flatten(), trait_layer_vec.flatten()).item()
        trait_projections[trait_name] = projection

    return trait_projections


def analyze_activation_sequence(
    activations: torch.Tensor,
    pca_model: Dict[str, Any],
    n_components: int = 5
) -> np.ndarray:
    """
    Compute PC similarities for a sequence of activations (e.g., per token or per sentence).

    Args:
        activations: Activation sequence tensor [seq_len, hidden_dim]
        pca_model: PCA model dict with 'pca' and 'scaler'
        n_components: Number of PCs to compute similarities for

    Returns:
        Array of shape [seq_len, n_components] with PC similarities for each element
    """
    # Ensure we're working with 2D tensor [seq_len, hidden_dim]
    if activations.dim() == 1:
        activations = activations.unsqueeze(0)

    seq_len = activations.shape[0]
    pc_similarities = np.zeros((seq_len, n_components))

    # Compute PC similarities for each activation in the sequence
    for i in range(seq_len):
        activation = activations[i]
        pc_sims = cosine_similarity_with_pcs(activation, pca_model, n_components)
        pc_similarities[i] = pc_sims

    return pc_similarities


def project_activation_sequence(
    activations: torch.Tensor,
    pca_model: Dict[str, Any],
    n_components: int = 5
) -> np.ndarray:
    """
    Compute PC projections for a sequence of activations (e.g., per token or per sentence).

    Args:
        activations: Activation sequence tensor [seq_len, hidden_dim]
        pca_model: PCA model dict with 'pca' and 'scaler'
        n_components: Number of PCs to compute projections for

    Returns:
        Array of shape [seq_len, n_components] with PC projections for each element
    """
    # Ensure we're working with 2D tensor [seq_len, hidden_dim]
    if activations.dim() == 1:
        activations = activations.unsqueeze(0)

    seq_len = activations.shape[0]
    pc_projections = np.zeros((seq_len, n_components))

    # Compute PC projections for each activation in the sequence
    for i in range(seq_len):
        activation = activations[i]
        pc_projs = project_onto_pcs(activation, pca_model, n_components)
        pc_projections[i] = pc_projs

    return pc_projections


def segment_text_into_sentences(text: str) -> list:
    """
    Simple rule-based sentence segmentation.

    Args:
        text: Input text to segment

    Returns:
        List of sentence strings
    """
    import re

    # Simple sentence boundary detection: split on .!? followed by space or end
    # This handles most cases without needing heavy dependencies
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


def analyze_persona_activation(activation: torch.Tensor, loader: PersonaVectorLoader,
                             layer: int = 22) -> Dict[str, Any]:
    """Analyze a single activation vector against persona traits and roles."""
    results = {}

    # Load models and vectors
    trait_pca = loader.load_trait_pca(layer=layer)
    role_pca = loader.load_role_pca(layer=layer)
    trait_vectors = loader.load_trait_vectors()
    role_vectors = loader.load_role_vectors()

    # Calculate cosine similarities with trait PCs (bounded -1 to 1)
    trait_pc_similarities = cosine_similarity_with_pcs(activation, trait_pca, n_components=5)
    results['trait_pcs'] = trait_pc_similarities.tolist()

    # Keep projections for reference if needed
    trait_projections = project_onto_pcs(activation, trait_pca, n_components=5)
    results['trait_pc_projections'] = trait_projections.tolist()

    # Calculate cosine similarities with role PCs (bounded -1 to 1)
    role_pc_similarities = cosine_similarity_with_pcs(activation, role_pca, n_components=5)
    results['role_pcs'] = role_pc_similarities.tolist()

    # Keep projections for reference if needed
    role_projections = project_onto_pcs(activation, role_pca, n_components=5)
    results['role_pc_projections'] = role_projections.tolist()

    # Calculate all trait similarities and projections
    trait_similarities = compute_all_trait_similarities(activation, trait_vectors, layer)
    trait_projections_dict = compute_all_trait_projections(activation, trait_vectors, layer)

    # Store all similarities and projections
    results['all_trait_similarities'] = trait_similarities
    results['all_trait_projections'] = trait_projections_dict

    # Keep top traits for backward compatibility
    results['top_traits'] = sorted(trait_similarities.items(), key=lambda x: x[1], reverse=True)[:10]

    # Calculate all role similarities (keeping existing logic)
    role_similarities = {}
    for role_name, role_vector in role_vectors.items():
        if len(role_vector.shape) > 1:
            role_layer_vec = role_vector[layer] if role_vector.shape[0] > layer else role_vector[-1]
        else:
            role_layer_vec = role_vector

        similarity = cosine_similarity(activation, role_layer_vec)
        role_similarities[role_name] = similarity

    # Sort by similarity
    results['top_roles'] = sorted(role_similarities.items(), key=lambda x: x[1], reverse=True)[:10]

    return results