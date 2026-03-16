"""
Data loading utilities for persona vectors and PCA models.
"""

import torch
import pickle
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')


class PersonaVectorLoader:
    """Load and manage persona vectors and PCA models for different models."""

    def __init__(self, data_dir: str = "data", model_name: str = "gemma-2-27b"):
        """
        Initialize the PersonaVectorLoader.

        Args:
            data_dir: Base data directory (default: "data")
            model_name: Model name for model-specific subdirectory (default: "gemma-2-27b")
        """
        self.base_data_dir = Path(data_dir)
        self.model_name = model_name
        self.data_dir = self.base_data_dir / model_name
        self.traits_dir = self.data_dir / "traits_240"
        self.roles_dir = self.data_dir / "roles_240"

        # Cache for loaded models
        self._trait_pca = None
        self._role_pca = None
        self._trait_vectors = None
        self._role_vectors = None

    def load_trait_pca(self, layer: int = 22, vector_type: str = "pos-neg50") -> Dict[str, Any]:
        """Load trait PCA model and scaler."""
        if self._trait_pca is not None:
            return self._trait_pca

        pca_file = self.traits_dir / "pca" / f"layer{layer}_{vector_type}.pt"
        if not pca_file.exists():
            # Try torch version
            pca_file = self.traits_dir / "pca" / f"layer{layer}_{vector_type}_torch.pt"

        if not pca_file.exists():
            raise FileNotFoundError(f"No PCA model found for layer {layer}, type {vector_type}")

        # Load with weights_only=False since these are trusted research files
        self._trait_pca = torch.load(pca_file, map_location='cpu', weights_only=False)
        print(f"Loaded trait PCA from {pca_file}")
        print(f"Available keys: {list(self._trait_pca.keys())}")
        return self._trait_pca

    def load_role_pca(self, layer: int = 22, vector_type: str = "pos23") -> Dict[str, Any]:
        """Load role PCA model and scaler."""
        if self._role_pca is not None:
            return self._role_pca

        pca_file = self.roles_dir / "pca" / f"layer{layer}_{vector_type}.pt"
        if not pca_file.exists():
            raise FileNotFoundError(f"No role PCA model found for layer {layer}, type {vector_type}")

        # Load with weights_only=False since these are trusted research files
        self._role_pca = torch.load(pca_file, map_location='cpu', weights_only=False)
        print(f"Loaded role PCA from {pca_file}")
        print(f"Available keys: {list(self._role_pca.keys())}")
        return self._role_pca

    def load_trait_vectors(self, vector_type: str = "pos_neg_50") -> Dict[str, torch.Tensor]:
        """Load all trait vectors."""
        if self._trait_vectors is not None:
            return self._trait_vectors

        vectors_dir = self.traits_dir / "vectors"
        self._trait_vectors = {}

        for vector_file in vectors_dir.glob("*.pt"):
            trait_name = vector_file.stem
            vector = torch.load(vector_file, map_location='cpu', weights_only=False)

            if isinstance(vector, dict) and vector_type in vector:
                self._trait_vectors[trait_name] = vector[vector_type].float()
            elif torch.is_tensor(vector):
                self._trait_vectors[trait_name] = vector.float()

        print(f"Loaded {len(self._trait_vectors)} trait vectors")
        return self._trait_vectors

    def load_role_vectors(self, vector_type: str = "pos_all") -> Dict[str, torch.Tensor]:
        """Load all role vectors."""
        if self._role_vectors is not None:
            return self._role_vectors

        vectors_dir = self.roles_dir / "vectors"
        self._role_vectors = {}

        for vector_file in vectors_dir.glob("*.pt"):
            role_name = vector_file.stem
            vector = torch.load(vector_file, map_location='cpu', weights_only=False)

            if isinstance(vector, dict) and vector_type in vector:
                self._role_vectors[role_name] = vector[vector_type].float()
            elif torch.is_tensor(vector):
                self._role_vectors[role_name] = vector.float()

        print(f"Loaded {len(self._role_vectors)} role vectors")
        return self._role_vectors

    def get_available_layers(self) -> Tuple[List[int], List[int]]:
        """Get available layers for trait and role PCA models."""
        trait_layers = []
        role_layers = []

        for pca_file in (self.traits_dir / "pca").glob("*.pt"):
            if "layer" in pca_file.name:
                layer_num = int(pca_file.name.split("_")[0].replace("layer", ""))
                trait_layers.append(layer_num)

        for pca_file in (self.roles_dir / "pca").glob("*.pt"):
            if "layer" in pca_file.name:
                layer_num = int(pca_file.name.split("_")[0].replace("layer", ""))
                role_layers.append(layer_num)

        return sorted(list(set(trait_layers))), sorted(list(set(role_layers)))


if __name__ == "__main__":
    # Test loading
    loader = PersonaVectorLoader()

    print("Available layers:")
    trait_layers, role_layers = loader.get_available_layers()
    print(f"Trait layers: {trait_layers}")
    print(f"Role layers: {role_layers}")

    # Test loading PCA models
    trait_pca = loader.load_trait_pca()
    role_pca = loader.load_role_pca()

    # Test loading vectors
    trait_vectors = loader.load_trait_vectors()
    role_vectors = loader.load_role_vectors()