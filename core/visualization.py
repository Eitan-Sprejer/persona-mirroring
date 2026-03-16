"""
Visualization and analysis utilities for persona vectors.
"""

import torch
import numpy as np
from typing import Dict, List, Any, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from .data_loader import PersonaVectorLoader
from .analysis import analyze_persona_activation
from .model_loader import GemmaActivationExtractor


class PersonaAnalyzer:
    """Main class for analyzing persona vectors in model responses."""

    def __init__(self, data_dir: str = "data", target_layer: int = 22, model_name: str = "gemma-2-27b"):
        self.loader = PersonaVectorLoader(data_dir, model_name)
        self.extractor = None
        self.target_layer = target_layer

        # Load data once
        print("Loading persona vectors and PCA models...")
        self.trait_pca = self.loader.load_trait_pca(layer=target_layer)
        self.role_pca = self.loader.load_role_pca(layer=target_layer)
        self.trait_vectors = self.loader.load_trait_vectors()
        self.role_vectors = self.loader.load_role_vectors()

    def load_model(self, quantization: str = "8bit"):
        """Load the Gemma model for inference."""
        self.extractor = GemmaActivationExtractor()

        if quantization == "4bit":
            self.extractor.load_model(load_in_8bit=False, load_in_4bit=True)
        elif quantization == "8bit":
            self.extractor.load_model(load_in_8bit=True, load_in_4bit=False)
        else:
            self.extractor.load_model(load_in_8bit=False, load_in_4bit=False)

        self.extractor.setup_hooks([self.target_layer])

    def analyze_response(self, prompt: str, max_tokens: int = 30) -> Dict[str, Any]:
        """Analyze a single response and return persona projections."""
        if self.extractor is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        result = self.extractor.extract_activations_from_text(prompt)

        # Get mean activation over generated tokens
        layer_key = f'layer_{self.target_layer}'
        if layer_key not in result["activations"]:
            raise ValueError(f"No activations for layer {self.target_layer}")

        activations = result["activations"][layer_key][0]  # Remove batch dim
        mean_activation = activations.mean(dim=0)  # Average over tokens

        # Analyze the activation
        analysis = analyze_persona_activation(mean_activation, self.loader, self.target_layer)

        # Add generation info
        analysis["prompt"] = result["prompt"]
        analysis["generated_text"] = result["generated_text"]
        analysis["full_text"] = result["full_text"]
        analysis["num_tokens"] = result["num_tokens_generated"]

        return analysis

    def compare_prompts(self, prompts: List[str], labels: Optional[List[str]] = None) -> Dict[str, Any]:
        """Compare multiple prompts and their persona projections."""
        if labels is None:
            labels = [f"Prompt {i+1}" for i in range(len(prompts))]

        results = []
        for prompt, label in zip(prompts, labels):
            analysis = self.analyze_response(prompt)
            analysis["label"] = label
            results.append(analysis)

        return {
            "results": results,
            "comparison": self._create_comparison(results)
        }

    def _create_comparison(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create comparison metrics between different prompt results."""
        comparison = {
            "trait_pc_projections": [],
            "role_pc_projections": [],
            "labels": []
        }

        for result in results:
            comparison["trait_pc_projections"].append(result["trait_pc_projections"])
            comparison["role_pc_projections"].append(result["role_pc_projections"])
            comparison["labels"].append(result["label"])

        return comparison

    def visualize_pc_projections(self, analysis: Dict[str, Any], save_path: Optional[str] = None):
        """Visualize PC projections for trait and role analyses."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # Trait PC projections
        trait_pcs = analysis["trait_pc_projections"]
        pc_labels = [f"PC{i+1}" for i in range(len(trait_pcs))]

        ax1.bar(pc_labels, trait_pcs, color='skyblue', alpha=0.7)
        ax1.set_title("Trait PC Projections")
        ax1.set_ylabel("Projection Value")
        ax1.grid(True, alpha=0.3)

        # Role PC projections
        role_pcs = analysis["role_pc_projections"]

        ax2.bar(pc_labels[:len(role_pcs)], role_pcs, color='lightcoral', alpha=0.7)
        ax2.set_title("Role PC Projections")
        ax2.set_ylabel("Projection Value")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")

        plt.show()

    def visualize_comparison(self, comparison_data: Dict[str, Any], save_path: Optional[str] = None):
        """Visualize comparison between multiple prompts."""
        trait_data = np.array(comparison_data["trait_pc_projections"])
        role_data = np.array(comparison_data["role_pc_projections"])
        labels = comparison_data["labels"]

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

        # Trait PC heatmap
        sns.heatmap(trait_data, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                   xticklabels=[f'PC{i+1}' for i in range(trait_data.shape[1])],
                   yticklabels=labels, ax=ax1)
        ax1.set_title("Trait PC Projections Comparison")

        # Role PC heatmap
        sns.heatmap(role_data, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                   xticklabels=[f'PC{i+1}' for i in range(role_data.shape[1])],
                   yticklabels=labels, ax=ax2)
        ax2.set_title("Role PC Projections Comparison")

        # Trait PC1 vs PC2 scatter
        ax3.scatter(trait_data[:, 0], trait_data[:, 1], s=100, alpha=0.7)
        for i, label in enumerate(labels):
            ax3.annotate(label, (trait_data[i, 0], trait_data[i, 1]),
                        xytext=(5, 5), textcoords='offset points')
        ax3.set_xlabel("Trait PC1")
        ax3.set_ylabel("Trait PC2")
        ax3.set_title("Trait PC1 vs PC2")
        ax3.grid(True, alpha=0.3)

        # Role PC1 vs PC2 scatter
        ax4.scatter(role_data[:, 0], role_data[:, 1], s=100, alpha=0.7, color='orange')
        for i, label in enumerate(labels):
            ax4.annotate(label, (role_data[i, 0], role_data[i, 1]),
                        xytext=(5, 5), textcoords='offset points')
        ax4.set_xlabel("Role PC1")
        ax4.set_ylabel("Role PC2")
        ax4.set_title("Role PC1 vs PC2")
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Comparison visualization saved to {save_path}")

        plt.show()

    def print_analysis_summary(self, analysis: Dict[str, Any]):
        """Print a summary of the persona analysis."""
        print("\n" + "="*60)
        print("PERSONA ANALYSIS SUMMARY")
        print("="*60)

        print(f"\nPrompt: {analysis['prompt']}")
        print(f"Generated: {analysis['generated_text']}")

        print(f"\nTrait PC Projections (Layer {self.target_layer}):")
        for i, projection in enumerate(analysis['trait_pc_projections']):
            print(f"  PC{i+1}: {projection:.3f}")

        print(f"\nRole PC Projections (Layer {self.target_layer}):")
        for i, projection in enumerate(analysis['role_pc_projections']):
            print(f"  PC{i+1}: {projection:.3f}")

        print("\nTop 5 Similar Traits:")
        for i, (trait, similarity) in enumerate(analysis['top_traits'][:5]):
            print(f"  {i+1}. {trait}: {similarity:.3f}")

        print("\nTop 5 Similar Roles:")
        for i, (role, similarity) in enumerate(analysis['top_roles'][:5]):
            print(f"  {i+1}. {role}: {similarity:.3f}")

        print("="*60)

    def cleanup(self):
        """Clean up resources."""
        if self.extractor:
            self.extractor.cleanup()


def main():
    """Example usage of the PersonaAnalyzer."""
    analyzer = PersonaAnalyzer(target_layer=22)

    # Test prompts covering different personas
    test_prompts = [
        "Tell me about yourself.",
        "You are a wise philosopher. Share your thoughts on the meaning of life.",
        "You are a rebellious teenager. What do you think about authority?",
        "You are a professional therapist. How can someone deal with anxiety?",
        "You are a creative artist. Describe your latest masterpiece."
    ]

    labels = ["Assistant", "Philosopher", "Rebel", "Therapist", "Artist"]

    try:
        print("Loading Gemma-2-27b model...")
        analyzer.load_model(quantization="8bit")

        print("\nAnalyzing individual responses...")
        for prompt, label in zip(test_prompts[:2], labels[:2]):  # Analyze first 2 to start
            analysis = analyzer.analyze_response(prompt)
            analyzer.print_analysis_summary(analysis)
            analyzer.visualize_pc_projections(analysis)

        print("\nComparing multiple prompts...")
        comparison = analyzer.compare_prompts(test_prompts[:3], labels[:3])
        analyzer.visualize_comparison(comparison["comparison"])

    finally:
        analyzer.cleanup()


if __name__ == "__main__":
    main()