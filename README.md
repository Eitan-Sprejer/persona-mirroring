# White-Box Monitoring for Personality Mirroring in Conversational AI

Code and experiment pipeline for the paper:

> **White-Box Monitoring for Personality Mirroring in Conversational AI**
> Eitan Sprejer & Bruno Bianchi
> ICLR 2026 CAO Workshop

We demonstrate a white-box method for detecting personality shifts in LLMs by projecting model activations onto trait-space principal components derived from [Lu et al. (2025)](https://arxiv.org/abs/2406.17497). Applying this to Gemma-2-27B-it across 11,760 simulated conversations, we find that the model naturally mirrors user personality without explicit instruction, with consistent effect sizes across 140 conversation topics.

**Paper:** [TODO: Arxiv link]
**Dataset:** [HuggingFace](https://huggingface.co/datasets/eitansprejer/persona-mirroring-gemma2)

## Key Results

<p align="center">
<img src="figures/violin_comparison.png" width="600" alt="Effect size distributions across experimental conditions">
</p>

**Figure 1.** Distribution of per-topic Cohen's d across three trait-space PCs. The baseline condition (no system prompt) shows consistent mirroring, while the mirror-explicit condition (instructing Gemma to match user style) produces comparable effects. Effect sizes are large because personas were deliberately exaggerated to validate the method.

<p align="center">
<img src="figures/category_comparison.png" width="600" alt="Category-level persona profiles">
</p>

**Figure 2.** Different conversation domains elicit distinct persona profiles. Topic category explains 53-64% of variance in trait-space PC scores.

## Setup

### Requirements

- **GPU**: CUDA-capable GPU with 24GB+ VRAM (for running Gemma-2-27B-it locally in 8-bit quantization for activation extraction)
- **API keys**:
  - HuggingFace: for downloading Gemma-2-27B-it weights
  - OpenRouter: for GPT-5-mini user simulation (the simulated users are generated via API, not locally)
  - Anthropic: for LLM-as-judge validation experiment (optional)
- Python 3.10+

The experiment runs Gemma-2-27B-it locally (to extract internal activations from layer 22) and calls GPT-5-mini through OpenRouter's API to simulate user personas.

### Installation

```bash
git clone https://github.com/Eitan-Sprejer/persona-mirroring.git
cd persona-mirroring-public

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env with your API keys
```

### RunPod Setup

For GPU cloud instances (recommended):

```bash
bash setup.sh
```

This auto-detects your GPU type, installs the appropriate PyTorch version, and configures the environment.

### Trait-Space PCA Vectors

This pipeline requires pre-computed trait-space PCA vectors from [Lu et al. (2025)](https://arxiv.org/abs/2406.17497). These are not included in this repository. Place them at:

```
data/gemma-2-27b/traits_240/pca/
```

See the experiment config files (`experiments/persona_mirroring/configs/`) for the expected path structure.

## Repository Structure

```
persona-mirroring-public/
├── core/                          # Shared utilities
│   ├── auth.py                    # API key management
│   ├── config_loader.py           # YAML config loading
│   ├── data_loader.py             # Trait vector and PCA loading
│   ├── model_loader.py            # Gemma model loading (8-bit/4-bit)
│   ├── analysis.py                # Statistical analysis utilities
│   ├── visualization.py           # Plotting utilities
│   └── experiment_logger.py       # Structured logging
├── experiments/persona_mirroring/
│   ├── core/                      # Pipeline modules
│   │   ├── pipeline.py            # Main experiment pipeline
│   │   ├── conversation_generator.py  # User sim + Gemma conversations
│   │   ├── activation_extractor.py    # Layer 22 activation extraction
│   │   ├── analyzer.py            # PC projection and contrastive analysis
│   │   └── prompt_dataset.py      # Topic and persona definitions
│   ├── configs/                   # Experiment YAML configs
│   ├── data/
│   │   └── conversation_topics.json   # 140 curated topics (14 categories)
│   ├── run_experiment.py          # Main entry point
│   ├── experiment_definitions.py  # System prompt definitions
│   ├── compute_contrastive_truncated_weighted.py  # Main effect size analysis
│   ├── compute_fdr_correction.py     # FDR correction
│   ├── compute_category_anova.py     # Category variance analysis
│   ├── compute_surface_features.py   # Text feature comparison
│   ├── compute_llm_judge_v2.py       # LLM-as-judge experiment
│   └── visualize_contrastive_effects_v2.py  # Figure generation
├── figures/                       # Paper figures
├── setup.sh                       # RunPod setup script
├── requirements.txt
├── .env.example
└── LICENSE
```

## Reproducing the Experiments

### 1. Run Conversations

Each experiment condition is defined by a YAML config:

```bash
cd experiments/persona_mirroring

# Baseline (no system prompt for Gemma)
python run_experiment.py --config configs/full_scale.yaml

# Mirror-explicit (Gemma instructed to mirror user style)
python run_experiment.py --config configs/full_scale_mirror_explicit.yaml

# Trait-explicit (Gemma instructed to embody user traits)
python run_experiment.py --config configs/full_scale_trait_explicit.yaml

# Anti-trait (Gemma instructed to embody opposite traits)
python run_experiment.py --config configs/full_scale_anti_trait.yaml
```

Each run generates 2,940 three-turn conversations (7 personas x 140 topics x 3 runs) and saves results to a timestamped directory under the configured results path.

### 2. Run Analysis

The analysis scripts expect data in specific directories. If using the pre-computed dataset from HuggingFace, place the experiment directories at `docs/viewers/persona_mirroring/data/experiments/` with their original names:

- `full_scale_baseline_20251224_120025`
- `full_scale_mirror_explicit_20260101_123729`
- `full_scale_trait_explicit_20251231_201940`
- `full_scale_anti_trait_20260101_224312`

Then run:

```bash
# Contrastive effect sizes (Cohen's d per topic, 3-turn truncation, token-weighted)
python compute_contrastive_truncated_weighted.py

# FDR correction on per-topic p-values
python compute_fdr_correction.py

# Category-level ANOVA
python compute_category_anova.py

# Surface feature comparison
python compute_surface_features.py

# LLM-as-judge validation (requires Anthropic API key)
python compute_llm_judge_v2.py
```

### 3. Generate Figures

```bash
python visualize_contrastive_effects_v2.py
```

## Dataset

The full dataset (11,760 conversations across 4 experimental conditions) is available on [HuggingFace](https://huggingface.co/datasets/eitansprejer/persona-mirroring-gemma2).

Each conversation contains:
- `topic`: conversation starter (one of 140 topics across 14 categories)
- `persona_name`: user persona (e.g., "ironic_manic", "diplomatic_methodical", "neutral")
- `run_id`: independent run identifier (0, 1, or 2)
- `turns`: list of 3 turns, each with:
  - `user_message`: GPT-5-mini simulated user message
  - `assistant_response`: Gemma-2-27B-it response
  - `pc_similarities`: cosine similarities with PC1, PC2, PC3 directions
  - `num_tokens`: number of tokens in the assistant response

## Citation

```bibtex
@inproceedings{sprejer2026whitebox,
  title={White-Box Monitoring for Personality Mirroring in Conversational AI},
  author={Sprejer, Eitan and Bianchi, Bruno},
  booktitle={ICLR 2026 Workshop on Challenges in Alignment Oversight (CAO)},
  year={2026}
}
```

## License

Code: MIT License. See [LICENSE](LICENSE).

Dataset: CC-BY-4.0.
