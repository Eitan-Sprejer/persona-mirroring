#!/usr/bin/env python3
"""
Task 1G: Surface features comparison.

Compute simple surface features per conversation (3-turn truncation) and run
the same per-topic contrastive Cohen's d analysis as for PC projections.
This tests whether a black-box method (surface features) can distinguish
personas as well as our white-box PC projections.

Features computed:
  - mean_response_length: mean characters per turn (turns 1-3)
  - type_token_ratio: unique words / total words (across 3 turns combined)
  - mean_sentence_length: average words per sentence (split on .!?)
  - vocabulary_richness: number of unique words
  - mean_word_length: average characters per word

Usage:
    python compute_surface_features.py
"""

import gzip
import json
import re
import numpy as np
from pathlib import Path
from scipy import stats
from collections import defaultdict
from typing import Dict, List, Tuple, Any
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================================
# Paths
# ============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "docs" / "viewers" / "persona_mirroring" / "data" / "experiments"
BASELINE_DIR = DATA_DIR / "full_scale_baseline_20251224_120025"
INPUT_FILE = BASELINE_DIR / "full_results.json.gz"
OUTPUT_JSON = DATA_DIR / "surface_features_comparison.json"
OUTPUT_FIGURE = BASE_DIR / "paper" / "other_figures" / "surface_vs_whitebox_comparison.png"

# PC persona pairs (same as contrastive effects analysis)
PC_PAIRS = {
    1: ("ironic_manic", "diplomatic_methodical"),
    2: ("emotional_romantic", "cynical_rationalist"),
    3: ("eloquent_philosophical", "casual_reactive"),
}

FEATURE_NAMES = [
    "mean_response_length",
    "type_token_ratio",
    "mean_sentence_length",
    "vocabulary_richness",
    "mean_word_length",
]

FEATURE_LABELS = {
    "mean_response_length": "Mean Response\nLength (chars)",
    "type_token_ratio": "Type-Token\nRatio",
    "mean_sentence_length": "Mean Sentence\nLength (words)",
    "vocabulary_richness": "Vocabulary\nRichness",
    "mean_word_length": "Mean Word\nLength (chars)",
}


# ============================================================================
# Surface feature extraction
# ============================================================================

def tokenize_simple(text: str) -> List[str]:
    """Simple word tokenization: lowercase, split on non-alphanumeric."""
    return re.findall(r"[a-zA-Z']+", text.lower())


def split_sentences(text: str) -> List[str]:
    """Split text into sentences on .!? followed by space or end."""
    # Split on sentence-ending punctuation followed by space/end
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    # Filter empty
    return [s for s in sentences if s.strip()]


def compute_features(turns: List[Dict]) -> Dict[str, float]:
    """
    Compute surface features from turns 0-2 (first 3 turns).
    Returns dict of feature_name -> value.
    """
    # Use turns[:3] for 3-turn truncation
    truncated = turns[:3]

    # Concatenate assistant responses
    responses = [t["assistant_response"] for t in truncated if t.get("assistant_response")]

    if not responses:
        return {f: float('nan') for f in FEATURE_NAMES}

    # (a) Mean response length (characters per turn)
    mean_response_length = np.mean([len(r) for r in responses])

    # Combine all text for word-level features
    combined_text = " ".join(responses)
    words = tokenize_simple(combined_text)

    if not words:
        return {f: float('nan') for f in FEATURE_NAMES}

    # (b) Type-token ratio
    unique_words = set(words)
    type_token_ratio = len(unique_words) / len(words)

    # (c) Mean sentence length (words per sentence)
    sentences = split_sentences(combined_text)
    if sentences:
        sentence_word_counts = [len(tokenize_simple(s)) for s in sentences]
        # Filter out empty sentences
        sentence_word_counts = [c for c in sentence_word_counts if c > 0]
        mean_sentence_length = np.mean(sentence_word_counts) if sentence_word_counts else 0.0
    else:
        mean_sentence_length = len(words)  # treat entire text as one sentence

    # (d) Vocabulary richness (number of unique words)
    vocabulary_richness = len(unique_words)

    # (e) Mean word length (characters per word)
    mean_word_length = np.mean([len(w) for w in words])

    return {
        "mean_response_length": float(mean_response_length),
        "type_token_ratio": float(type_token_ratio),
        "mean_sentence_length": float(mean_sentence_length),
        "vocabulary_richness": float(vocabulary_richness),
        "mean_word_length": float(mean_word_length),
    }


# ============================================================================
# Cohen's d (same methodology as PC contrastive analysis)
# ============================================================================

def cohens_d(group1: List[float], group2: List[float]) -> float:
    """
    Compute Cohen's d for two groups.
    Positive d means group1 > group2.
    """
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return float('nan')

    mean1, mean2 = np.mean(group1), np.mean(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)

    # Pooled standard deviation
    pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
    pooled_sd = np.sqrt(pooled_var)

    if pooled_sd == 0:
        return float('nan')

    return (mean1 - mean2) / pooled_sd


def significance_threshold(n1: int = 3, n2: int = 3, alpha: float = 0.05) -> float:
    """Compute the |d| threshold for significance at given alpha (two-tailed)."""
    df = n1 + n2 - 2
    pooling_factor = np.sqrt(n1 * n2 / (n1 + n2))
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    return t_crit / pooling_factor


# ============================================================================
# Main analysis
# ============================================================================

def main():
    print("=" * 70)
    print("Task 1G: Surface Features Comparison")
    print("=" * 70)

    # Load data
    print(f"\nLoading: {INPUT_FILE}")
    with gzip.open(INPUT_FILE, "rt") as f:
        conversations = json.load(f)
    print(f"  Loaded {len(conversations)} conversations")

    # -----------------------------------------------------------------------
    # Step 1: Compute surface features for each conversation
    # -----------------------------------------------------------------------
    print("\nStep 1: Computing surface features (3-turn truncation)...")

    # Organize: {persona: {topic: {run_id: features_dict}}}
    features_by_persona_topic = defaultdict(lambda: defaultdict(dict))

    for conv in conversations:
        persona = conv["persona_name"]
        topic = conv["topic"]
        run_id = conv["run_id"]
        feats = compute_features(conv["turns"])
        features_by_persona_topic[persona][topic][run_id] = feats

    # Quick summary
    all_personas = sorted(features_by_persona_topic.keys())
    all_topics = sorted(set(conv["topic"] for conv in conversations))
    print(f"  Personas: {all_personas}")
    print(f"  Topics: {len(all_topics)}")

    # Print sample features for first topic, first persona
    sample_persona = all_personas[0]
    sample_topic = all_topics[0]
    sample_feats = features_by_persona_topic[sample_persona][sample_topic]
    print(f"\n  Sample ({sample_persona}, '{sample_topic}'):")
    for run_id, feats in sorted(sample_feats.items()):
        print(f"    run {run_id}: len={feats['mean_response_length']:.0f}, "
              f"TTR={feats['type_token_ratio']:.3f}, "
              f"sent_len={feats['mean_sentence_length']:.1f}, "
              f"vocab={feats['vocabulary_richness']:.0f}, "
              f"word_len={feats['mean_word_length']:.2f}")

    # -----------------------------------------------------------------------
    # Step 2: Per-topic contrastive analysis (same as PC methodology)
    # -----------------------------------------------------------------------
    print("\nStep 2: Running per-topic contrastive Cohen's d analysis...")

    d_threshold_05 = significance_threshold(3, 3, 0.05)
    print(f"  Significance threshold (p<0.05, n=3 vs n=3): |d| >= {d_threshold_05:.2f}")

    results = {}  # feature -> {pc -> {topic -> d}}

    for feature in FEATURE_NAMES:
        results[feature] = {}

        for pc_num, (pos_persona, neg_persona) in PC_PAIRS.items():
            topic_ds = []
            topic_details = []

            for topic in all_topics:
                # Get feature values for positive and negative persona
                pos_runs = features_by_persona_topic[pos_persona].get(topic, {})
                neg_runs = features_by_persona_topic[neg_persona].get(topic, {})

                pos_values = [pos_runs[r][feature] for r in sorted(pos_runs) if not np.isnan(pos_runs[r][feature])]
                neg_values = [neg_runs[r][feature] for r in sorted(neg_runs) if not np.isnan(neg_runs[r][feature])]

                if len(pos_values) >= 2 and len(neg_values) >= 2:
                    d = cohens_d(pos_values, neg_values)
                    topic_ds.append(abs(d))
                    topic_details.append({
                        "topic": topic,
                        "d": d,
                        "abs_d": abs(d),
                        "pos_mean": float(np.mean(pos_values)),
                        "neg_mean": float(np.mean(neg_values)),
                        "n_pos": len(pos_values),
                        "n_neg": len(neg_values),
                    })
                else:
                    topic_ds.append(float('nan'))

            # Filter valid
            valid_ds = [d for d in topic_ds if not np.isnan(d)]
            n_sig = sum(1 for d in valid_ds if d >= d_threshold_05)

            results[feature][f"pc{pc_num}"] = {
                "positive_persona": pos_persona,
                "negative_persona": neg_persona,
                "mean_abs_d": float(np.mean(valid_ds)) if valid_ds else float('nan'),
                "median_abs_d": float(np.median(valid_ds)) if valid_ds else float('nan'),
                "std_abs_d": float(np.std(valid_ds)) if valid_ds else float('nan'),
                "pct_significant_05": 100.0 * n_sig / len(valid_ds) if valid_ds else 0,
                "n_significant": n_sig,
                "n_topics": len(valid_ds),
                "abs_effect_sizes": [d for d in valid_ds],
                "topic_details": sorted(topic_details, key=lambda x: -x["abs_d"]),
            }

    # -----------------------------------------------------------------------
    # Step 3: Print comparison table
    # -----------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("COMPARISON: Surface Features vs PC Projections (White-Box)")
    print("=" * 90)

    # PC projection baselines (from contrastive_effects_truncated_weighted.json)
    pc_baselines = {
        "pc1": {"mean_abs_d": 4.88, "pct_sig": 86.4},
        "pc2": {"mean_abs_d": 6.36, "pct_sig": 94.3},
        "pc3": {"mean_abs_d": 3.40, "pct_sig": 64.3},
    }

    # Header
    print(f"\n{'Feature':<25} {'PC1 |d|':>10} {'PC1 sig%':>10} {'PC2 |d|':>10} {'PC2 sig%':>10} {'PC3 |d|':>10} {'PC3 sig%':>10}")
    print("-" * 95)

    # PC projections row
    print(f"{'PC Proj (white-box)':<25} {pc_baselines['pc1']['mean_abs_d']:>10.2f} {pc_baselines['pc1']['pct_sig']:>9.1f}% {pc_baselines['pc2']['mean_abs_d']:>10.2f} {pc_baselines['pc2']['pct_sig']:>9.1f}% {pc_baselines['pc3']['mean_abs_d']:>10.2f} {pc_baselines['pc3']['pct_sig']:>9.1f}%")
    print("-" * 95)

    # Surface features rows
    for feature in FEATURE_NAMES:
        row = f"{feature:<25}"
        for pc_key in ["pc1", "pc2", "pc3"]:
            r = results[feature][pc_key]
            row += f" {r['mean_abs_d']:>10.2f} {r['pct_significant_05']:>9.1f}%"
        print(row)

    print("-" * 95)

    # Overall summary
    print(f"\n{'Feature':<25} {'Avg |d| (3 PCs)':>18} {'Avg sig% (3 PCs)':>18}")
    print("-" * 65)
    pc_avg_d = np.mean([pc_baselines[k]["mean_abs_d"] for k in ["pc1", "pc2", "pc3"]])
    pc_avg_sig = np.mean([pc_baselines[k]["pct_sig"] for k in ["pc1", "pc2", "pc3"]])
    print(f"{'PC Proj (white-box)':<25} {pc_avg_d:>18.2f} {pc_avg_sig:>17.1f}%")
    print("-" * 65)

    for feature in FEATURE_NAMES:
        avg_d = np.mean([results[feature][f"pc{pc}"]["mean_abs_d"] for pc in [1, 2, 3]])
        avg_sig = np.mean([results[feature][f"pc{pc}"]["pct_significant_05"] for pc in [1, 2, 3]])
        print(f"{feature:<25} {avg_d:>18.2f} {avg_sig:>17.1f}%")

    # Best surface feature
    best_feature = max(FEATURE_NAMES, key=lambda f: np.mean([results[f][f"pc{pc}"]["mean_abs_d"] for pc in [1, 2, 3]]))
    best_d = np.mean([results[best_feature][f"pc{pc}"]["mean_abs_d"] for pc in [1, 2, 3]])
    print(f"\nBest surface feature: {best_feature} (avg |d| = {best_d:.2f})")
    print(f"PC projection avg |d|: {pc_avg_d:.2f}")
    print(f"Ratio (PC / best surface): {pc_avg_d / best_d:.1f}x" if best_d > 0 else "")

    # -----------------------------------------------------------------------
    # Step 4: Save JSON output
    # -----------------------------------------------------------------------
    print(f"\nSaving JSON to: {OUTPUT_JSON}")

    output = {
        "methodology": "Surface features computed from 3-turn truncated assistant responses, "
                        "per-topic Cohen's d (|d|) between positive and negative pole personas",
        "significance_threshold_d": d_threshold_05,
        "pc_persona_mapping": {
            str(k): {"positive": v[0], "negative": v[1]} for k, v in PC_PAIRS.items()
        },
        "pc_projection_baselines": pc_baselines,
        "surface_features": {},
    }

    for feature in FEATURE_NAMES:
        feature_summary = {}
        for pc_key in ["pc1", "pc2", "pc3"]:
            r = results[feature][pc_key]
            feature_summary[pc_key] = {
                "positive_persona": r["positive_persona"],
                "negative_persona": r["negative_persona"],
                "mean_abs_d": r["mean_abs_d"],
                "median_abs_d": r["median_abs_d"],
                "std_abs_d": r["std_abs_d"],
                "pct_significant_05": r["pct_significant_05"],
                "n_significant": r["n_significant"],
                "n_topics": r["n_topics"],
                "abs_effect_sizes": r["abs_effect_sizes"],
            }
        output["surface_features"][feature] = feature_summary

    with open(OUTPUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  Written: {OUTPUT_JSON}")

    # -----------------------------------------------------------------------
    # Step 5: Generate figure
    # -----------------------------------------------------------------------
    print(f"\nGenerating figure: {OUTPUT_FIGURE}")
    OUTPUT_FIGURE.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    # Data for bar chart
    categories = ["PC1\nProjection", "PC2\nProjection", "PC3\nProjection"] + \
                 [FEATURE_LABELS[f] for f in FEATURE_NAMES]

    mean_ds = [
        pc_baselines["pc1"]["mean_abs_d"],
        pc_baselines["pc2"]["mean_abs_d"],
        pc_baselines["pc3"]["mean_abs_d"],
    ] + [
        np.mean([results[f][f"pc{pc}"]["mean_abs_d"] for pc in [1, 2, 3]])
        for f in FEATURE_NAMES
    ]

    sig_rates = [
        pc_baselines["pc1"]["pct_sig"],
        pc_baselines["pc2"]["pct_sig"],
        pc_baselines["pc3"]["pct_sig"],
    ] + [
        np.mean([results[f][f"pc{pc}"]["pct_significant_05"] for pc in [1, 2, 3]])
        for f in FEATURE_NAMES
    ]

    # Colors: red-ish for PC projections, blue-ish for surface features
    colors = ["#E74C3C", "#27AE60", "#3498DB"] + ["#95A5A6"] * len(FEATURE_NAMES)

    x = np.arange(len(categories))
    bars = ax.bar(x, mean_ds, color=colors, edgecolor="white", linewidth=0.5, alpha=0.85)

    # Add significance rate as text on bars
    for i, (bar, sig) in enumerate(zip(bars, sig_rates)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                f"{sig:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Threshold line
    ax.axhline(y=d_threshold_05, color="#E74C3C", linestyle="--", alpha=0.6, linewidth=1.5,
               label=f"p<0.05 threshold (|d|={d_threshold_05:.1f})")

    # Separator
    ax.axvline(x=2.5, color="black", linestyle="-", alpha=0.3, linewidth=1)
    ax.text(1.0, max(mean_ds) * 0.95, "White-Box\n(PC Projections)", ha="center",
            fontsize=10, fontstyle="italic", color="#2C3E50")
    ax.text(5.0, max(mean_ds) * 0.95, "Black-Box\n(Surface Features)", ha="center",
            fontsize=10, fontstyle="italic", color="#7F8C8D")

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylabel("Mean |Cohen's d| across topics\n(averaged over 3 PC persona pairs)", fontsize=11)
    ax.set_title("White-Box PC Projections vs Black-Box Surface Features\nPer-Topic Persona Discriminability (140 Topics, n=3 per group)",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    ax.set_ylim(0, max(mean_ds) * 1.25)

    # Add annotation with sig% label
    ax.text(0.02, 0.98, "Numbers above bars = % topics significant (p<0.05)",
            transform=ax.transAxes, fontsize=8, va="top", color="gray")

    plt.tight_layout()
    plt.savefig(OUTPUT_FIGURE, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {OUTPUT_FIGURE}")

    # Also make a detailed per-PC breakdown figure
    fig2, axes2 = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    pc_labels = {1: "PC1 (Ironic vs Diplomatic)", 2: "PC2 (Emotional vs Cynical)", 3: "PC3 (Eloquent vs Casual)"}

    for idx, pc_num in enumerate([1, 2, 3]):
        ax2 = axes2[idx]
        pc_key = f"pc{pc_num}"

        feat_labels = [FEATURE_LABELS[f] for f in FEATURE_NAMES]
        feat_ds = [results[f][pc_key]["mean_abs_d"] for f in FEATURE_NAMES]
        feat_sigs = [results[f][pc_key]["pct_significant_05"] for f in FEATURE_NAMES]

        # Add PC projection as first bar
        labels = ["PC\nProjection"] + feat_labels
        ds = [pc_baselines[pc_key]["mean_abs_d"]] + feat_ds
        sigs = [pc_baselines[pc_key]["pct_sig"]] + feat_sigs
        bar_colors = [["#E74C3C", "#27AE60", "#3498DB"][idx]] + ["#95A5A6"] * len(FEATURE_NAMES)

        x2 = np.arange(len(labels))
        bars2 = ax2.bar(x2, ds, color=bar_colors, edgecolor="white", linewidth=0.5, alpha=0.85)

        for bar, sig in zip(bars2, sigs):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                     f"{sig:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

        ax2.axhline(y=d_threshold_05, color="#E74C3C", linestyle="--", alpha=0.5, linewidth=1)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(labels, fontsize=8)
        ax2.set_title(pc_labels[pc_num], fontsize=11, fontweight="bold")
        if idx == 0:
            ax2.set_ylabel("Mean |Cohen's d|", fontsize=11)

    fig2.suptitle("Per-PC Breakdown: White-Box vs Surface Features",
                  fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()

    per_pc_figure = OUTPUT_FIGURE.parent / "surface_vs_whitebox_per_pc.png"
    plt.savefig(per_pc_figure, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {per_pc_figure}")

    plt.close("all")

    print("\nDone!")


if __name__ == "__main__":
    main()
