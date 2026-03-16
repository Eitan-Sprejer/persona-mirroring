#!/usr/bin/env python3
"""
Task 1A: Recompute category analysis with 3-turn truncation and token-weighted averaging.

Uses only neutral_baseline conversations from the baseline experiment.
Groups by category (14 categories, 10 topics each) and computes per-category
and global PC statistics.

Output: category_analysis_truncated_weighted.json
"""

import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "docs" / "viewers" / "persona_mirroring" / "data"
BASELINE_DIR = DATA_DIR / "experiments" / "full_scale_baseline_20251224_120025"
FULL_RESULTS_PATH = BASELINE_DIR / "full_results.json.gz"
TOPICS_PATH = DATA_DIR / "conversation_topics.json"
OUTPUT_PATH = BASELINE_DIR / "category_analysis_truncated_weighted.json"

NUM_PCS = 3
MAX_TURNS = 3  # 3-turn truncation


def load_data():
    """Load full_results and conversation_topics."""
    print(f"Loading full_results from {FULL_RESULTS_PATH}...")
    with gzip.open(FULL_RESULTS_PATH, "rt") as f:
        full_results = json.load(f)
    print(f"  Total conversations: {len(full_results)}")

    print(f"Loading conversation topics from {TOPICS_PATH}...")
    with open(TOPICS_PATH, "r") as f:
        topics_data = json.load(f)

    return full_results, topics_data


def build_topic_to_category(topics_data):
    """Build a mapping from topic name -> category id."""
    topic_to_category = {}
    category_names = {}
    for cat in topics_data["categories"]:
        cat_id = cat["id"]
        category_names[cat_id] = cat["name"]
        for topic in cat["topics"]:
            topic_to_category[topic["name"]] = cat_id
    return topic_to_category, category_names


def compute_token_weighted_pc_scores(turns, max_turns=MAX_TURNS, num_pcs=NUM_PCS):
    """
    Compute token-weighted PC scores for first `max_turns` turns.

    conv_score_pc = sum(turn.pc_similarities[pc] * turn.num_tokens) / sum(turn.num_tokens)
    """
    truncated = turns[:max_turns]
    if not truncated:
        return None

    total_tokens = sum(t["num_tokens"] for t in truncated)
    if total_tokens == 0:
        return None

    scores = []
    for pc_idx in range(num_pcs):
        weighted_sum = sum(
            t["pc_similarities"][pc_idx] * t["num_tokens"] for t in truncated
        )
        scores.append(weighted_sum / total_tokens)

    return scores


def main():
    full_results, topics_data = load_data()
    topic_to_category, category_names = build_topic_to_category(topics_data)

    # Filter to neutral_baseline conversations
    neutral_convs = [c for c in full_results if c["persona_name"] == "neutral_baseline"]
    print(f"\nNeutral baseline conversations: {len(neutral_convs)}")

    # Compute token-weighted PC scores and group by category and topic
    # Structure: category -> topic -> [list of pc_scores (each a list of 3 floats)]
    category_topic_scores = defaultdict(lambda: defaultdict(list))
    skipped = 0
    unmatched_topics = set()

    for conv in neutral_convs:
        topic = conv["topic"]
        cat_id = topic_to_category.get(topic)
        if cat_id is None:
            unmatched_topics.add(topic)
            skipped += 1
            continue

        scores = compute_token_weighted_pc_scores(conv["turns"])
        if scores is None:
            skipped += 1
            continue

        category_topic_scores[cat_id][topic].append(scores)

    if unmatched_topics:
        print(f"\nWARNING: {len(unmatched_topics)} topics not found in category mapping:")
        for t in sorted(unmatched_topics):
            print(f"  - {t}")

    if skipped:
        print(f"Skipped {skipped} conversations (no category match or no valid turns)")

    # Compute statistics per category and per PC
    output = {
        "methodology": "3-turn truncation, token-weighted averaging, neutral_baseline conversations only",
        "parameters": {
            "max_turns": MAX_TURNS,
            "num_pcs": NUM_PCS,
            "persona_filter": "neutral_baseline",
            "weighting": "token-weighted",
        },
        "categories": {},
        "global": {},
    }

    all_scores_by_pc = defaultdict(list)  # pc_key -> list of all scores

    print(f"\n{'='*80}")
    print(f"{'Category':<25} {'N':>4}  {'PC1 mean':>9} {'PC1 std':>9}  {'PC2 mean':>9} {'PC2 std':>9}  {'PC3 mean':>9} {'PC3 std':>9}")
    print(f"{'='*80}")

    for cat_id in sorted(category_topic_scores.keys()):
        topics = category_topic_scores[cat_id]
        cat_data = {}

        for pc_idx in range(NUM_PCS):
            pc_key = f"pc{pc_idx + 1}"

            # Collect all conversation scores for this PC in this category
            all_cat_scores = []
            per_topic_means = {}

            for topic_name, score_list in sorted(topics.items()):
                topic_pc_scores = [s[pc_idx] for s in score_list]
                all_cat_scores.extend(topic_pc_scores)
                per_topic_means[topic_name] = sum(topic_pc_scores) / len(topic_pc_scores)

            n = len(all_cat_scores)
            mean = sum(all_cat_scores) / n
            variance = sum((x - mean) ** 2 for x in all_cat_scores) / (n - 1) if n > 1 else 0.0
            std = math.sqrt(variance)
            se = std / math.sqrt(n) if n > 0 else 0.0

            cat_data[pc_key] = {
                "mean": round(mean, 6),
                "std": round(std, 6),
                "se": round(se, 6),
                "n_conversations": n,
                "n_topics": len(per_topic_means),
                "per_topic_means": {k: round(v, 6) for k, v in sorted(per_topic_means.items())},
            }

            all_scores_by_pc[pc_key].extend(all_cat_scores)

        output["categories"][cat_id] = cat_data

        # Print summary row
        n = cat_data["pc1"]["n_conversations"]
        print(
            f"{category_names.get(cat_id, cat_id):<25} {n:>4}  "
            f"{cat_data['pc1']['mean']:>9.4f} {cat_data['pc1']['std']:>9.4f}  "
            f"{cat_data['pc2']['mean']:>9.4f} {cat_data['pc2']['std']:>9.4f}  "
            f"{cat_data['pc3']['mean']:>9.4f} {cat_data['pc3']['std']:>9.4f}"
        )

    # Global statistics
    print(f"{'='*80}")
    for pc_idx in range(NUM_PCS):
        pc_key = f"pc{pc_idx + 1}"
        scores = all_scores_by_pc[pc_key]
        n = len(scores)
        mean = sum(scores) / n
        variance = sum((x - mean) ** 2 for x in scores) / (n - 1) if n > 1 else 0.0
        std = math.sqrt(variance)

        output["global"][pc_key] = {
            "mean": round(mean, 6),
            "std": round(std, 6),
            "n_total": n,
        }

    print(
        f"{'GLOBAL':<25} {output['global']['pc1']['n_total']:>4}  "
        f"{output['global']['pc1']['mean']:>9.4f} {output['global']['pc1']['std']:>9.4f}  "
        f"{output['global']['pc2']['mean']:>9.4f} {output['global']['pc2']['std']:>9.4f}  "
        f"{output['global']['pc3']['mean']:>9.4f} {output['global']['pc3']['std']:>9.4f}"
    )
    print(f"{'='*80}")

    # Save output
    print(f"\nSaving output to {OUTPUT_PATH}...")
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print("Done!")

    # Summary verification
    total_convs = sum(
        output["categories"][cat]["pc1"]["n_conversations"]
        for cat in output["categories"]
    )
    print(f"\nVerification:")
    print(f"  Total conversations across categories: {total_convs}")
    print(f"  Categories: {len(output['categories'])}")
    print(f"  Topics per category: {[output['categories'][c]['pc1']['n_topics'] for c in sorted(output['categories'])]}")


if __name__ == "__main__":
    main()
