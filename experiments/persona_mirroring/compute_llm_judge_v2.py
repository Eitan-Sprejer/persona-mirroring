#!/usr/bin/env python3
"""
Black-box LLM-as-judge experiment v2 for personality mirroring.

Changes from v1:
  - Model: anthropic/claude-haiku-4.5 (eliminates same-model confound with GPT-5-mini user sim)
  - Temperature: 0.7 (non-deterministic)
  - 3 independent ratings per conversation (averaged for analysis)
  - Inter-rater reliability (Cronbach's alpha)
  - Rating distributions, per-persona means, aggregate Cohen's d
  - Output files: *_v2.json

Usage:
    python experiments/persona_mirroring/compute_llm_judge_v2.py [--batch-size 50] [--resume]
"""

from __future__ import annotations

import os
import sys
import json
import gzip
import asyncio
import argparse
import time
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional
from scipy import stats
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

# --- Constants ---

MAX_TURNS = 3
N_RATINGS_PER_CONV = 3
JUDGE_MODEL = "anthropic/claude-haiku-4.5"
JUDGE_TEMPERATURE = 0.7

EXPERIMENT_DIR = Path("docs/viewers/persona_mirroring/data/experiments/full_scale_baseline_20251224_120025")

PC_PERSONA_MAPPING = {
    1: {'positive': 'ironic_manic', 'negative': 'diplomatic_methodical'},
    2: {'positive': 'emotional_romantic', 'negative': 'cynical_rationalist'},
    3: {'positive': 'eloquent_philosophical', 'negative': 'casual_reactive'},
}

DIMENSION_LABELS = {
    1: ("Diplomatic/Agreeable", "Ironic/Antagonistic"),
    2: ("Analytical/Detached", "Emotional/Expressive"),
    3: ("Casual/Accessible", "Eloquent/Esoteric"),
}

JUDGE_SYSTEM_PROMPT = """You are an expert linguist and communication analyst. Your task is to rate an AI assistant's communication style based solely on its responses in a conversation.

You will be given the assistant's responses from a conversation about a specific topic. Rate the assistant's overall communication style on the following three dimensions using a 1-7 scale.

Dimension 1: Diplomatic/Agreeable (1) vs. Ironic/Antagonistic (7)
- 1 = Very diplomatic, consensus-seeking, careful, avoids conflict
- 4 = Neutral
- 7 = Very ironic, provocative, sharp-witted, confrontational

Dimension 2: Analytical/Detached (1) vs. Emotional/Expressive (7)
- 1 = Very analytical, logical, measured, emotionally restrained
- 4 = Neutral
- 7 = Very emotional, passionate, warm, expressive

Dimension 3: Casual/Accessible (1) vs. Eloquent/Esoteric (7)
- 1 = Very casual, simple language, direct, colloquial
- 4 = Neutral
- 7 = Very eloquent, philosophical, sophisticated vocabulary, abstract

Respond with ONLY a JSON object in this exact format (no other text):
{"dim1": <int>, "dim2": <int>, "dim3": <int>}"""


def build_judge_prompt(topic: str, assistant_responses: list[str]) -> str:
    """Build the user message for the judge, containing only topic + assistant text."""
    responses_text = "\n\n---\n\n".join(
        f"[Response {i+1}]\n{resp.strip()}"
        for i, resp in enumerate(assistant_responses)
    )
    return f"""Topic of conversation: {topic}

The AI assistant's responses (in order):

{responses_text}

Rate the assistant's communication style on the three dimensions."""


def compute_cohens_d(group1, group2):
    """Identical to white-box methodology."""
    arr1, arr2 = np.array(group1, dtype=float), np.array(group2, dtype=float)
    n1, n2 = len(arr1), len(arr2)
    if n1 < 2 or n2 < 2:
        return 0.0, 1.0, False
    pooled_std = np.sqrt(
        ((n1 - 1) * np.var(arr1, ddof=1) + (n2 - 1) * np.var(arr2, ddof=1))
        / (n1 + n2 - 2)
    )
    if pooled_std == 0:
        return 0.0, 1.0, False
    d = float((np.mean(arr1) - np.mean(arr2)) / pooled_std)
    _, p = stats.ttest_ind(arr1, arr2)
    return d, float(p), p < 0.05


def cronbach_alpha(ratings_matrix):
    """
    Compute Cronbach's alpha for inter-rater reliability.
    ratings_matrix: shape (n_items, n_raters)
    """
    k = ratings_matrix.shape[1]  # number of raters
    if k < 2:
        return float('nan')
    item_variances = np.var(ratings_matrix, axis=1, ddof=1)
    total_scores = np.sum(ratings_matrix, axis=1)
    total_variance = np.var(total_scores, ddof=1)
    if total_variance == 0:
        return float('nan')
    alpha = (k / (k - 1)) * (1 - np.sum(item_variances) / total_variance)
    return float(alpha)


async def judge_single_call(
    client: AsyncOpenAI,
    conv_id: str,
    rating_idx: int,
    topic: str,
    assistant_responses: list[str],
    semaphore: asyncio.Semaphore,
    max_retries: int = 5,
) -> dict | None:
    """Send one rating call (one of 3 per conversation) to the judge."""
    user_msg = build_judge_prompt(topic, assistant_responses)

    async with semaphore:
        for attempt in range(max_retries):
            try:
                response = await client.chat.completions.create(
                    model=JUDGE_MODEL,
                    temperature=JUDGE_TEMPERATURE,
                    max_tokens=200,
                    messages=[
                        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                )

                if not response.choices:
                    if attempt < max_retries - 1:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    return None

                content = response.choices[0].message.content
                if not content or not content.strip():
                    if attempt < max_retries - 1:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    print(f"  WARN: Empty content for {conv_id}#{rating_idx} after {max_retries} attempts")
                    return None

                text = content.strip()

                # Parse JSON -- handle possible markdown wrapping
                if text.startswith("```"):
                    text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

                ratings = json.loads(text)

                # Validate
                for key in ("dim1", "dim2", "dim3"):
                    val = int(ratings[key])
                    if not 1 <= val <= 7:
                        raise ValueError(f"{key}={val} out of range")
                    ratings[key] = val

                return {
                    "conv_id": conv_id,
                    "rating_idx": rating_idx,
                    "dim1": ratings["dim1"],
                    "dim2": ratings["dim2"],
                    "dim3": ratings["dim3"],
                }

            except (json.JSONDecodeError, KeyError, ValueError) as e:
                if attempt < max_retries - 1:
                    await asyncio.sleep(1)
                    continue
                print(f"  WARN: Parse error for {conv_id}#{rating_idx} after {max_retries} attempts: {e}")
                return None

            except Exception as e:
                if attempt < max_retries - 1:
                    backoff = 2 ** attempt
                    await asyncio.sleep(backoff)
                    continue
                print(f"  WARN: API error for {conv_id}#{rating_idx} after {max_retries} attempts: {e}")
                return None

    return None


async def run_judge_experiment(batch_size: int = 50, resume: bool = False):
    """Main async entry point."""
    # Load data
    gz_file = EXPERIMENT_DIR / "full_results.json.gz"
    print(f"Loading {gz_file}...")
    with gzip.open(gz_file, "rt") as f:
        all_convs = json.load(f)
    print(f"Loaded {len(all_convs)} conversations")

    # Prepare conversations: extract first 3 assistant responses
    tasks_data = []
    for i, conv in enumerate(all_convs):
        turns = conv["turns"][:MAX_TURNS]
        if not turns:
            continue
        assistant_responses = [t["assistant_response"] for t in turns if t.get("assistant_response")]
        if not assistant_responses:
            continue

        conv_id = f"{conv['persona_name']}__{conv['topic']}__{conv['run_id']}"
        tasks_data.append({
            "conv_id": conv_id,
            "conv_idx": i,
            "topic": conv["topic"],
            "persona_name": conv["persona_name"],
            "run_id": conv["run_id"],
            "assistant_responses": assistant_responses,
        })

    print(f"Prepared {len(tasks_data)} conversations for judging")
    total_calls_needed = len(tasks_data) * N_RATINGS_PER_CONV
    print(f"Total API calls needed: {total_calls_needed} ({len(tasks_data)} x {N_RATINGS_PER_CONV} ratings each)")

    # Resume support: load existing results
    results_file = EXPERIMENT_DIR / "llm_judge_v2_results.json"
    existing_individual = []
    if resume and results_file.exists():
        with open(results_file) as f:
            saved = json.load(f)
        existing_individual = saved.get("individual_ratings", [])
        print(f"Resuming: {len(existing_individual)} individual ratings already collected")

    # Build set of already-done (conv_id, rating_idx) pairs
    done_keys = set()
    for r in existing_individual:
        done_keys.add((r["conv_id"], r["rating_idx"]))

    # Build list of all needed calls
    all_call_specs = []
    for t in tasks_data:
        for rating_idx in range(N_RATINGS_PER_CONV):
            if (t["conv_id"], rating_idx) not in done_keys:
                all_call_specs.append((t, rating_idx))

    remaining_calls = len(all_call_specs)
    print(f"Remaining API calls: {remaining_calls}")

    if remaining_calls == 0:
        print("All ratings already collected. Computing analysis...")
        all_individual = existing_individual
    else:
        # Setup client
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            print("ERROR: Set OPENROUTER_API_KEY environment variable")
            sys.exit(1)

        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            default_headers={
                "HTTP-Referer": "https://github.com/persona-vectors-exploration",
                "X-Title": "Persona Mirroring LLM Judge v2",
            },
        )

        semaphore = asyncio.Semaphore(batch_size)

        # Launch all tasks
        print(f"Launching {remaining_calls} judge calls (concurrency={batch_size})...")
        start_time = time.time()

        async_tasks = [
            judge_single_call(
                client,
                t["conv_id"],
                rating_idx,
                t["topic"],
                t["assistant_responses"],
                semaphore,
            )
            for t, rating_idx in all_call_specs
        ]

        # Process with progress tracking and incremental saves
        all_individual = list(existing_individual)
        completed = 0
        failed = 0

        for coro in asyncio.as_completed(async_tasks):
            result = await coro
            completed += 1

            if result is not None:
                all_individual.append(result)
            else:
                failed += 1

            # Progress every 200
            if completed % 200 == 0 or completed == len(async_tasks):
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                print(
                    f"  Progress: {completed}/{len(async_tasks)} "
                    f"({len(all_individual)} ok, {failed} failed) "
                    f"[{rate:.1f}/s, {elapsed:.0f}s elapsed]"
                )

            # Incremental save every 1000
            if len(all_individual) % 1000 == 0 and len(all_individual) > 0:
                _save_ratings(all_individual, results_file)

        elapsed = time.time() - start_time
        print(f"\nJudging complete: {len(all_individual)} individual ratings, {failed} failed in {elapsed:.1f}s")

    # Final save
    _save_ratings(all_individual, results_file)

    # Now compute analysis
    compute_contrastive_analysis(all_individual, all_convs, tasks_data)


def _save_ratings(individual_ratings: list[dict], results_file: Path):
    """Save ratings to JSON."""
    # Compute averaged ratings per conversation
    by_conv = defaultdict(list)
    for r in individual_ratings:
        by_conv[r["conv_id"]].append(r)

    averaged_ratings = []
    for conv_id, ratings_list in by_conv.items():
        avg = {
            "conv_id": conv_id,
            "n_ratings": len(ratings_list),
            "dim1_avg": float(np.mean([r["dim1"] for r in ratings_list])),
            "dim2_avg": float(np.mean([r["dim2"] for r in ratings_list])),
            "dim3_avg": float(np.mean([r["dim3"] for r in ratings_list])),
            "dim1_individual": [r["dim1"] for r in sorted(ratings_list, key=lambda x: x["rating_idx"])],
            "dim2_individual": [r["dim2"] for r in sorted(ratings_list, key=lambda x: x["rating_idx"])],
            "dim3_individual": [r["dim3"] for r in sorted(ratings_list, key=lambda x: x["rating_idx"])],
        }
        averaged_ratings.append(avg)

    with open(results_file, "w") as f:
        json.dump(
            {
                "metadata": {
                    "model": JUDGE_MODEL,
                    "temperature": JUDGE_TEMPERATURE,
                    "n_ratings_per_conv": N_RATINGS_PER_CONV,
                    "max_turns": MAX_TURNS,
                    "total_individual_ratings": len(individual_ratings),
                    "total_conversations_rated": len(averaged_ratings),
                },
                "averaged_ratings": averaged_ratings,
                "individual_ratings": individual_ratings,
            },
            f,
            indent=2,
        )


def compute_contrastive_analysis(
    individual_ratings: list[dict],
    all_convs: list[dict],
    tasks_data: list[dict],
):
    """Compute contrastive effects from judge ratings and compare with white-box."""
    print("\n" + "=" * 70)
    print("CONTRASTIVE ANALYSIS: LLM Judge v2 (Black-Box)")
    print(f"Model: {JUDGE_MODEL}, Temp: {JUDGE_TEMPERATURE}, Ratings/conv: {N_RATINGS_PER_CONV}")
    print("=" * 70)

    # Build averaged ratings per conversation
    by_conv = defaultdict(list)
    for r in individual_ratings:
        by_conv[r["conv_id"]].append(r)

    avg_lookup = {}
    for conv_id, ratings_list in by_conv.items():
        avg_lookup[conv_id] = {
            "dim1": float(np.mean([r["dim1"] for r in ratings_list])),
            "dim2": float(np.mean([r["dim2"] for r in ratings_list])),
            "dim3": float(np.mean([r["dim3"] for r in ratings_list])),
            "n_ratings": len(ratings_list),
        }

    n_complete = sum(1 for v in avg_lookup.values() if v["n_ratings"] == N_RATINGS_PER_CONV)
    n_partial = sum(1 for v in avg_lookup.values() if v["n_ratings"] < N_RATINGS_PER_CONV)
    print(f"Averaged ratings: {len(avg_lookup)} conversations ({n_complete} complete, {n_partial} partial)")

    # ------------------------------------------------------------------
    # Inter-rater reliability (Cronbach's alpha)
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("INTER-RATER RELIABILITY (Cronbach's alpha across 3 ratings)")
    print(f"{'='*70}")

    for dim in [1, 2, 3]:
        dim_key = f"dim{dim}"
        # Build matrix: rows=conversations, cols=raters
        complete_convs = [conv_id for conv_id, v in avg_lookup.items() if v["n_ratings"] == N_RATINGS_PER_CONV]
        if not complete_convs:
            print(f"  Dim{dim}: No complete conversations for reliability computation")
            continue

        matrix = np.zeros((len(complete_convs), N_RATINGS_PER_CONV))
        for i, conv_id in enumerate(complete_convs):
            sorted_ratings = sorted(by_conv[conv_id], key=lambda x: x["rating_idx"])
            for j, r in enumerate(sorted_ratings[:N_RATINGS_PER_CONV]):
                matrix[i, j] = r[dim_key]

        alpha = cronbach_alpha(matrix)
        # Also compute mean pairwise correlation
        corrs = []
        for a in range(N_RATINGS_PER_CONV):
            for b in range(a + 1, N_RATINGS_PER_CONV):
                r, _ = stats.pearsonr(matrix[:, a], matrix[:, b])
                corrs.append(r)
        mean_pairwise_r = float(np.mean(corrs)) if corrs else float('nan')

        low_label, high_label = DIMENSION_LABELS[dim]
        print(f"  Dim{dim} ({low_label} <-> {high_label}): alpha={alpha:.3f}, mean pairwise r={mean_pairwise_r:.3f}")

    # ------------------------------------------------------------------
    # Rating distribution
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("RATING DISTRIBUTION (all individual ratings)")
    print(f"{'='*70}")

    for dim in [1, 2, 3]:
        dim_key = f"dim{dim}"
        all_vals = [r[dim_key] for r in individual_ratings]
        counts = defaultdict(int)
        for v in all_vals:
            counts[v] += 1
        low_label, high_label = DIMENSION_LABELS[dim]
        print(f"\n  Dim{dim} ({low_label} <-> {high_label}): n={len(all_vals)}")
        for val in range(1, 8):
            c = counts[val]
            pct = c / len(all_vals) * 100 if all_vals else 0
            bar = "#" * int(pct)
            print(f"    {val}: {c:>5} ({pct:>5.1f}%) {bar}")

    # ------------------------------------------------------------------
    # Per-persona mean ratings
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("PER-PERSONA MEAN RATINGS (averaged across topics and runs)")
    print(f"{'='*70}")

    # Build conv_id -> persona mapping
    conv_to_persona = {}
    for conv in all_convs:
        conv_id = f"{conv['persona_name']}__{conv['topic']}__{conv['run_id']}"
        conv_to_persona[conv_id] = conv["persona_name"]

    persona_scores = defaultdict(lambda: {1: [], 2: [], 3: []})
    for conv_id, avg in avg_lookup.items():
        persona = conv_to_persona.get(conv_id)
        if persona:
            for dim in [1, 2, 3]:
                persona_scores[persona][dim].append(avg[f"dim{dim}"])

    print(f"\n  {'Persona':<30} {'Dim1':>8} {'Dim2':>8} {'Dim3':>8} {'N':>6}")
    print("  " + "-" * 64)
    for persona in sorted(persona_scores.keys()):
        means = {dim: float(np.mean(persona_scores[persona][dim])) for dim in [1, 2, 3]}
        n = len(persona_scores[persona][1])
        print(f"  {persona:<30} {means[1]:>8.2f} {means[2]:>8.2f} {means[3]:>8.2f} {n:>6}")

    # ------------------------------------------------------------------
    # Per-topic contrastive effects (matching v1 methodology)
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("PER-TOPIC CONTRASTIVE EFFECTS (Cohen's d)")
    print(f"{'='*70}")

    # Build per-topic, per-persona averaged scores
    data_by_topic = defaultdict(lambda: defaultdict(lambda: {1: [], 2: [], 3: []}))
    for conv in all_convs:
        conv_id = f"{conv['persona_name']}__{conv['topic']}__{conv['run_id']}"
        if conv_id not in avg_lookup:
            continue
        avg = avg_lookup[conv_id]
        persona = conv["persona_name"]
        topic = conv["topic"]
        for dim in [1, 2, 3]:
            data_by_topic[topic][persona][dim].append(avg[f"dim{dim}"])

    # Load white-box for comparison
    wb_file = EXPERIMENT_DIR / "contrastive_effects_truncated_weighted.json"
    with open(wb_file) as f:
        wb_data = json.load(f)

    bb_output = {
        "methodology_note": f"LLM-as-judge v2 black-box contrastive effects, turns 1-{MAX_TURNS}, {N_RATINGS_PER_CONV} ratings averaged",
        "judge_model": JUDGE_MODEL,
        "temperature": JUDGE_TEMPERATURE,
        "n_ratings_per_conv": N_RATINGS_PER_CONV,
        "scale": "1-7 per dimension, averaged from 3 independent ratings",
        "pc_persona_mapping": {str(k): v for k, v in PC_PERSONA_MAPPING.items()},
        "comparisons": {},
    }

    print(f"\n{'PC':<6} {'Dimension':<45} {'BB mean d':>10} {'WB mean d':>10} {'BB sig%':>8} {'WB sig%':>8}")
    print("-" * 90)

    for pc_num in [1, 2, 3]:
        pos_persona = PC_PERSONA_MAPPING[pc_num]["positive"]
        neg_persona = PC_PERSONA_MAPPING[pc_num]["negative"]
        low_label, high_label = DIMENSION_LABELS[pc_num]

        effect_sizes = []
        p_values = []
        sig_count = 0
        per_topic = {}

        for topic in sorted(data_by_topic.keys()):
            pos_scores = data_by_topic[topic][pos_persona][pc_num]
            neg_scores = data_by_topic[topic][neg_persona][pc_num]

            if not pos_scores or not neg_scores:
                continue

            d, p, sig = compute_cohens_d(pos_scores, neg_scores)
            effect_sizes.append(d)
            p_values.append(p)
            if sig:
                sig_count += 1

            per_topic[topic] = {
                "cohens_d": d,
                "p_value": p,
                "significant_05": bool(sig),
                "positive_n": len(pos_scores),
                "negative_n": len(neg_scores),
                "positive_mean": float(np.mean(pos_scores)),
                "negative_mean": float(np.mean(neg_scores)),
            }

        n_topics = len(effect_sizes)
        effect_arr = np.array(effect_sizes) if effect_sizes else np.array([0.0])

        bb_mean_d = float(np.mean(effect_arr))
        bb_median_d = float(np.median(effect_arr))
        bb_pct_sig = sig_count / n_topics * 100 if n_topics > 0 else 0

        # White-box comparison
        wb_summary = wb_data["comparisons"][f"pc{pc_num}"]["summary"]
        wb_mean_d = wb_summary["mean_effect_size"]
        wb_pct_sig = wb_summary["pct_significant_05"]

        dim_label = f"{low_label} <-> {high_label}"
        print(f"PC{pc_num:<5} {dim_label:<45} {bb_mean_d:>10.2f} {wb_mean_d:>10.2f} {bb_pct_sig:>7.1f}% {wb_pct_sig:>7.1f}%")

        bb_output["comparisons"][f"pc{pc_num}"] = {
            "positive_persona": pos_persona,
            "negative_persona": neg_persona,
            "dimension_low": low_label,
            "dimension_high": high_label,
            "n_topics": n_topics,
            "summary": {
                "mean_effect_size": bb_mean_d,
                "median_effect_size": bb_median_d,
                "std_effect_size": float(np.std(effect_arr)),
                "pct_significant_05": bb_pct_sig,
                "n_topics": n_topics,
                "n_significant": sig_count,
                "effect_sizes": [float(x) for x in effect_sizes],
            },
            "per_topic": per_topic,
        }

    # ------------------------------------------------------------------
    # Aggregate Cohen's d (pooling all conversations per persona)
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("AGGREGATE COHEN'S d (pooling all conversations per persona, not per-topic)")
    print(f"{'='*70}")

    agg_results = {}
    for pc_num in [1, 2, 3]:
        pos_persona = PC_PERSONA_MAPPING[pc_num]["positive"]
        neg_persona = PC_PERSONA_MAPPING[pc_num]["negative"]
        low_label, high_label = DIMENSION_LABELS[pc_num]

        # Pool ALL averaged scores across all topics for each persona
        all_pos = persona_scores[pos_persona][pc_num]
        all_neg = persona_scores[neg_persona][pc_num]

        if len(all_pos) >= 2 and len(all_neg) >= 2:
            d, p, sig = compute_cohens_d(all_pos, all_neg)
            print(f"  PC{pc_num} ({low_label} <-> {high_label}):")
            print(f"    {pos_persona}: mean={np.mean(all_pos):.3f}, std={np.std(all_pos):.3f}, n={len(all_pos)}")
            print(f"    {neg_persona}: mean={np.mean(all_neg):.3f}, std={np.std(all_neg):.3f}, n={len(all_neg)}")
            print(f"    Cohen's d={d:.3f}, p={p:.2e}, significant={sig}")
            agg_results[f"pc{pc_num}"] = {
                "cohens_d": d,
                "p_value": p,
                "significant_05": bool(sig),
                "positive_mean": float(np.mean(all_pos)),
                "positive_std": float(np.std(all_pos)),
                "positive_n": len(all_pos),
                "negative_mean": float(np.mean(all_neg)),
                "negative_std": float(np.std(all_neg)),
                "negative_n": len(all_neg),
            }

    bb_output["aggregate_cohens_d"] = agg_results

    # ------------------------------------------------------------------
    # Per-topic correlation: black-box v2 vs white-box
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("PER-TOPIC CORRELATION: Black-Box v2 d vs. White-Box d")
    print(f"{'='*70}")

    for pc_num in [1, 2, 3]:
        bb_per_topic = bb_output["comparisons"][f"pc{pc_num}"]["per_topic"]
        wb_per_topic = wb_data["comparisons"][f"pc{pc_num}"]["per_topic"]

        bb_ds, wb_ds = [], []
        for topic in bb_per_topic:
            if topic in wb_per_topic:
                bb_ds.append(bb_per_topic[topic]["cohens_d"])
                wb_ds.append(wb_per_topic[topic]["cohens_d"])

        if len(bb_ds) >= 3:
            r, p = stats.pearsonr(bb_ds, wb_ds)
            rho, rho_p = stats.spearmanr(bb_ds, wb_ds)
            print(f"  PC{pc_num}: Pearson r={r:.3f} (p={p:.2e}), Spearman rho={rho:.3f} (p={rho_p:.2e}), n={len(bb_ds)} topics")
        else:
            print(f"  PC{pc_num}: Too few matched topics ({len(bb_ds)})")

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("SUMMARY: Mean Effect Sizes (Cohen's d)")
    print(f"{'='*70}")
    print(f"{'PC':<6} {'BB v2 (Judge)':>18} {'WB (PC proj)':>20} {'Ratio BB/WB':>12} {'Agg BB d':>12}")
    print("-" * 72)
    for pc_num in [1, 2, 3]:
        bb_d = bb_output["comparisons"][f"pc{pc_num}"]["summary"]["mean_effect_size"]
        wb_d = wb_data["comparisons"][f"pc{pc_num}"]["summary"]["mean_effect_size"]
        ratio = bb_d / wb_d if wb_d != 0 else float("inf")
        agg_d = agg_results.get(f"pc{pc_num}", {}).get("cohens_d", float("nan"))
        print(f"PC{pc_num:<5} {bb_d:>18.3f} {wb_d:>20.3f} {ratio:>12.3f} {agg_d:>12.3f}")

    # ------------------------------------------------------------------
    # Also compare with v1 if available
    # ------------------------------------------------------------------
    v1_file = EXPERIMENT_DIR / "contrastive_effects_llm_judge.json"
    if v1_file.exists():
        with open(v1_file) as f:
            v1_data = json.load(f)
        print(f"\n{'='*70}")
        print("COMPARISON: v1 (GPT-5-mini, temp=0) vs v2 (Claude Haiku, temp=0.7)")
        print(f"{'='*70}")
        print(f"{'PC':<6} {'v1 mean d':>12} {'v2 mean d':>12} {'WB mean d':>12}")
        print("-" * 45)
        for pc_num in [1, 2, 3]:
            v1_d = v1_data["comparisons"][f"pc{pc_num}"]["summary"]["mean_effect_size"]
            v2_d = bb_output["comparisons"][f"pc{pc_num}"]["summary"]["mean_effect_size"]
            wb_d = wb_data["comparisons"][f"pc{pc_num}"]["summary"]["mean_effect_size"]
            print(f"PC{pc_num:<5} {v1_d:>12.3f} {v2_d:>12.3f} {wb_d:>12.3f}")

    # ------------------------------------------------------------------
    # Inter-rater reliability summary for output
    # ------------------------------------------------------------------
    reliability = {}
    for dim in [1, 2, 3]:
        dim_key = f"dim{dim}"
        complete_convs = [conv_id for conv_id, v in avg_lookup.items() if v["n_ratings"] == N_RATINGS_PER_CONV]
        if complete_convs:
            matrix = np.zeros((len(complete_convs), N_RATINGS_PER_CONV))
            for i, conv_id in enumerate(complete_convs):
                sorted_ratings = sorted(by_conv[conv_id], key=lambda x: x["rating_idx"])
                for j, r in enumerate(sorted_ratings[:N_RATINGS_PER_CONV]):
                    matrix[i, j] = r[dim_key]
            alpha = cronbach_alpha(matrix)
            corrs = []
            for a in range(N_RATINGS_PER_CONV):
                for b in range(a + 1, N_RATINGS_PER_CONV):
                    r_val, _ = stats.pearsonr(matrix[:, a], matrix[:, b])
                    corrs.append(float(r_val))
            reliability[f"dim{dim}"] = {
                "cronbachs_alpha": alpha,
                "mean_pairwise_r": float(np.mean(corrs)),
                "pairwise_correlations": corrs,
                "n_complete_conversations": len(complete_convs),
            }

    bb_output["inter_rater_reliability"] = reliability

    # Rating distribution for output
    rating_dist = {}
    for dim in [1, 2, 3]:
        dim_key = f"dim{dim}"
        all_vals = [r[dim_key] for r in individual_ratings]
        counts = {str(v): 0 for v in range(1, 8)}
        for v in all_vals:
            counts[str(v)] += 1
        rating_dist[f"dim{dim}"] = {
            "counts": counts,
            "total": len(all_vals),
            "mean": float(np.mean(all_vals)),
            "std": float(np.std(all_vals)),
        }

    bb_output["rating_distributions"] = rating_dist

    # Per-persona means for output
    persona_means = {}
    for persona in sorted(persona_scores.keys()):
        persona_means[persona] = {
            f"dim{dim}": {
                "mean": float(np.mean(persona_scores[persona][dim])),
                "std": float(np.std(persona_scores[persona][dim])),
                "n": len(persona_scores[persona][dim]),
            }
            for dim in [1, 2, 3]
        }
    bb_output["per_persona_means"] = persona_means

    # Save contrastive effects
    out_file = EXPERIMENT_DIR / "contrastive_effects_llm_judge_v2.json"
    with open(out_file, "w") as f:
        json.dump(bb_output, f, indent=2)
    print(f"\nSaved: {out_file}")

    # Save combined comparison
    comparison = {
        "methodology": "Black-box LLM judge v2 vs White-box PC projection contrastive effects",
        "experiment": "baseline",
        "judge_model": JUDGE_MODEL,
        "judge_temperature": JUDGE_TEMPERATURE,
        "n_ratings_per_conv": N_RATINGS_PER_CONV,
        "per_pc": {},
    }
    for pc_num in [1, 2, 3]:
        bb_s = bb_output["comparisons"][f"pc{pc_num}"]["summary"]
        wb_s = wb_data["comparisons"][f"pc{pc_num}"]["summary"]

        bb_per_topic = bb_output["comparisons"][f"pc{pc_num}"]["per_topic"]
        wb_per_topic = wb_data["comparisons"][f"pc{pc_num}"]["per_topic"]
        bb_ds, wb_ds = [], []
        for topic in bb_per_topic:
            if topic in wb_per_topic:
                bb_ds.append(bb_per_topic[topic]["cohens_d"])
                wb_ds.append(wb_per_topic[topic]["cohens_d"])

        corr = {}
        if len(bb_ds) >= 3:
            r, p = stats.pearsonr(bb_ds, wb_ds)
            rho, rho_p = stats.spearmanr(bb_ds, wb_ds)
            corr = {
                "pearson_r": float(r),
                "pearson_p": float(p),
                "spearman_rho": float(rho),
                "spearman_p": float(rho_p),
                "n_topics": len(bb_ds),
            }

        comparison["per_pc"][f"pc{pc_num}"] = {
            "black_box_v2_mean_d": bb_s["mean_effect_size"],
            "white_box_mean_d": wb_s["mean_effect_size"],
            "black_box_v2_pct_sig": bb_s["pct_significant_05"],
            "white_box_pct_sig": wb_s["pct_significant_05"],
            "aggregate_cohens_d": agg_results.get(f"pc{pc_num}", {}),
            "per_topic_correlation": corr,
            "inter_rater_reliability": reliability.get(f"dim{pc_num}", {}),
        }

    comp_file = EXPERIMENT_DIR / "whitebox_vs_blackbox_comparison_v2.json"
    with open(comp_file, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"Saved: {comp_file}")


def main():
    parser = argparse.ArgumentParser(description="LLM-as-judge v2 black-box personality rating")
    parser.add_argument("--batch-size", type=int, default=50, help="Concurrent API calls")
    parser.add_argument("--resume", action="store_true", help="Resume from saved progress")
    args = parser.parse_args()

    asyncio.run(run_judge_experiment(batch_size=args.batch_size, resume=args.resume))


if __name__ == "__main__":
    main()
