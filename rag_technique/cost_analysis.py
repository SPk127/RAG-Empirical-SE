# -*- coding: utf-8 -*-
"""
Cost Analysis Script for RAG Empirical Study
Scope:
1. Count LLM output token cost in the Query Transformation stage.
2. Count input/output token cost in the Generation stage per task and context size (k),
   aggregated across all models.
"""

import json
import os
from pathlib import Path
import tiktoken
import numpy as np
from collections import defaultdict

# --- CONFIGURATION ---
CONFIG_PATH = os.environ.get('RAG_CONFIG_PATH', "config.json")

try:
    tokenizer = tiktoken.get_encoding("cl100k_base")
except Exception:
    print("Warning: cl100k_base not found, using p50k_base")
    tokenizer = tiktoken.get_encoding("p50k_base")

def load_config():
    """Load project configuration."""
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    fallback = Path(__file__).parent / "config.json"
    if fallback.exists():
        with open(fallback, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def count_tokens(text) -> int:
    """Count tokens in text, with type checking."""
    if text is None:
        return 0
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return 0
    return len(tokenizer.encode(text))

def analyze_query_transformation(config):
    """
    Task 1: Query transformation cost analysis
    Metric: Average output token count
    Dimension: By dataset (Task)
    """
    print("\n" + "="*80)
    print(">>> Task 1: Query Transformation Average Output Token Analysis")
    print("="*80)

    trans_config = config.get("pre_processors", {}).get("querytrans", {})
    if not trans_config:
        print("No querytrans config found in configuration file.")
        return

    base_dir = Path(trans_config["base_dir_prefix"])

    print(f"{'Dataset':<20} | {'Trans Type':<15} | {'Avg Output Tokens':<20}")
    print("-" * 60)

    for dataset_key, dataset_conf in config["datasets"].items():
        target_file = base_dir / dataset_conf["dir_suffix"] / f"transformed_queries_{dataset_conf['output_file_suffix']}.jsonl"

        if not target_file.exists():
            continue

        simple_tokens = []
        detail_tokens = []

        try:
            with open(target_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if not line.strip(): continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    val_simple = data.get("question_trans_simple")
                    if val_simple:
                        simple_tokens.append(count_tokens(val_simple))

                    val_detail = data.get("question_trans_details")
                    if val_detail:
                        detail_tokens.append(count_tokens(val_detail))

        except Exception as e:
            print(f"Error reading file {target_file.name}: {e}")
            continue

        if simple_tokens:
            print(f"{dataset_key:<20} | {'Simple':<15} | {int(np.mean(simple_tokens)):<20}")
        if detail_tokens:
            print(f"{dataset_key:<20} | {'Detailed/CoT':<15} | {int(np.mean(detail_tokens)):<20}")

def analyze_generator_usage_aggregated(config):
    """
    Task 2: Generator token consumption analysis (aggregated across models)
    Metric: Average input tokens (Prompt) and average output tokens (Response)
    Dimension: By dataset (Task) -> Context K value (0, 1, 3, 5, g1)
    """
    print("\n" + "="*80)
    print(">>> Task 2: Generator Input/Output Token Consumption (Aggregated Across All Models)")
    print("="*80)

    # K value identifier -> display label mapping
    target_k_map = {
        "_0_1.": "k=0",
        "_1_1.": "k=1",
        "_3_1.": "k=3",
        "_5_1.": "k=5",
        "_g1_1.": "Golden (g1)"
    }

    for dataset_key, dataset_conf in config["datasets"].items():
        print(f"\n### Dataset: {dataset_key.upper()} ###")
        print(f"{'Context (k)':<15} | {'Avg Input':<12} | {'Avg Output':<12} | {'Samples':<8}")
        print("-" * 60)

        target_files = []
        search_roots = set()

        # embedding_models directories
        for embed_conf in config["embedding_models"].values():
            if "base_dir_prefix" in embed_conf:
                p = Path(embed_conf["base_dir_prefix"]) / dataset_conf["dir_suffix"] / "llms_ans"
                if p.exists():
                    search_roots.add(p)

        # pre_processors directories
        if "pre_processors" in config and "querytrans" in config["pre_processors"]:
            p = Path(config["pre_processors"]["querytrans"]["base_dir_prefix"]) / dataset_conf["dir_suffix"] / "llms_ans"
            if p.exists():
                search_roots.add(p)

        for root in search_roots:
            target_files.extend(list(root.glob("ans_*.jsonl")))

        stats = defaultdict(lambda: {'in': [], 'out': []})

        for file_path in target_files:
            fname = file_path.name

            current_k_label = None
            for identifier, label in target_k_map.items():
                if identifier in fname:
                    current_k_label = label
                    break

            if not current_k_label:
                continue

            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if not line.strip(): continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        prompt = data.get('prompt')
                        response = data.get('response')

                        if prompt and response:
                            in_tokens = count_tokens(prompt)
                            out_tokens = count_tokens(response)
                            if in_tokens > 0 and out_tokens > 0:
                                stats[current_k_label]['in'].append(in_tokens)
                                stats[current_k_label]['out'].append(out_tokens)
            except Exception:
                continue

        display_order = ["k=0", "k=1", "k=3", "k=5", "Golden (g1)"]

        for k_label in display_order:
            data = stats.get(k_label)
            if data and data['in']:
                avg_in = int(np.mean(data['in']))
                avg_out = int(np.mean(data['out']))
                count = len(data['in'])
                print(f"{k_label:<15} | {avg_in:<12} | {avg_out:<12} | {count:<8}")

if __name__ == "__main__":
    main_config = load_config()
    if not main_config:
        print("Error: Could not load config.json")
    else:
        analyze_query_transformation(main_config)
        analyze_generator_usage_aggregated(main_config)
