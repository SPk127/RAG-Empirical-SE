# -*- coding: utf-8 -*-
import json
import os
from pathlib import Path
from collections import Counter, defaultdict

# --- CONFIGURATION ---
CONFIG_PATH = os.environ.get('RAG_CONFIG_PATH', "config.json")
TARGET_KS = [1, 3, 5]

def load_config():
    """Load project configuration."""
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    # Fallback path check
    fallback = Path(__file__).parent / "config.json"
    if fallback.exists():
        with open(fallback, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def analyze_corpus_distribution(config):
    print("==================================================")
    print("     RAG Retrieval Corpus Source Distribution (K=1/3/5)")
    print("==================================================")

    for dataset_key, dataset_conf in config["datasets"].items():
        print(f"\n### Dataset: {dataset_key.upper()} ###")

        # Initialize counters: stats[k][source] = count
        stats = {k: Counter() for k in TARGET_KS}
        total_docs_count = {k: 0 for k in TARGET_KS}
        processed_files_count = 0

        # Collect all top_k files from configured embedding models
        target_files = []
        for embed_key, embed_conf in config["embedding_models"].items():
            if "base_dir_prefix" not in embed_conf:
                continue

            base_dir = Path(embed_conf["base_dir_prefix"])
            dataset_suffix = dataset_conf["dir_suffix"]
            file_suffix = dataset_conf["output_file_suffix"]

            search_dir = base_dir / dataset_suffix

            if not search_dir.exists():
                continue

            for file_path in search_dir.glob(f"top_*_{file_suffix}.jsonl"):
                if file_path.is_file():
                    target_files.append(file_path)

        if not target_files:
            print("  [Warning] No retrieval result files found.")
            continue

        print(f"  Analyzing {len(target_files)} result files...")

        for file_path in target_files:
            processed_files_count += 1
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if not line.strip(): continue
                        try:
                            data = json.loads(line)
                            results = data.get("retrieved_results", [])

                            for k in TARGET_KS:
                                top_k_results = results[:k]

                                for doc in top_k_results:
                                    source = doc.get("corpus_source", "Unknown")
                                    stats[k][source] += 1
                                    total_docs_count[k] += 1

                        except json.JSONDecodeError:
                            continue
            except Exception as e:
                print(f"    [Error] Failed to read file {file_path.name}: {e}")

        print("-" * 65)
        print(f"{'Corpus Source':<25} | {'K=1 (%)':<10} | {'K=3 (%)':<10} | {'K=5 (%)':<10}")
        print("-" * 65)

        all_sources = set()
        for k in TARGET_KS:
            all_sources.update(stats[k].keys())

        sorted_sources = sorted(list(all_sources),
                              key=lambda s: stats[5][s],
                              reverse=True)

        for source in sorted_sources:
            row_str = f"{source:<25} | "
            for k in TARGET_KS:
                count = stats[k][source]
                total = total_docs_count[k]
                if total > 0:
                    percent = (count / total) * 100
                    row_str += f"{percent:6.2f}%    | "
                else:
                    row_str += f"{'N/A':<10} | "
            print(row_str)

        print("-" * 65)

if __name__ == "__main__":
    main_config = load_config()
    if not main_config:
        print("Error: Could not load config.json")
    else:
        analyze_corpus_distribution(main_config)
