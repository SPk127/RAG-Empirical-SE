# count_problems.py

import json
from pathlib import Path
import csv

# --- Configuration ---
GROUPS_TO_EVALUATE = {
    "embedder": {
        "embedding_models": ["all"],
        "llm_models": ["qwen25"],
        "dataset": "apps",
    },
    "generator": {
        "embedding_models": ["sfr", "no_embedder"],
        "llm_models": ["all"],
        "dataset": "apps",
    },
    "querytrans": {
        "pre_processors": ["querytrans"],
        "llm_models": ["qwen25"],
        "dataset": "apps",
    },
    "rerank": {
        "post_processors": ["reranker"],
        "llm_models": ["qwen25"],
        "dataset": "apps",
    },
    "compression": {
        "post_processors": ["compression"],
        "llm_models": ["qwen25"],
        "dataset": "apps",
    },
}

DYNAMIC_KEYS = {"post_processors", "pre_processors", "embedding_models"}
CONFIG_PATH = "../config.json"
OUTPUT_CSV = f"result_allpass_counts.csv"


def count_passes_by_group():
    """
    Iterates through each defined task group, finds all relevant result files,
    counts the total number of passed problems for each difficulty level,
    and saves the results to a CSV file.
    """
    try:
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
            main_config = json.load(f)
    except FileNotFoundError:
        print(f"Error: Main config file not found at {CONFIG_PATH}")
        return

    all_results = []
    total_summary = {
        "introductory": 0,
        "interview": 0,
        "competition": 0,
        "total": 0
    }

    for group_name, group_details in GROUPS_TO_EVALUATE.items():

        group_pass_counts = {
            "group_name": group_name,
            "introductory": 0,
            "interview": 0,
            "competition": 0,
            "total": 0
        }

        try:
            technic_key_group = DYNAMIC_KEYS.intersection(group_details.keys()).pop()
        except KeyError:
            print(f"\n[Warning] Could not find a dynamic key for group '{group_name}'. Skipping.")
            continue

        technic_names = list(main_config[technic_key_group].keys()) if "all" in group_details[technic_key_group] else group_details[technic_key_group]
        llm_keys = list(main_config['llm_models'].keys()) if "all" in group_details['llm_models'] else group_details['llm_models']

        for technic_name in technic_names:
            for llm_key in llm_keys:
                if technic_name not in main_config[technic_key_group]:
                    continue

                base_dir = Path(main_config[technic_key_group][technic_name]['base_dir_prefix'])
                pass_dir = base_dir / "apps_gen" / "pass_k"

                if not pass_dir.exists():
                    continue

                llm_name_simple = main_config['llm_models'][llm_key]['name_simplify']
                file_pattern = f"pass@1_*_{llm_name_simple}_*.jsonl"
                pass_files = sorted(pass_dir.glob(file_pattern))

                for pass_file in pass_files:
                    with open(pass_file, 'r', encoding='utf-8') as f:
                        for line in f:
                            if not line.strip(): continue
                            item = json.loads(line)

                            if item.get('passed', False):
                                difficulty = item.get('difficulty')
                                if difficulty in group_pass_counts:
                                    group_pass_counts[difficulty] += 1

        group_pass_counts['total'] = (
            group_pass_counts['introductory'] +
            group_pass_counts['interview'] +
            group_pass_counts['competition']
        )

        all_results.append(group_pass_counts)

        total_summary['introductory'] += group_pass_counts['introductory']
        total_summary['interview'] += group_pass_counts['interview']
        total_summary['competition'] += group_pass_counts['competition']
        total_summary['total'] += group_pass_counts['total']

    total_summary['group_name'] = 'TOTAL'
    all_results.append(total_summary)

    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['group_name', 'introductory', 'interview', 'competition', 'total']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for result in all_results:
            writer.writerow(result)

    print(f"\nResults saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    count_passes_by_group()
