import json
import csv
from pathlib import Path

# --- Configuration ---

GROUPS_TO_EVALUATE = {
    "embedder": {
        "embedding_models": ["all"],
        "llm_models": ["qwen25"],
        "dataset": "livecodebench-gen",
    },
    "generator": {
        "embedding_models": ["sfr", "no_embedder"],
        "llm_models": ["all"],
        "dataset": "livecodebench-gen",
    },
    "querytrans": {
        "pre_processors": ["querytrans"],
        "llm_models": ["qwen25"],
        "dataset": "livecodebench-gen",
    },
    "rerank": {
        "post_processors": ["reranker"],
        "llm_models": ["qwen25"],
        "dataset": "livecodebench-gen",
    },
    "compression": {
        "post_processors": ["compression"],
        "llm_models": ["qwen25"],
        "dataset": "livecodebench-gen",
    },
}

DYNAMIC_KEYS = {"post_processors", "pre_processors", "embedding_models"}
CONFIG_PATH = "../config.json"
OUTPUT_CSV = "result_lcb_counts.csv"


def count_passes_by_group():
    """
    Iterate over defined task groups, count pass@1 results by difficulty level
    (easy/medium/hard) for the LiveCodeBench-Gen dataset, and save to CSV.
    """
    try:
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
            main_config = json.load(f)
    except FileNotFoundError:
        print(f"Error: Main config file not found at {CONFIG_PATH}")
        return

    all_results = []
    total_summary = {"easy": 0, "medium": 0, "hard": 0, "total": 0}

    lcb_suffix = main_config['datasets']['livecodebench-gen']['dir_suffix']

    for group_name, group_details in GROUPS_TO_EVALUATE.items():
        group_pass_counts = {
            "group_name": group_name,
            "easy": 0,
            "medium": 0,
            "hard": 0,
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
                if llm_key not in main_config['llm_models']:
                    continue

                base_dir = Path(main_config[technic_key_group][technic_name]['base_dir_prefix'])
                pass_dir = base_dir / lcb_suffix / "pass_k"

                if not pass_dir.exists():
                    continue

                llm_name_simple = main_config['llm_models'][llm_key]['name_simplify']
                file_pattern = f"pass@1_*_{llm_name_simple}_*.jsonl"
                pass_files = sorted(pass_dir.glob(file_pattern))

                for pass_file in pass_files:
                    with open(pass_file, 'r', encoding='utf-8') as f:
                        for line in f:
                            if not line.strip():
                                continue
                            try:
                                item = json.loads(line)
                            except json.JSONDecodeError:
                                continue

                            if item.get('passed', False):
                                difficulty = item.get('difficulty', 'unknown')
                                difficulty = difficulty.lower() if difficulty else 'unknown'
                                if difficulty in group_pass_counts:
                                    group_pass_counts[difficulty] += 1

        group_pass_counts['total'] = (
            group_pass_counts['easy'] +
            group_pass_counts['medium'] +
            group_pass_counts['hard']
        )

        all_results.append(group_pass_counts)

        total_summary['easy'] += group_pass_counts['easy']
        total_summary['medium'] += group_pass_counts['medium']
        total_summary['hard'] += group_pass_counts['hard']
        total_summary['total'] += group_pass_counts['total']

    total_summary['group_name'] = 'TOTAL'
    all_results.append(total_summary)

    try:
        with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['group_name', 'easy', 'medium', 'hard', 'total']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for result in all_results:
                writer.writerow(result)

        print(f"\nResults successfully saved to: {OUTPUT_CSV}")
        print(f"{'Group':<15} | {'Easy':<5} | {'Med':<5} | {'Hard':<5} | {'Total':<5}")
        print("-" * 45)
        for res in all_results:
            print(f"{res['group_name']:<15} | {res['easy']:<5} | {res['medium']:<5} | {res['hard']:<5} | {res['total']:<5}")

    except IOError as e:
        print(f"Error writing to CSV: {e}")


if __name__ == "__main__":
    count_passes_by_group()
