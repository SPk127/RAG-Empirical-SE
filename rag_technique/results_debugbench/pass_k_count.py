import json
from pathlib import Path
import csv

GROUPS_TO_EVALUATE = {
    "embedder": {
        "embedding_models": ["all"],
        "llm_models": ["qwen25"],
    },
    "generator": {
        "embedding_models": ["gte", "no_embedder"],
        "llm_models": ["all"],
    },
    "querytrans": {
        "pre_processors": ["querytrans"],
        "llm_models": ["qwen25"],
    },
    "rerank": {
        "post_processors": ["reranker"],
        "llm_models": ["qwen25"],
    },
    "compression": {
        "post_processors": ["compression"],
        "llm_models": ["qwen25"],
    },
}

DYNAMIC_KEYS = {"post_processors", "pre_processors", "embedding_models"}
CONFIG_PATH = "../config.json"
OUTPUT_CSV = "result_allpass_counts.csv"


def count_passes_by_group():
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        main_config = json.load(f)

    all_results = []
    total_summary = {"easy": 0, "medium": 0, "hard": 0, "total": 0}

    for group_name, group_details in GROUPS_TO_EVALUATE.items():
        group_pass_counts = {"group_name": group_name, "easy": 0, "medium": 0, "hard": 0, "total": 0}
        technic_key_group = DYNAMIC_KEYS.intersection(group_details.keys()).pop()

        technic_names = list(main_config[technic_key_group].keys()) if "all" in group_details[technic_key_group] else group_details[technic_key_group]
        llm_keys = list(main_config['llm_models'].keys()) if "all" in group_details['llm_models'] else group_details['llm_models']

        for technic_name in technic_names:
            for llm_key in llm_keys:
                if technic_name not in main_config[technic_key_group]:
                    continue

                base_dir = Path(main_config[technic_key_group][technic_name]['base_dir_prefix'])
                pass_dir = base_dir / "debugbench_repair" / "pass_k"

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
                            item = json.loads(line)

                            if item.get('passed', False):
                                difficulty = item.get('difficulty')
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

    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['group_name', 'easy', 'medium', 'hard', 'total']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for result in all_results:
            writer.writerow(result)

    print(f"\nResults successfully saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    count_passes_by_group()
