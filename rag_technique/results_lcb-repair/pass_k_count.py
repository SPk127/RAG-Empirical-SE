import json
import csv
from pathlib import Path
from collections import defaultdict

# --- Configuration ---

GROUPS_TO_EVALUATE = {
    "embedder": {
        "embedding_models": ["all"],
        "llm_models": ["qwen25"],
        "dataset": "livecodebench-repair",
    },
    "generator": {
        "embedding_models": ["gte", "no_embedder"],
        "llm_models": ["all"],
        "dataset": "livecodebench-repair",
    },
    "querytrans": {
        "pre_processors": ["querytrans"],
        "llm_models": ["qwen25"],
        "dataset": "livecodebench-repair",
    },
    "rerank": {
        "post_processors": ["reranker"],
        "llm_models": ["qwen25"],
        "dataset": "livecodebench-repair",
    },
    "compression": {
        "post_processors": ["compression"],
        "llm_models": ["qwen25"],
        "dataset": "livecodebench-repair",
    },
}

DYNAMIC_KEYS = {"post_processors", "pre_processors", "embedding_models"}
CONFIG_PATH = "../config.json"
OUTPUT_CSV = "result_lcb_counts.csv"


def load_lcb_metadata(config):
    """Load task metadata (ID -> difficulty) from the raw dataset."""
    dataset_config = config['datasets']['livecodebench-repair']
    dataset_path = Path(dataset_config['path'])

    metadata = {}
    if not dataset_path.exists():
        print(f"Warning: Dataset file not found at {dataset_path}")
        return metadata

    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                task_id = str(data.get(dataset_config.get('id_field', 'id')))
                metadata[task_id] = data.get('difficulty', 'unknown').lower()
            except json.JSONDecodeError:
                continue
    return metadata


def count_passes_by_group():
    """
    Count pass@1 results per group using difficulty metadata from the dataset,
    and save results to CSV.
    """
    if not Path(CONFIG_PATH).exists():
        print(f"Error: Config file not found at {CONFIG_PATH}")
        return

    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        main_config = json.load(f)

    metadata_map = load_lcb_metadata(main_config)
    print(f"Loaded metadata for {len(metadata_map)} tasks.")

    lcb_suffix = main_config['datasets']['livecodebench-repair']['dir_suffix']
    all_results = []

    total_summary = defaultdict(int)
    total_summary["group_name"] = "TOTAL"

    for group_name, group_details in GROUPS_TO_EVALUATE.items():
        group_stats = defaultdict(int)
        group_stats["group_name"] = group_name

        try:
            technic_key = DYNAMIC_KEYS.intersection(group_details.keys()).pop()
        except KeyError:
            print(f"Skipping {group_name}: No valid dynamic key found.")
            continue

        technics = list(main_config[technic_key].keys()) if "all" in group_details[technic_key] else group_details[technic_key]
        llms = list(main_config['llm_models'].keys()) if "all" in group_details['llm_models'] else group_details['llm_models']

        for tech in technics:
            if tech not in main_config[technic_key]:
                continue

            base_dir = Path(main_config[technic_key][tech]['base_dir_prefix'])
            pass_dir = base_dir / lcb_suffix / "pass_k"

            if not pass_dir.exists():
                continue

            for llm in llms:
                if llm not in main_config['llm_models']:
                    continue
                llm_simple = main_config['llm_models'][llm]['name_simplify']

                for pass_file in pass_dir.glob(f"pass@1_*_{llm_simple}_*.jsonl"):
                    with open(pass_file, 'r', encoding='utf-8') as f:
                        for line in f:
                            if not line.strip():
                                continue
                            try:
                                res = json.loads(line)
                                if res.get('passed'):
                                    task_id = str(res.get('task_id'))
                                    diff = metadata_map.get(task_id, 'unknown')
                                    group_stats[diff] += 1
                                    group_stats['total'] += 1
                            except json.JSONDecodeError:
                                continue

        for k in ['easy', 'medium', 'hard', 'total']:
            total_summary[k] += group_stats[k]

        all_results.append(group_stats)

    all_results.append(total_summary)

    Path(OUTPUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['group_name', 'easy', 'medium', 'hard', 'total'])
            writer.writeheader()
            writer.writerows(all_results)

        print(f"\nResults saved to: {OUTPUT_CSV}")
        print(f"{'Group':<15} | {'Easy':<6} | {'Med':<6} | {'Hard':<6} | {'Total':<6}")
        print("-" * 50)
        for res in all_results:
            print(f"{res['group_name']:<15} | {res['easy']:<6} | {res['medium']:<6} | {res['hard']:<6} | {res['total']:<6}")

    except IOError as e:
        print(f"Error writing CSV: {e}")


if __name__ == "__main__":
    count_passes_by_group()
