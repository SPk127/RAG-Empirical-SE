import os
import json
import csv
from pathlib import Path
from tqdm import tqdm
from codebleu import calc_codebleu

# --- Configuration ---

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
SUMMARY_DIR = "."   # Output directory (current directory = results_lcb-repair/)
CONFIG_PATH = "../config.json"
WEIGHTS = {'easy': 0.1818, 'medium': 0.3636, 'hard': 0.4545}


def load_dataset_metadata(dataset_path: Path, id_field: str) -> tuple:
    """Load reference answers (correct_code) and metadata from livecodebench-repair dataset."""
    references, metadata = {}, {}
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            task_id = data.get(id_field)
            if task_id is not None:
                references[task_id] = data['correct_code']
                metadata[task_id] = {
                    'difficulty': data['difficulty'],
                    'category': data['bug_category']
                }
    return references, metadata


def calculate_pass_rates(pass_k_file: Path, metadata_map: dict) -> dict:
    """
    Compute weighted-average pass rate and per-category pass rates
    from a pass@1 result file.
    """
    if not pass_k_file.exists():
        return {}

    stats = {
        'difficulty': {'easy': [0, 0], 'medium': [0, 0], 'hard': [0, 0]},
        'category': {
            'Variable Misuse': [0, 0], 'Condition Error': [0, 0],
            'Computation Error': [0, 0], 'Index/Range Error': [0, 0]
        }
    }

    with open(pass_k_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
                task_id = data.get('task_id')
                is_passed = data.get('passed', False)

                meta = metadata_map.get(task_id)
                if not meta:
                    continue
                difficulty = meta['difficulty']
                category = meta['category']

                if difficulty in stats['difficulty']:
                    stats['difficulty'][difficulty][0] += 1
                    if is_passed:
                        stats['difficulty'][difficulty][1] += 1

                if category in stats['category']:
                    stats['category'][category][0] += 1
                    if is_passed:
                        stats['category'][category][1] += 1
            except (json.JSONDecodeError, TypeError):
                continue

    results = {}

    weighted_sum = sum(stats['difficulty'][d][1] * w for d, w in WEIGHTS.items())
    total_weight = sum(stats['difficulty'][d][0] * w for d, w in WEIGHTS.items())
    weighted_avg = (weighted_sum / total_weight * 100) if total_weight > 0 else 0
    results['pass_rate_weighted_avg'] = f"{weighted_avg:.2f}"

    for category, (total, passed) in stats['category'].items():
        pass_rate = (passed / total * 100) if total > 0 else 0
        key_name = f"pass_rate_{category.replace(' ', '_')}"
        results[key_name] = f"{pass_rate:.2f}%"

    return results


def main():
    """Main execution function for batch LCB-repair evaluation (CodeBLEU + Pass@k)."""
    print("--- Starting LCB-repair comprehensive evaluation (CodeBLEU + Pass@k) ---")

    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        main_config = json.load(f)

    dataset_config = main_config['datasets']['livecodebench-repair']
    dataset_path = Path(dataset_config['path'])
    ground_truth_map, metadata_map = load_dataset_metadata(dataset_path, dataset_config['id_field'])

    for technic_root, group in GROUPS_TO_EVALUATE.items():
        print(f"\n### Evaluating dimension: {technic_root.upper()} ###")

        technic_key = DYNAMIC_KEYS.intersection(group.keys()).pop()
        technics = list(main_config[technic_key].keys()) if "all" in group[technic_key] else group[technic_key]
        llm_models = list(main_config['llm_models'].keys()) if "all" in group['llm_models'] else group['llm_models']

        summary_results = []

        for technic_name in tqdm(technics, desc=f"Processing technics in '{technic_root}'"):
            base_dir_prefix = Path(main_config[technic_key][technic_name]['base_dir_prefix'])

            for llm_key in llm_models:
                llm_name_simple = main_config['llm_models'][llm_key]['name_simplify']
                ans_dir = base_dir_prefix / dataset_config['dir_suffix'] / "llms_ans"
                if not ans_dir.exists():
                    continue
                answer_files = ans_dir.glob(f"corrected_*_{llm_name_simple}_*.jsonl")

                for answer_file in sorted(answer_files):
                    # --- CodeBLEU computation ---
                    with open(answer_file, 'r', encoding='utf-8') as f:
                        generated_data = [json.loads(line) for line in f if line.strip()]

                    predictions_list, references_list = [], []
                    for item in generated_data:
                        task_id = item['task_id']
                        predicted_code = item['code_for_evaluation']
                        reference_code = ground_truth_map.get(task_id)
                        if predicted_code and reference_code:
                            predictions_list.append(predicted_code)
                            references_list.append([reference_code])

                    if not predictions_list:
                        continue

                    codebleu_scores = calc_codebleu(references_list, predictions_list, lang="python")

                    # --- Pass@k computation ---
                    pass_k_dir = answer_file.parent.parent / "pass_k"
                    pass_k_file = pass_k_dir / answer_file.name.replace("corrected_", "pass@1_")
                    pass_k_scores = calculate_pass_rates(pass_k_file, metadata_map)

                    # --- Aggregate results ---
                    result_row = {
                        "technic_type": technic_key,
                        "technic_name": technic_name,
                        "file_name": answer_file.name,
                        "num_samples": len(predictions_list),
                        "codebleu": f"{codebleu_scores.get('codebleu', 0):.4f}",
                        **pass_k_scores,
                    }
                    summary_results.append(result_row)

        if not summary_results:
            print(f"  - No evaluable result files found for dimension '{technic_root}'.")
            continue

        summary_csv_path = Path(SUMMARY_DIR) / f"result_{technic_root}_lcb.csv"
        summary_csv_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"\nSaving {technic_root} dimension results to {summary_csv_path}")
        with open(summary_csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=summary_results[0].keys())
            writer.writeheader()
            writer.writerows(summary_results)
        print("Saved successfully.")


if __name__ == "__main__":
    main()
