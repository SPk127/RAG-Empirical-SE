import json
import csv
import os
from pathlib import Path
from typing import Dict, Optional

# --- CONFIGURATION ---

DIFFICULTY_WEIGHTS = {
    "introductory": 0.1818,
    "interview": 0.3636,
    "competition": 0.4545,
}

GROUPS_TO_EVALUATE = {
    # "embedder": {
    #     "embedding_models": ["all"],
    #     "llm_models": ["qwen25"],
    # },
    # "generator": {
    #     "embedding_models": ["gte", "no_embedder"],
    #     "llm_models": ["all"],
    # },
    "querytrans": {
        "pre_processors": ["querytrans"],
        "llm_models": ["qwen25"],
    },
    # "rerank": {
    #     "post_processors": ["reranker"],
    #     "llm_models": ["qwen25"],
    # },
    # "compression": {
    #     "post_processors": ["compression"],
    #     "llm_models": ["qwen25"],
    # },
}

DYNAMIC_KEYS = {"post_processors", "pre_processors", "embedding_models"}
CONFIG_PATH = Path("../config.json")
SUMMARY_DIR = Path(".")   # Current directory = results_apps/


def calculate_weighted_score(pass_file: Path, weights: Dict[str, float]) -> Optional[Dict]:
    """"""
    if not pass_file.exists():
        return None

    # Initialize statistics dict
    stats = {
        "introductory": {'total': 0, 'passed': 0},
        "interview": {'total': 0, 'passed': 0},
        "competition": {'total': 0, 'passed': 0}
    }

    try:
        with open(pass_file, 'r', encoding='utf-8') as f:
            
            pass_data = (json.loads(line) for line in f if line.strip())
            
            for item in pass_data:
                difficulty = item.get('difficulty')
                if difficulty in stats:
                    stats[difficulty]['total'] += 1
                    if item.get('passed', False):
                        stats[difficulty]['passed'] += 1
    except Exception as e:
        pass  # print removed
        return None

    total_achieved_score = 0.0
    total_possible_score = 0.0
    total_problems = 0

    for difficulty, counts in stats.items():
        weight = weights.get(difficulty, 0)
        if weight > 0:
            total_achieved_score += counts['passed'] * weight
            total_possible_score += counts['total'] * weight
            total_problems += counts['total']

    if total_possible_score == 0:
        return None

    
    normalized_score = (total_achieved_score / total_possible_score) * 100

    return {
        "score": normalized_score,
        "num_problems": total_problems
    }


def main():
    print("Starting evaluation summary with normalized weighted scoring...")
    print(f"Using weights: {DIFFICULTY_WEIGHTS}\n")

    if not CONFIG_PATH.exists():
        print(f"Error: Config file not found at {CONFIG_PATH}")
        return

    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        main_config = json.load(f)

    
    for technic_root, group in GROUPS_TO_EVALUATE.items():
        print("\n" + "="*80)
        print(f"### Aggregating dimension: {technic_root.upper()} ###")

        
        try:
            technic_key_group = DYNAMIC_KEYS.intersection(group.keys()).pop()
        except KeyError:
            print(f"Skipping invalid group: {technic_root}")
            continue

        
        technic_names = list(main_config[technic_key_group].keys()) if "all" in group[technic_key_group] else group[technic_key_group]
        llm_keys = list(main_config['llm_models'].keys()) if "all" in group['llm_models'] else group['llm_models']

        
        summary_csv_path = SUMMARY_DIR / f"result_{technic_root}_apps_gpt4o.csv"
        summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
        summary_results = []

        
        for technic_name in technic_names:
            for llm_key in llm_keys:
                
                technic_config = main_config.get(technic_key_group, {}).get(technic_name)
                if not technic_config:
                    continue
                
                base_dir = Path(technic_config['base_dir_prefix'])
                pass_dir = base_dir / "apps_gen" / "pass_k_gpt4o"

                if not pass_dir.exists():
                    continue

                llm_name_simple = main_config['llm_models'][llm_key]['name_simplify']
                file_pattern = f"pass@1_*_{llm_name_simple}_*.jsonl"
                pass_files = sorted(pass_dir.glob(file_pattern))

                for pass_file in pass_files:
                    print(f"---> Analyzing file: {pass_file.name}")

                    score_data = calculate_weighted_score(pass_file, DIFFICULTY_WEIGHTS)
                    
                    if not score_data:
                        print(f"     Skipping {pass_file.name} (no valid data found).")
                        continue

                    summary_results.append({
                        "technic_type": technic_key_group,
                        "technic_name": technic_name,
                        "file_name": pass_file.name,
                        "num_problems": score_data['num_problems'],
                        "score": f"{score_data['score']:.4f}",
                    })

        
        if summary_results:
            print(f"\nSaving results for '{technic_root}' to {summary_csv_path}")
            fieldnames = ["technic_type", "technic_name", "file_name", "num_problems", "score"]
            try:
                with open(summary_csv_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(summary_results)
                print("Save successful.")
            except Exception as e:
                print(f"Error saving CSV: {e}")
        else:
            print(f"No results found for group '{technic_root}'.")

    print("\n--- All APPS dataset evaluation summary tasks are complete! ---")


if __name__ == "__main__":
    main()