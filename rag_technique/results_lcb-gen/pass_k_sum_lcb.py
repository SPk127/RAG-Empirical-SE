import json
import csv
from pathlib import Path

# --- CONFIGURATION ---


DIFFICULTY_WEIGHTS = {
    "easy": 0.1818,
    "medium": 0.3636,
    "hard": 0.4545,
}


GROUPS_TO_EVALUATE = {
    "embedder": {
        "embedding_models": ["all"],
        "llm_models": ["qwen25"],
        "dataset": "livecodebench-gen",
    },
    "generator": {
        "embedding_models": ["gte", "no_embedder"],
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
CONFIG_PATH = Path("../config.json")
SUMMARY_DIR = Path(".")   # Current directory = results_lcb-gen/


def calculate_weighted_score(pass_file: Path, weights: dict) -> dict:
    """"""
    stats = {
        "easy": {'total': 0, 'passed': 0},
        "medium": {'total': 0, 'passed': 0},
        "hard": {'total': 0, 'passed': 0}
    }

    if not pass_file.exists():
        return {}

    try:
        with open(pass_file, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                item = json.loads(line)
                
                
                difficulty = item.get('difficulty', 'unknown')
                if difficulty: 
                    difficulty = difficulty.lower()
                
                if difficulty in stats:
                    stats[difficulty]['total'] += 1
                    if item.get('passed', False):
                        stats[difficulty]['passed'] += 1
    except Exception as e:
        print(f"Error reading {pass_file.name}: {e}")
        return {}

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


if __name__ == "__main__":
    print("Starting LCB evaluation summary with weighted scoring...")
    print(f"Using weights: {DIFFICULTY_WEIGHTS}\n")
    
    if not CONFIG_PATH.exists():
        print(f"Error: Config file not found at {CONFIG_PATH}")
        exit(1)

    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        main_config = json.load(f)
    
    
    lcb_suffix = main_config['datasets']['livecodebench-gen']['dir_suffix']
    
    
    for technic_root, group in GROUPS_TO_EVALUATE.items():
        print("\n" + "="*80)
        pass  # print removed

        
        try:
            technic_key_group = DYNAMIC_KEYS.intersection(group.keys()).pop()
        except KeyError:
            print(f"Skipping {technic_root}: No dynamic key found.")
            continue

        
        technic_names = list(main_config[technic_key_group].keys()) if "all" in group[technic_key_group] else group[technic_key_group]
        llm_keys = list(main_config['llm_models'].keys()) if "all" in group['llm_models'] else group['llm_models']
        
        
        SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
        summary_csv_path = SUMMARY_DIR / f"result_{technic_root}_lcb.csv"
        summary_results = []
        
        
        for technic_name in technic_names:
            for llm_key in llm_keys:
                
                base_dir_prefix = main_config[technic_key_group][technic_name].get('base_dir_prefix')
                if not base_dir_prefix: continue
                
                pass_dir = Path(base_dir_prefix) / lcb_suffix / "pass_k"
                
                if not pass_dir.exists(): continue
                
                llm_name_simple = main_config['llm_models'][llm_key]['name_simplify']
                file_pattern = f"pass@1_*_{llm_name_simple}_*.jsonl"
                pass_files = sorted(pass_dir.glob(file_pattern))
                
                for pass_file in pass_files:
                    print(f"---> Analyzing file: {pass_file.name}")
                    
                    score_data = calculate_weighted_score(pass_file, DIFFICULTY_WEIGHTS)
                    
                    if not score_data:
                        print(f"     Skipping {pass_file.name} (no data found).")
                        continue
                    
                    result_row = {
                        "technic_type": technic_key_group,
                        "technic_name": technic_name,
                        "file_name": pass_file.name,
                        "num_problems": score_data['num_problems'],
                        "score": f"{score_data['score']:.4f}",
                    }
                    summary_results.append(result_row)
        
        
        if summary_results:
            print(f"\nSaving results for '{technic_root}' to {summary_csv_path}")
            fieldnames = ["technic_type", "technic_name", "file_name", "num_problems", "score", "pass_rate"]
            with open(summary_csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(summary_results)
            print("Save successful.")
        else:
            print(f"No results found for group '{technic_root}'.")

    print("\n--- All LCB dataset evaluation summary tasks are complete! ---")