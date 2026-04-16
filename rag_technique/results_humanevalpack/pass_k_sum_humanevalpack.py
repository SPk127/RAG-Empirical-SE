import json
import os
import csv
from pathlib import Path
from tqdm import tqdm





GROUPS_TO_EVALUATE = {
    "embedder": {
        "embedding_models": ["all"],
        "llm_models": ["qwen25"],
    },
    # "generator": {
    #     "embedding_models": ["gte", "no_embedder"],
    #     "llm_models": ["all"],
    # },
    # "querytrans": {
    #     "pre_processors": ["querytrans"],
    #     "llm_models": ["qwen25"],
    # },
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


CONFIG_PATH = "../config.json"
SUMMARY_DIR = "."   # Current directory = results_humanevalpack/


def calculate_pass_rate_by_bug_type(pass_file: Path) -> dict:
    """"""
    
    stats = {
        # 'missing logic', 'excess logic', 'value misuse', 
        # 'operator misuse', 'variable misuse', 'function misuse'
    }

    if not pass_file.exists():
        return {}

    with open(pass_file, 'r', encoding='utf-8') as f:
        pass_data = [json.loads(line) for line in f if line.strip()]

    
    for item in pass_data:
        bug_type = item.get('bug_type')
        if not bug_type:
            continue

        
        if bug_type not in stats:
            stats[bug_type] = {'total': 0, 'passed': 0}
        
        stats[bug_type]['total'] += 1
        if item.get('passed', False):
            stats[bug_type]['passed'] += 1
            
    
    overall_passed = sum(d['passed'] for d in stats.values())
    overall_total = sum(d['total'] for d in stats.values())
    
    if overall_total == 0:
        return {}

    
    results = {
        "overall_pass_rate": f"{(overall_passed / overall_total) * 100:.2f}%" if overall_total > 0 else "0.00%",
        "overall_passed": overall_passed,
        "overall_total": overall_total,
    }

    
    # for bug_type, data in stats.items():
    #     pass_rate = (data['passed'] / data['total']) * 100 if data['total'] > 0 else 0
    #     results[f"{bug_type}_pass_rate"] = f"{pass_rate:.2f}%"
    #     results[f"{bug_type}_ratio"] = f"{data['passed']}/{data['total']}"

    return results


if __name__ == "__main__":
    pass  # print removed
    
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        main_config = json.load(f)
    
    
    for technic_root, group in GROUPS_TO_EVALUATE.items():
        print("\n" + "="*80)
        pass  # print removed

        
        technic_key_group = DYNAMIC_KEYS.intersection(group.keys()).pop()
        technic_names = list(main_config[technic_key_group].keys()) if "all" in group[technic_key_group] else group[technic_key_group]
        llm_keys = list(main_config['llm_models'].keys()) if "all" in group['llm_models'] else group['llm_models']
        
        summary_csv_path = Path(SUMMARY_DIR) / f"result_{technic_root}_humaneval.csv"
        summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
        summary_results = []
        
        
        for technic_name in technic_names:
            for llm_key in llm_keys:
                if technic_name not in main_config[technic_key_group]: continue
                
                base_dir = Path(main_config[technic_key_group][technic_name]['base_dir_prefix'])
                
                dataset_suffix = main_config['datasets']['humanevalpack']['dir_suffix']
                pass_dir = base_dir / dataset_suffix / "pass_k"
                
                if not pass_dir.exists(): continue
                
                llm_name_simple = main_config['llm_models'][llm_key]['name_simplify']
                file_pattern = f"pass@1_*_{llm_name_simple}_*.jsonl"
                pass_files = sorted(pass_dir.glob(file_pattern))
                
                for pass_file in pass_files:
                    pass  # print removed
                    
                    
                    score_data = calculate_pass_rate_by_bug_type(pass_file)
                    if not score_data:
                        pass  # print removed
                        continue

                    
                    result_row = {
                        "technic_type": technic_root,
                        "technic_name": technic_name,
                        "file_name": pass_file.stem,
                        "total": score_data["overall_total"],
                        "pass_rate": score_data["overall_pass_rate"],
                    }
                    summary_results.append(result_row)
        
        if summary_results:
            pass  # print removed
            
            fieldnames = sorted(list(summary_results[0].keys()), key=lambda x: (
                'overall' not in x, 'technic' not in x, 'llm' not in x, 'file' not in x
            ))
            
            with open(summary_csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(summary_results)
            pass  # print removed

    pass  # print removed
