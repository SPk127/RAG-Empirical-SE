import json
import os
import subprocess
from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Any

# --- Configuration ---
EXPERIMENT_GROUPS_TO_EVALUATE = [
    {
        "embedding_models": ["all"],
    }
]

CONFIG_PATH = "../config.json"
# Resolved relative to the datasets section in config.json
HUMANEVALPACK_DATASET_KEY = "humanevalpack"


def load_humaneval_tasks(dataset_path: str) -> Dict[str, Dict[str, Any]]:
    """Load HumanEvalPack dataset, keyed by task_id."""
    tasks = {}
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            task_data = json.loads(line)
            tasks[task_data['task_id']] = task_data
    return tasks


def load_solutions(file_path: Path) -> List[Dict[str, Any]]:
    """Load corrected solution list from a JSONL file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def run_test_script(full_code: str) -> str:
    """
    Run a complete Python script (function + tests) in a subprocess.
    Returns 'PASSED', 'FAILED', or 'TIMEOUT'.
    """
    try:
        result = subprocess.run(
            ['python3', '-c', full_code],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0:
            return 'PASSED'
        else:
            return 'FAILED'
    except subprocess.TimeoutExpired:
        return 'TIMEOUT'
    except Exception as e:
        return f'EXECUTION_EXCEPTION: {e}'


def evaluate_pass_at_1(humaneval_tasks: Dict[str, Dict], solutions: List[Dict], result_file: Path):
    """Evaluate pass@1 and write results to file, with checkpoint resume."""
    existing_ids = set()
    if result_file.exists():
        with open(result_file, 'r', encoding='utf-8') as f:
            existing_ids = {json.loads(line)['task_id'] for line in f if line.strip()}
        if len(existing_ids) >= len(solutions):
            print(f"All {len(solutions)} problems already evaluated, skipping this file.")
            return
        print(f"Found {len(existing_ids)} evaluated results, resuming.")

    with open(result_file, 'a', encoding='utf-8') as f:
        for solution in tqdm(solutions, desc=f"Evaluating {result_file.stem}"):
            task_id = solution['task_id']

            if task_id in existing_ids:
                continue

            task_data = humaneval_tasks[task_id]
            generated_function = solution['code_for_evaluation']

            final_result = {
                'task_id': task_id,
                'passed': False,
                'was_changed': solution['was_changed'],
                'bug_type': task_data['bug_type'],
            }

            test_script = task_data["test"]
            full_script_to_run = generated_function + "\n\n" + test_script

            run_result = run_test_script(full_script_to_run)

            if run_result == 'PASSED':
                final_result['passed'] = True

            f.write(json.dumps(final_result) + '\n')
            f.flush()


if __name__ == "__main__":
    print("--- Starting HumanEvalPack Pass@1 evaluation ---")
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        main_config = json.load(f)

    dataset_config = main_config["datasets"][HUMANEVALPACK_DATASET_KEY]
    humaneval_tasks_map = load_humaneval_tasks(dataset_config["path"])
    print(f"Loaded {len(humaneval_tasks_map)} HumanEvalPack tasks.")

    files_to_process = []
    dataset_dir_suffix = dataset_config["dir_suffix"]

    for group in EXPERIMENT_GROUPS_TO_EVALUATE:
        for technic_root, technic_keys in group.items():
            all_technic_keys = list(main_config[technic_root].keys())
            technic_keys_to_run = all_technic_keys if "all" in technic_keys else technic_keys

            for technic_key in technic_keys_to_run:
                if technic_key not in main_config[technic_root]:
                    continue

                technic_config = main_config[technic_root][technic_key]
                corrected_dir = Path(technic_config["base_dir_prefix"]) / dataset_dir_suffix / "llms_ans"

                if corrected_dir.exists():
                    files_to_process.extend(list(corrected_dir.glob("corrected_*.jsonl")))

    unique_files = sorted(list(set(files_to_process)))
    if not unique_files:
        print("\n--- No files to evaluate found. Check configuration and paths. ---")
    else:
        print(f"\n--- Found {len(unique_files)} corrected files to evaluate ---")

    for corrected_file in unique_files:
        pass_dir = corrected_file.parent.parent / "pass_k"
        pass_dir.mkdir(exist_ok=True)
        result_file_path = pass_dir / corrected_file.name.replace("corrected_", "pass@1_")

        print(f"\nProcessing: {corrected_file}")
        solutions_to_evaluate = load_solutions(corrected_file)

        if not solutions_to_evaluate:
            print("File is empty, skipping.")
            continue

        evaluate_pass_at_1(humaneval_tasks_map, solutions_to_evaluate, result_file_path)

    print("\n--- All HumanEvalPack Pass@1 evaluation tasks complete! ---")
