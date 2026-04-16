import json
import os
import sys
import subprocess
import tempfile
from pathlib import Path
from tqdm import tqdm
from typing import List, Dict, Tuple

# ================= Configuration =================

EXPERIMENT_GROUPS_TO_EVALUATE = [
    {
        "embedding_models": ["all"],
        # "pre_processors": ["all"],
        # "post_processors": ["all"],
    }
]

CONFIG_PATH = "../config.json"
TIMEOUT_SECONDS = 5  # Per-test-case timeout


def load_lcb_test_cases(config: dict) -> dict:
    """
    Load LCB-Gen test cases from the path specified in config.
    Returns: {task_id_str: {'test_cases': [...], 'difficulty': str}}
    """
    lcb_config = config['datasets'].get('livecodebench-gen')
    path = Path(lcb_config['path'])
    cases = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line)
                task_id = str(item['id'])
                cases[task_id] = {
                    'test_cases': item['test_cases'],
                    'difficulty': item['difficulty']
                }
            except json.JSONDecodeError:
                continue
    return cases


def load_solutions_for_evaluation(corrected_file: Path) -> list:
    """Load corrected solution file."""
    solutions = []
    with open(corrected_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                solutions.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return solutions


def run_test_cases(code: str, test_cases: List[Dict]) -> Tuple[bool, str]:
    """
    Run generated code against all test cases using a temporary file for isolation.
    Returns: (passed_all: bool, error_message: str)
    """
    if not code:
        return False, "No code provided"

    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as tmp:
        tmp.write(code)
        tmp_path = tmp.name

    try:
        for i, case in enumerate(test_cases):
            inp = case.get('input', '')
            expected_out = case.get('output', '').strip()

            try:
                process = subprocess.run(
                    [sys.executable, tmp_path],
                    input=inp,
                    capture_output=True,
                    text=True,
                    timeout=TIMEOUT_SECONDS
                )

                if process.returncode != 0:
                    return False, f"Runtime Error on input {i}: {inp[:50]}...\nError: {process.stderr}"

                actual_out = process.stdout.strip()
                if actual_out != expected_out:
                    return False, f"Wrong Answer on input {i}: {inp[:50]}...\nExpected: {expected_out}\nGot: {actual_out}"

            except subprocess.TimeoutExpired:
                return False, f"Time Limit Exceeded on input {i}: {inp[:50]}..."

        return True, "Passed all tests"

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def evaluate_pass_at_1(all_cases: dict, solutions: list, result_file: Path):
    """Evaluate pass@1 and write results to file. Supports checkpoint resume."""
    existing_ids = set()
    if result_file.exists():
        with open(result_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    existing_ids.add(str(data['task_id']))
                except json.JSONDecodeError as e:
                    print(f"Warning: corrupted data at line {i+1} in {result_file.name}, skipped. Error: {e}")
                    continue
        if len(existing_ids) == len(solutions):
            print(f"All {len(existing_ids)} problems already evaluated, skipping this file.")
            return
        print(f"Found {len(existing_ids)} evaluated results, resuming.")

    with open(result_file, 'a', encoding='utf-8') as f:
        for solution in tqdm(solutions, desc=f"Evaluating {result_file.stem}"):
            task_id = str(solution['task_id'])

            if task_id in existing_ids:
                continue

            code_to_run = solution.get('code_for_evaluation')
            ref_data = all_cases.get(task_id)

            final_result = {
                'task_id': int(task_id) if task_id.isdigit() else task_id,
                'passed': False,
                'difficulty': solution.get('difficulty'),
                'was_changed': solution.get('was_changed'),
                'error_msg': ""
            }

            if not code_to_run or not ref_data:
                final_result['error_msg'] = "No code or no reference data"
                f.write(json.dumps(final_result) + '\n')
                continue

            passed, msg = run_test_cases(code_to_run, ref_data['test_cases'])
            final_result['passed'] = passed
            final_result['error_msg'] = msg if not passed else ""

            f.write(json.dumps(final_result) + '\n')
            f.flush()


if __name__ == "__main__":
    print("--- Starting LCB-Gen Pass@1 evaluation ---")

    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        main_config = json.load(f)

    print("Loading LCB test cases...")
    all_lcb_cases = load_lcb_test_cases(main_config)
    print(f"Loaded test cases for {len(all_lcb_cases)} problems.")

    lcb_dir_suffix = main_config['datasets']['livecodebench-gen']['dir_suffix']
    files_to_process = []

    for group in EXPERIMENT_GROUPS_TO_EVALUATE:
        for technic_root, technic_keys in group.items():
            if technic_root not in main_config:
                print(f"Warning: '{technic_root}' not found in config, skipping.")
                continue

            all_technic_keys = list(main_config[technic_root].keys())
            target_keys = all_technic_keys if "all" in technic_keys else technic_keys

            for key in target_keys:
                technic_config = main_config[technic_root][key]
                if "base_dir_prefix" not in technic_config:
                    continue

                base_dir = Path(technic_config["base_dir_prefix"])
                ans_dir = base_dir / lcb_dir_suffix / "llms_ans"

                if ans_dir.exists():
                    files_to_process.extend(list(ans_dir.glob("corrected_*.jsonl")))

    unique_files = sorted(list(set(files_to_process)))
    print(f"\n--- Found {len(unique_files)} files to evaluate ---")

    for corrected_file in unique_files:
        pass_dir = corrected_file.parent.parent / "pass_k"
        pass_dir.mkdir(exist_ok=True)
        output_name = corrected_file.name.replace("corrected_", "pass@1_")
        result_file_path = pass_dir / output_name

        print(f"\nProcessing: {corrected_file}")
        solutions = load_solutions_for_evaluation(corrected_file)

        if not solutions:
            print("File is empty or failed to parse, skipping.")
            continue

        evaluate_pass_at_1(all_lcb_cases, solutions, result_file_path)

    print("\n--- All LCB-Gen Pass@1 evaluation tasks complete! ---")
