import json
import os
import subprocess
import tempfile
from tqdm import tqdm
from pathlib import Path

EXPERIMENT_GROUPS_TO_EVALUATE = [
    {
        "pre_processors": ["all"],
    }
]

CONFIG_PATH = "../config.json"
APPS_DATASET_PATH = "dataset/code_gen/apps.jsonl"


def load_test_cases() -> dict:
    """Load APPS test cases."""
    cases = {}
    # Try to resolve dataset path relative to config.json location
    config_dir = Path(CONFIG_PATH).parent
    dataset_path = config_dir / APPS_DATASET_PATH
    if not dataset_path.exists():
        dataset_path = Path(APPS_DATASET_PATH)

    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                apps_data = json.loads(line)
                input_output_str = apps_data.get('input_output')
                if input_output_str:
                    input_output = json.loads(input_output_str)
                    cases[apps_data['problem_id']] = [
                        {'input': inp, 'expected': out}
                        for inp, out in zip(input_output['inputs'], input_output['outputs'])
                    ]
            except (json.JSONDecodeError, TypeError):
                continue
    return cases

def load_solutions_for_evaluation(corrected_file: Path) -> list:
    """Load corrected and prepared solutions."""
    solutions = []
    with open(corrected_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                solutions.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return solutions

def run_code(code: str, test_input: str) -> str:
    """Run Python code in memory and return output."""
    try:
        process = subprocess.Popen(
            ['python3', '-c', code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        stdout, stderr = process.communicate(
            input=str(test_input),
            timeout=5
        )

        if process.returncode != 0:
            return 'RUNTIME_ERROR'
        return stdout.strip()
    except subprocess.TimeoutExpired:
        process.kill()
        return 'TIMEOUT'
    except Exception:
        return 'EXCEPTION'


def evaluate_pass_at_1(test_cases: dict, solutions: list, result_file: Path):
    """
    Evaluate pass@1 and write results to file.
    """
    existing_ids = set()
    if result_file.exists():
        with open(result_file, 'r', encoding='utf-8') as f:
            existing_ids = {json.loads(line)['task_id'] for line in f if line.strip()}
        if len(existing_ids) == len(solutions):
            print(f"All {len(existing_ids)} problems evaluated, skipping this file.")
            return
        print(f"Found {len(existing_ids)} evaluated results, resuming.")

    with open(result_file, 'a', encoding='utf-8') as f:
        for solution in tqdm(solutions, desc=f"Evaluating {result_file.stem}"):
            task_id = solution['task_id']

            if task_id in existing_ids:
                continue

            code_to_run = solution.get('code_for_evaluation')

            final_result = {
                'task_id': task_id,
                'passed': False,
                'difficulty': solution.get('difficulty'),
                'was_changed': solution.get('was_changed')
            }

            if not code_to_run:
                f.write(json.dumps(final_result) + '\n')
                continue

            cases = test_cases.get(task_id, [])
            if not cases:
                f.write(json.dumps(final_result) + '\n')
                continue

            all_tests_passed_for_this_solution = True
            for case in cases:
                output = run_code(code_to_run, case['input'])

                expected_output_str = str(case['expected']).strip()
                output_str = str(output).strip()

                if output_str != expected_output_str:
                    all_tests_passed_for_this_solution = False
                    break

            final_result['passed'] = all_tests_passed_for_this_solution
            f.write(json.dumps(final_result) + '\n')
            f.flush()

if __name__ == "__main__":
    print("--- Starting Pass@1 evaluation ---")
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        main_config = json.load(f)

    all_test_cases = load_test_cases()
    print(f"Loaded test cases for {len(all_test_cases)} problems.")

    files_to_process = []
    for group in EXPERIMENT_GROUPS_TO_EVALUATE:
        for technic_root, technic_keys in group.items():
            all_technic_keys = list(main_config[technic_root].keys())
            technic_keys = all_technic_keys if "all" in technic_keys else technic_keys
            for technic_key in technic_keys:
                technic_config = main_config[technic_root][technic_key]
                corrected_dir = Path(technic_config["base_dir_prefix"]) / "apps_gen" / "llms_ans"
                if corrected_dir.exists():
                    pattern = f"corrected_*.jsonl"
                    files_to_process.extend(list(corrected_dir.glob(pattern)))

    unique_files = sorted(list(set(files_to_process)))
    print(f"\n--- Found {len(unique_files)} corrected files to evaluate ---")

    for corrected_file in unique_files:
        pass_dir = corrected_file.parent.parent / "pass_k"
        pass_dir.mkdir(exist_ok=True)
        result_file_path = pass_dir / corrected_file.name.replace("corrected_", "pass@1_")

        print(f"\nProcessing: {corrected_file}")
        solutions_to_evaluate = load_solutions_for_evaluation(corrected_file)

        if not solutions_to_evaluate:
            print(f"File is empty, skipping.")
            continue

        evaluate_pass_at_1(all_test_cases, solutions_to_evaluate, result_file_path)

    print("\n--- All Pass@1 evaluation tasks complete! ---")
