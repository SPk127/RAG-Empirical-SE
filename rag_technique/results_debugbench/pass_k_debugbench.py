import json
import os
import subprocess
import re
import ast
from pathlib import Path
from tqdm import tqdm

# --- Configuration ---
EXPERIMENT_GROUPS_TO_EVALUATE = [
    {
        "pre_processors": ["querytrans"],
        "llm_models": ["all"],
    },
    # Uncomment groups as needed:
    # {
    #     "embedding_models": ["all"],
    #     "llm_models": ["all"],
    # },
    # {
    #     "post_processors": ["reranker", "compression"],
    #     "llm_models": ["all"],
    # },
]
DYNAMIC_KEYS = {"post_processors", "pre_processors", "embedding_models"}
CONFIG_PATH = "../config.json"


def load_dataset_info(dataset_path: str) -> tuple:
    """
    Load all DebugBench dataset information in one pass.
    Returns a dict of test cases and a dict of metadata (difficulty, category).
    """
    test_cases, metadata = {}, {}
    id_field = "id"  # DebugBench uses 'id' as the ID field
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
                task_id = data.get(id_field)
                if task_id is None:
                    continue

                metadata[task_id] = {
                    'difficulty': data.get('difficulty'),
                    'category': data.get('category')
                }

                example_list = data.get('examples', [])
                parsed_examples = []
                for ex_str in example_list:
                    match = re.search(r"Input:\s*(.*?)\n.*Output:\s*([^\n]*)", ex_str, re.DOTALL | re.IGNORECASE)
                    if match:
                        parsed_examples.append({
                            'input': match.group(1).strip(),
                            'expected': match.group(2).strip()
                        })
                if parsed_examples:
                    test_cases[task_id] = parsed_examples
            except (json.JSONDecodeError, TypeError):
                continue
    return test_cases, metadata


def find_main_method_ast(code: str):
    """Use AST to reliably find the first non-__init__ method in the Solution class."""
    try:
        tree = ast.parse(code)
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == 'Solution':
                for class_node in node.body:
                    if isinstance(class_node, ast.FunctionDef) and class_node.name != '__init__':
                        return class_node.name
    except SyntaxError:
        return None
    return None


def run_code_and_check_pass(code_to_run: str, test_cases: list) -> bool:
    """Run all test cases for a single solution; return False on first failure."""
    method_name = find_main_method_ast(code_to_run)
    if not method_name:
        return False

    for case in test_cases:
        input_str_cleaned = case['input'].replace('null', 'None').replace('true', 'True').replace('false', 'False')
        dict_creation_line = f"arg_dict = dict({input_str_cleaned})"
        harness_script = f"""
import json
from typing import List, Optional, Dict, Tuple, Set
{code_to_run}
try:
    {dict_creation_line}
    solver = Solution()
    result = solver.{method_name}(**arg_dict)
    print(json.dumps(result))
except Exception:
    pass
"""
        try:
            process = subprocess.Popen(
                ['python3', '-c', harness_script],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding='utf-8'
            )
            raw_output, _ = process.communicate(timeout=10)
            if process.returncode != 0:
                return False
        except (subprocess.TimeoutExpired, Exception):
            return False

        try:
            expected_str_cleaned = case['expected'].replace('null', 'None').replace('true', 'True').replace('false', 'False')
            expected_obj = ast.literal_eval(expected_str_cleaned)
        except (ValueError, SyntaxError):
            expected_obj = case['expected']

        expected_json_str = json.dumps(expected_obj)
        if raw_output.strip() != expected_json_str:
            return False

    return True


def evaluate_and_save_pass_k(test_cases: dict, metadata: dict, corrected_file: Path, result_file: Path):
    """
    Evaluate a single corrected_file and write per-item pass@1 results.
    Supports resume from checkpoint.
    """
    with open(corrected_file, 'r', encoding='utf-8') as f:
        solutions = [json.loads(line) for line in f if line.strip()]

    existing_ids = set()
    if result_file.exists():
        with open(result_file, 'r', encoding='utf-8') as f:
            for line in f:
                existing_ids.add(json.loads(line)['task_id'])
        if len(existing_ids) >= len(solutions):
            print(f"  - Result file already complete, skipping.")
            return
        print(f"  - Found {len(existing_ids)} evaluated results, resuming.")

    with open(result_file, 'a', encoding='utf-8') as f:
        for solution in tqdm(solutions, desc=f"  -> Evaluating {corrected_file.stem}", leave=False):
            task_id = solution.get('task_id')
            if task_id in existing_ids:
                continue

            code_to_run = solution.get('code_for_evaluation')
            cases_for_this_task = test_cases.get(task_id)
            problem_metadata = metadata.get(task_id, {})

            final_result = {
                'task_id': task_id,
                'passed': False,
                'difficulty': problem_metadata.get('difficulty'),
                'category': problem_metadata.get('category'),
                'was_changed': solution.get('was_changed')
            }

            if code_to_run and cases_for_this_task:
                is_passed = run_code_and_check_pass(code_to_run, cases_for_this_task)
                final_result['passed'] = is_passed

            f.write(json.dumps(final_result) + '\n')
            f.flush()


def main():
    """Main execution function: file discovery and task dispatch."""
    print("--- Starting DebugBench Pass@k batch evaluation ---")

    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        main_config = json.load(f)

    dataset_config = main_config['datasets']['debugbench']
    dataset_path = dataset_config['path']
    all_test_cases, all_metadata = load_dataset_info(dataset_path)
    print(f"Loaded test cases for {len(all_test_cases)} problems and metadata for {len(all_metadata)} tasks.")

    files_to_process = []
    for group in EXPERIMENT_GROUPS_TO_EVALUATE:
        for technic_root, technic_keys in group.items():
            if not isinstance(technic_keys, list):
                continue

            all_technic_keys = list(main_config.get(technic_root, {}).keys())
            technic_names = all_technic_keys if "all" in technic_keys else technic_keys

            for technic_name in technic_names:
                technic_config = main_config.get(technic_root, {}).get(technic_name, {})
                base_dir = technic_config.get("base_dir_prefix")
                if not base_dir:
                    continue

                corrected_dir = Path(base_dir) / dataset_config['dir_suffix'] / "llms_ans_gpt4o"
                if corrected_dir.exists():
                    files_to_process.extend(list(corrected_dir.glob("corrected_*.jsonl")))

    unique_files = sorted(list(set(files_to_process)))
    print(f"\nFound {len(unique_files)} corrected files to evaluate.")

    for i, corrected_file in enumerate(unique_files):
        print(f"\n[{i}/{len(unique_files)}] Processing: {corrected_file}")

        pass_dir = corrected_file.parent.parent / "pass_k_gpt4o"
        pass_dir.mkdir(exist_ok=True)

        result_file_path = pass_dir / corrected_file.name.replace("corrected_", "pass@1_")
        evaluate_and_save_pass_k(all_test_cases, all_metadata, corrected_file, result_file_path)

    print("\n--- All DebugBench Pass@k evaluation tasks complete! ---")


if __name__ == "__main__":
    main()
