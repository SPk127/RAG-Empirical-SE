import json
import os
import re
import subprocess
import tempfile
from tqdm import tqdm
from pathlib import Path
import ast
from generate import Generator
from prompt import PromptBuilder


CORRECTION_MODEL_KEY = "deepseek_v3"
CORRECTION_API_KEY_NAME = ["api_key"]
EXPERIMENT_GROUPS_TO_CORRECT = [
    {
        "pre_processors": ["querytrans"],
        # "embedding_models": ["all"],
        "post_processors": ["reranker", "compression"]
    }
]
LAST_DIR = "llms_ans"
DATASET_KEY = "livecodebench-repair"
CONFIG_PATH = "config.json"

def run_static_tool(code: str, tool: str = 'black') -> tuple:
    try:
        process = subprocess.run(
            [tool, "-q", "-"], input=code, text=True, capture_output=True, check=True
        )
        formatted_code = process.stdout
        was_changed = (code != formatted_code)
        return formatted_code, was_changed
    except (subprocess.CalledProcessError, FileNotFoundError):
        return code, False

def check_syntax(code: str) -> bool:
    """Check if code has syntax errors using ast.parse."""
    if not code: return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False

def process_file_hybrid(generator: Generator, answer_file: Path):
    """Process a single ans_...jsonl file using hybrid mode."""
    corrected_file = answer_file.parent / answer_file.name.replace("ans_", "corrected_")

    processed_ids = set()
    if corrected_file.exists():
        with open(corrected_file, 'r', encoding='utf-8') as f_check:
            processed_ids.update(
                data.get('task_id') for line in f_check
                if (data := json.loads(line)).get("code_for_evaluation")
            )

    prompt_builder = PromptBuilder()
    code_pattern = r"```python(.*?)```"
    json_pattern = r"```json(.*?)```"

    with open(answer_file, 'r', encoding='utf-8') as f_in, \
         open(corrected_file, 'a', encoding='utf-8') as f_out:

        lines_to_process = []
        for line in f_in:
            if json.loads(line)['task_id'] not in processed_ids:
                lines_to_process.append(line)

        if not lines_to_process:
            return

        for line in tqdm(lines_to_process, desc=f"Correcting {answer_file.stem}"):
            try:
                llm_data = json.loads(line)
                task_id = llm_data["task_id"]
                raw_response = llm_data.get("response", "")
                output_data = {}
                if DATASET_KEY == "apps":
                    output_data = {"task_id": task_id, "difficulty": llm_data.get("difficulty")}
                elif DATASET_KEY.startswith("livecodebench"):
                    output_data = {"task_id": task_id, "difficulty": llm_data.get("difficulty")}
                elif DATASET_KEY == "humanevalpack":
                    output_data = {"task_id": task_id}
                elif DATASET_KEY == "debugbench":
                    output_data = {"task_id": task_id}

                matches = re.findall(code_pattern, raw_response, re.DOTALL)
                raw_code = matches[-1].strip() if matches else ""

                if not raw_code:
                    print(f"Warning: Task {task_id} has no code snippet, skipping.")
                    continue

                # Static formatting
                formatted_code, was_formatted = run_static_tool(raw_code, 'black')

                # Static syntax check
                is_syntactically_correct = check_syntax(formatted_code)
                final_code = formatted_code
                was_changed = was_formatted

                # If syntax is incorrect, use LLM to fix
                if not is_syntactically_correct:
                    correction_prompt = prompt_builder.code_parsing(raw_code)
                    if correction_prompt:
                        correction_response_str = generator.generate(CORRECTION_MODEL_KEY, correction_prompt, CORRECTION_API_KEY_NAME)
                        try:
                            correction_response = re.search(json_pattern, correction_response_str, re.DOTALL)
                            correction_result = json.loads(correction_response.group(1).strip())
                            final_code = correction_result.get("corrected_code", formatted_code)
                            was_changed = True
                        except (json.JSONDecodeError, KeyError) as e:
                            print(f"Warning: Task {task_id} LLM response parsing failed. {correction_response_str} - Error: {e}")
                            continue

                output_data.update({"was_changed": was_changed, "code_for_evaluation": final_code})
                f_out.write(json.dumps(output_data) + '\n')

            except Exception as e:
                print(f"Unknown error processing line: {e} - Line: {line.strip()}")


if __name__ == "__main__":
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        main_config = json.load(f)

    generator = Generator(main_config['llm_providers'], main_config['llm_models'])
    dataset_config = main_config["datasets"][DATASET_KEY]

    files_to_process = []
    for group in EXPERIMENT_GROUPS_TO_CORRECT:
        for technic_root, technic_keys in group.items():
            all_technic_keys = list(main_config[technic_root].keys())
            technic_keys = all_technic_keys if "all" in technic_keys else technic_keys
            for technic_key in technic_keys:
                technic_config = main_config[technic_root][technic_key]
                ans_dir = Path(technic_config["base_dir_prefix"]) / dataset_config["dir_suffix"] / LAST_DIR
                if ans_dir.exists():
                    pattern = f"ans_*.jsonl"
                    for ans_file in ans_dir.glob(pattern):
                        files_to_process.append((ans_file))

    unique_files = sorted(list(set(files_to_process)))
    print(f"\n--- Found {len(unique_files)} answer files to process ---")

    for i, ans_file in enumerate(unique_files):
        print(f"({i+1}/{len(unique_files)}) Processing file: {ans_file}")
        process_file_hybrid(generator, ans_file)
