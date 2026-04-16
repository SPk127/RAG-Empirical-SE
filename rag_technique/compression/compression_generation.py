import json
import os
import time
from tqdm import tqdm
from pathlib import Path
from itertools import product
from generate import Generator
from prompt import PromptBuilder

EXPERIMENT_GROUPS_TO_RUN = [
    {
        "llms": ["qwen25"],
        "datasets": ["livecodebench-repair"],
        "api_key_names": ["api_key"],
        "compress_technics": ["llmlingua", "recomp"],
    },
]
CONFIG_PATH = "../config.json"
POST_PROCESSOR = "compression"


def expand_tasks(task_groups: list, config: dict) -> list:
    """Expand task group definitions into a flat list of concrete executable tasks."""
    final_tasks = set()
    all_dataset_keys = list(config["datasets"].keys())
    all_llm_keys = list(config["llm_models"].keys())

    for group in task_groups:
        datasets_to_run = all_dataset_keys if "all" in group["datasets"] else group["datasets"]
        llms_to_run = all_llm_keys if "all" in group["llms"] else group["llms"]
        api_key_names = tuple(group.get("api_key_names", []))

        for item in product(datasets_to_run, group["compress_technics"], llms_to_run):
            dataset_key, compress_key, llm_key = item
            final_tasks.add((dataset_key, compress_key, llm_key, api_key_names))

    return sorted(list(final_tasks))


def run_single_baseline_task(generator, task_definition, config):
    """Execute the full compressed-context generation pipeline for a single task."""
    dataset_key, compress_key, llm_key, api_key_names = task_definition
    api_key_names = list(api_key_names)

    # --- 1. Load config and set up paths ---
    processor_config = config["post_processors"][POST_PROCESSOR]
    dataset_config = config["datasets"][dataset_key]
    llm_config = config["llm_models"][llm_key]
    prompt_builder = PromptBuilder(max_examples=1, is_formatted=True)

    base_dir = Path(processor_config["base_dir_prefix"]) / dataset_config["dir_suffix"]
    compressed_dir = base_dir / compress_key / "compressed_contexts"
    compressed_files = sorted(compressed_dir.glob("comp_*.jsonl"))
    dataset_file = Path(dataset_config["path"])

    with open(dataset_file, 'r', encoding='utf-8') as f:
        dataset_lines = [json.loads(line) for line in f]

    for compressed_file in compressed_files:
        if not compressed_file.exists():
            print(f"Error: compressed contexts file not found: {compressed_file}. Skipping.")
            return

        ans_dir = base_dir / "llms_ans"
        ans_dir.mkdir(parents=True, exist_ok=True)

        compressed_units = compressed_file.stem.split('_')[1]
        compressed_technic = compressed_file.stem.split('_')[2]
        answer_file = ans_dir / f"ans_{compressed_technic}_{llm_config['name_simplify']}_{compressed_units}_1.jsonl"

        print(f"### Starting task: {compressed_file.name} -> {answer_file.name} ###")
        with open(compressed_file, 'r', encoding='utf-8') as f:
            compressed_data = {json.loads(line)["task_id"]: json.loads(line) for line in f}

        processed_ids = set()
        if answer_file.exists():
            with open(answer_file, 'r', encoding='utf-8') as f:
                processed_ids = {json.loads(line)["task_id"] for line in f if line.strip()}
            if len(processed_ids) == len(dataset_lines):
                print("All tasks already processed, skipping.")
                continue
            print(f"Found {len(processed_ids)} already-processed tasks, resuming.")
        tasks_to_process = [data for data in dataset_lines if data[dataset_config["id_field"]] not in processed_ids]

        for task in tqdm(tasks_to_process):
            task_id = task[dataset_config["id_field"]]
            if task_id in processed_ids:
                continue

            compressed_context = [compressed_data[task_id]['compressed_context']]

            # Build prompt based on task type
            prompt, result_base = "", {}
            if dataset_key == "apps":
                prompt = prompt_builder.gen_general_prompt(task["question"], compressed_context, task.get("starter_code", ""))
                result_base = {"task_id": task_id, "difficulty": task.get("difficulty")}
            elif dataset_key == "livecodebench-gen":
                full_question = f"Title: {task['title']}\n\n{task['content']}"
                prompt = prompt_builder.gen_general_prompt(full_question, compressed_context, task["starter_code"])
                result_base = {"task_id": task_id, "difficulty": task["difficulty"]}
            elif dataset_key.startswith("codexglue"):
                prompt = prompt_builder.sum_general_prompt(task["code"], compressed_context)
                result_base = {"task_id": task_id}
            elif dataset_key.startswith("livecodebench-sum"):
                prompt = prompt_builder.sum_general_prompt(task["solution"], compressed_context)
                result_base = {"task_id": task_id}
            elif dataset_key == "debugbench":
                prompt = prompt_builder.repair_general_prompt(task["buggy_code"], task["question"], compressed_context)
                result_base = {"task_id": task_id}
            elif dataset_key == "livecodebench-repair":
                prompt = prompt_builder.repair_general_prompt(task["buggy_code"], task["code_content"], compressed_context)
                result_base = {"task_id": task_id}
            else:
                continue

            response = generator.generate(llm_key, prompt, api_key_names)
            # Check for error dict
            if isinstance(response, dict) and response.get("error"):
                print(f"Task {task_id} API call failed: {response}")
                time.sleep(5)
                continue
            # Check for empty response
            elif not response:
                print(f"Task {task_id} returned empty result.")
                continue

            result_base.update({"response": response, "prompt": prompt})
            with open(answer_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(result_base, ensure_ascii=False) + '\n')


if __name__ == "__main__":
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        main_config = json.load(f)

    llm_generator = Generator(
        llm_providers_config=main_config['llm_providers'],
        llm_models_config=main_config['llm_models']
    )
    tasks_to_run = expand_tasks(EXPERIMENT_GROUPS_TO_RUN, main_config)

    for i, task_def in enumerate(tasks_to_run):
        print(f"\n>>> Executing task {i+1}/{len(tasks_to_run)} >>>")
        run_single_baseline_task(llm_generator, task_def, main_config)
