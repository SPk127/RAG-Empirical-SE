import json
import os
import time
from tqdm import tqdm
from pathlib import Path
from itertools import product
from generate import Generator
from prompt import PromptBuilder

EXPERIMENT_GROUPS_TO_RUN = [
    # {
    #     "llms": ["qwen25"],
    #     "datasets": ["apps"],
    #     "corpus_counts": [1, 3, 5],
    #     "api_key_names": ["api_key_kq"],
    #     "embedders": ["bge", "bm25", "gte"],
    # },
    # {
    #     "llms": ["qwen25"],
    #     "datasets": ["codexglue_obf","livecodebench-sum","livecodebench-sum-obf"], # "apps", "codexglue", "codexglue_obf", "debugbench"
    #     "corpus_counts": [3],
    #     "api_key_names": ["api_key_tmp2", "api_key_tmp", "api_key_2"],
    #     "embedders": ["bge", "bm25", "sfr"],
    # },
    {
        "llms": ["qwen25"],
        "datasets": ["livecodebench-repair"], # debugbench  livecodebench-repair
        "corpus_counts": [3],
        "api_key_names": ["api_key_tmp2", "api_key_tmp", "api_key_2"],
        "embedders": ["bge", "bm25", "gte"],
    },
]

CONFIG_PATH = "../config.json"
POST_PROCESSOR = "reranker"

def expand_tasks(task_groups: list, config: dict) -> list:
    """"""
    final_tasks = set()
    all_dataset_keys = list(config["datasets"].keys())
    all_llm_keys = list(config["llm_models"].keys())
    all_reranker_name = list(config["post_processors"][POST_PROCESSOR]["model"].keys())

    for group in task_groups:
        datasets_to_run = all_dataset_keys if "all" in group["datasets"] else group["datasets"]
        llms_to_run = all_llm_keys if "all" in group["llms"] else group["llms"]
        api_key_names = tuple(group.get("api_key_names", []))

        for item in product(datasets_to_run, all_reranker_name, llms_to_run, group["embedders"], group["corpus_counts"]):
            dataset_key, reranker_name, llm_key, embedder, count = item
            final_tasks.add((dataset_key, reranker_name, llm_key, embedder, count, api_key_names))

    return sorted(list(final_tasks))

def run_single_baseline_task(generator, task_definition, config):
    """"""
    dataset_key, reranker_name, llm_key, embedder, corpus_count, api_key_names = task_definition
    api_key_names = list(api_key_names)

    # (see code)
    processor_config = config["post_processors"][POST_PROCESSOR]
    dataset_config = config["datasets"][dataset_key]
    llm_config = config["llm_models"][llm_key]

    base_dir = Path(processor_config["base_dir_prefix"]) / dataset_config["dir_suffix"]
    top_k_file_pattern = f"top_5_{dataset_config['output_file_suffix']}_{reranker_name}_on_{embedder}.jsonl"
    top_k_file = base_dir / 'top_k' / top_k_file_pattern
    dataset_file = Path(dataset_config["path"])

    ans_dir = base_dir / "llms_ans"
    ans_dir.mkdir(parents=True, exist_ok=True)
    answer_file = ans_dir / f"ans_{reranker_name}_on_{embedder}_{llm_config['name_simplify']}_{corpus_count}_1.jsonl"

    print(f"### (see code)

    if not top_k_file.exists():
        pass  # Chinese print removed
        return

    with open(dataset_file, 'r', encoding='utf-8') as f:
        dataset_data = [json.loads(line) for line in f]
    with open(top_k_file, 'r', encoding='utf-8') as f:
        top_data = {json.loads(line)["task_id"]: json.loads(line) for line in f}

    with open(dataset_file, 'r', encoding='utf-8') as f:
        dataset_data = [json.loads(line) for line in f]

    prompt_builder = PromptBuilder(max_examples=corpus_count)

    processed_ids = set()
    if answer_file.exists():
        with open(answer_file, 'r', encoding='utf-8') as f:
            processed_ids = {json.loads(line)["task_id"] for line in f if line.strip()}
        if len(processed_ids) == len(dataset_data):
            pass  # Chinese print removed
            return
        print(f"Found {len(processed_ids)} already processed tasks; resuming.")

    for task in tqdm(dataset_data):
        task_id = task[dataset_config["id_field"]]
        if task_id in processed_ids:
            continue

        top_answers = sorted(top_data.get(task_id, {}).get("retrieved_results", []), key=lambda x: x["score"], reverse=True)

        # (see code)
        prompt, result_base = "", {}
        if dataset_key == "apps":
            prompt = prompt_builder.gen_general_prompt(task["question"], top_answers, task.get("starter_code", ""))
            result_base = {"task_id": task_id, "difficulty": task.get("difficulty")}
        elif dataset_key == "livecodebench-gen":
            full_question = f"Title: {task['title']}\n\n{task['content']}"
            prompt = prompt_builder.gen_general_prompt(full_question, top_answers, task["starter_code"])
            result_base = {"task_id": task_id, "difficulty": task["difficulty"]}

        elif dataset_key.startswith("codexglue"):
            prompt = prompt_builder.sum_general_prompt(task["code"], top_answers)
            result_base = {"task_id": task_id}
        elif dataset_key.startswith("livecodebench-sum"):
            prompt = prompt_builder.sum_general_prompt(task["solution"], top_answers)
            result_base = {"task_id": task_id}

        elif dataset_key == "debugbench":
            prompt = prompt_builder.repair_general_prompt(task["buggy_code"], task["question"], top_answers)
            result_base = {"task_id": task_id}
        elif dataset_key == "livecodebench-repair":
            prompt = prompt_builder.repair_general_prompt(task["buggy_code"], task["code_content"], top_answers)
            result_base = {"task_id": task_id}
        else:
            continue

        response = generator.generate(llm_key, prompt, api_key_names)
        # (see code)
        if isinstance(response, dict) and response.get("error"):
            print(f"Task {task_id} API call failed: {response}")
            time.sleep(3) # (see code)
            continue
        # (see code)
        elif not response:
            pass  # Chinese print removed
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
        pass  # Chinese print removed
        run_single_baseline_task(llm_generator, task_def, main_config)
