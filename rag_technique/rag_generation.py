import json
import os
import time
from tqdm import tqdm
from pathlib import Path
from itertools import product
from generate import Generator
from prompt import PromptBuilder

TASKS_TO_RUN = [
    # # APPS dataset — validate embedding model or generation model
    # {
    #     "dataset": "apps",
    #     "embedders": ["gte"],   # "sfr", "gte", "granite", "bge", "jina", "e5", "bm25", "rag_hybrid", "no_embedder""
    #     "llms": ["gpt-4o"],     # "qwen25" or "all" "gpt-4o"
    #     "corpus_counts": [1, 3, 5],
    #     "api_key_names": ["api_key_2"]
    # },
    # {
    #     "dataset": "livecodebench-gen",
    #     "embedders": ["gte"],   # "all" or "gte"
    #     "llms": ["all"],     # "gpt-4o" or "all"
    #     "corpus_counts": [1,3,5],
    #     "api_key_names": ["api_key", "api_key_tmp", "api_key_1"]
    # },
    # # CodeXGLUE dataset — validate embedding model or generation model
    # {
    #     "dataset": "codexglue",
    #     "embedders": ["sfr"],   # "all" or "sfr"
    #     "llms": ["gpt-4o"],     # "qwen25" or "all"
    #     "corpus_counts": [1, 3, 5],
    #     "api_key_names": ["api_key_2"]
    # },
    # {
    #     "dataset": "codexglue_obf",
    #     "embedders": ["sfr"],   # "all" or "sfr"
    #     "llms": ["all"],     # "qwen25" or "all"
    #     "corpus_counts": [1,3,5],
    #     "api_key_names": ["api_key", "api_key_tmp", "api_key_1"]
    # },
    # {
    #     "dataset": "livecodebench-sum",
    #     "embedders": ["sfr"],   # "all" or "sfr"
    #     "llms": ["all"],     # "gpt-4o" or "all"
    #     "corpus_counts": [1,3,5],
    #     "api_key_names": ["api_key", "api_key_tmp", "api_key_1"]
    # },
    # {
    #     "dataset": "livecodebench-sum-obf",
    #     "embedders": ["sfr"],   # "all" or "sfr"
    #     "llms": ["all"],     # "gpt-4o" or "all"
    #     "corpus_counts": [1,3,5],
    #     "api_key_names": ["api_key", "api_key_tmp", "api_key_1"]
    # },
    # {
    #     "dataset": "debugbench",
    #     "embedders": ["gte"],   # "all" or "gte"
    #     "llms": ["gpt-4o"],     # "qwen25" or "all"
    #     "corpus_counts": [1, 3, 5],
    #     "api_key_names": ["api_key_2"]
    # },
    {
        "dataset": "livecodebench-repair",
        "embedders": ["all"],   # "all" or "sfr"
        "llms": ["qwen25"],     # "gpt-4o" or "all"
        "corpus_counts": [3],
        "api_key_names": ["api_key", "api_key_tmp", "api_key_1"]
    },
]

CONFIG_PATH = "config.json"

def expand_tasks(task_groups: list, config: dict) -> list:
    """"""
    final_tasks = set()
    all_embedder_keys = list(config["embedding_models"].keys())
    all_llm_keys = list(config["llm_models"].keys())

    for group in task_groups:
        dataset_key = group["dataset"]
        corpus_counts = group["corpus_counts"]
        api_key_names = tuple(group.get("api_key_names", []))

        embedders_to_run = all_embedder_keys if "all" in group["embedders"] else group["embedders"]
        llms_to_run = all_llm_keys if "all" in group["llms"] else group["llms"]

        for item in product(embedders_to_run, llms_to_run, corpus_counts):
            embed_key, llm_key, count = item
            final_tasks.add((dataset_key, embed_key, llm_key, count, api_key_names))

    return sorted(list(final_tasks))


def run_single_task(generator, task_definition, config):
    """"""
    dataset_key, embedder_key, llm_key, corpus_count, api_key_names = task_definition
    api_key_names = list(api_key_names)

    dataset_config = config["datasets"][dataset_key]
    embed_config = config["embedding_models"][embedder_key]
    llm_config = config["llm_models"][llm_key]

    base_dir = Path(embed_config["base_dir_prefix"]) / dataset_config["dir_suffix"]
    top_k_file_pattern = f"top_5_{dataset_config['output_file_suffix']}.jsonl"
    top_k_file = base_dir / top_k_file_pattern
    dataset_file = Path(dataset_config["path"])

    ans_dir = base_dir / "llms_ans"
    os.makedirs(ans_dir, exist_ok=True)
    answer_file = ans_dir / f"ans_simple_{llm_config['name_simplify']}_{corpus_count}_1.jsonl"

    print(f"### (see code)

    if not top_k_file.exists():
        pass  # Chinese print removed
        return

    with open(dataset_file, 'r', encoding='utf-8') as f:
        dataset_data = [json.loads(line) for line in f]
    with open(top_k_file, 'r', encoding='utf-8') as f:
        top_data = {json.loads(line)["task_id"]: json.loads(line) for line in f}

    prompt_builder = PromptBuilder(max_examples=corpus_count, num_solutions=1)
    processed_ids = set()
    if answer_file.exists():
        with open(answer_file, 'r', encoding='utf-8') as f:
            processed_ids = {json.loads(line)["task_id"] for line in f}
        if len(processed_ids) == len(dataset_data):
            pass  # Chinese print removed
            return
        print(f"Found {len(processed_ids)} already processed tasks; resuming.")

    for i, task in enumerate(tqdm(dataset_data)):
        # if i % 5 != 0:
        #     continue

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

        elif dataset_key == "humanevalpack":
            buggy_function = task["declaration"] + task["buggy_solution"]
            prompt = prompt_builder.repair_general_prompt(buggy_function, task["docstring"], top_answers)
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

    # (see code)
    llm_generator = Generator(
        llm_providers_config=main_config['llm_providers'],
        llm_models_config=main_config['llm_models']
    )

    # Execute all tasks
    final_tasks = expand_tasks(TASKS_TO_RUN, main_config)
    for i, task_def in enumerate(final_tasks):
        pass  # Chinese print removed
        run_single_task(llm_generator, task_def, main_config)
