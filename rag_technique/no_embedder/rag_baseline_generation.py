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
    #     "llms": ["all"],
    #     "datasets": ["apps", "livecodebench-gen"],
    #     "corpus_counts": ['0', 'g1'],
    #     "api_key_names": ["api_key"]
    # },
    # {
    #     "llms": ["all"],
    #     "datasets": ["codexglue_obf", "livecodebench-sum", "livecodebench-sum-obf"],
    #     "corpus_counts": ['0', 'g1'],
    #     "api_key_names": ["api_key"]
    # },
    {
        "llms": ["all"],
        "datasets": ["livecodebench-repair"],  # "debugbench", "livecodebench-repair"
        "corpus_counts": ['0', 'g1'],
        "api_key_names": ["api_key"]
    },
]

CONFIG_PATH = "../config.json"
BASELINE_EMBEDDER_KEY = "no_embedder"

def expand_tasks(task_groups: list, config: dict) -> list:
    """Expand task group definitions into concrete, executable individual task lists."""
    final_tasks = set()
    all_llm_keys = list(config["llm_models"].keys())
    all_dataset_keys = list(config["datasets"].keys())

    for group in task_groups:
        llms_to_run = all_llm_keys if "all" in group["llms"] else group["llms"]
        datasets_to_run = all_dataset_keys if "all" in group["datasets"] else group["datasets"]
        api_key_names = tuple(group.get("api_key_names", []))

        for item in product(llms_to_run, datasets_to_run, group["corpus_counts"]):
            llm_key, dataset_key, count = item
            final_tasks.add((llm_key, dataset_key, count, api_key_names))

    return sorted(list(final_tasks))

def run_single_baseline_task(generator, task_definition, config):
    """Execute the complete baseline generation flow for a single task definition."""
    llm_key, dataset_key, corpus_count, api_key_names = task_definition

    embed_config = config["embedding_models"][BASELINE_EMBEDDER_KEY]
    llm_config = config["llm_models"][llm_key]
    dataset_config = config["datasets"][dataset_key]

    base_dir = Path(embed_config["base_dir_prefix"]) / dataset_config["dir_suffix"]
    dataset_file = Path(dataset_config["path"])

    ans_dir = base_dir / "llms_ans"
    ans_dir.mkdir(parents=True, exist_ok=True)
    answer_file = ans_dir / f"ans_simple_{llm_config['name_simplify']}_{corpus_count}_1.jsonl"

    print(f"\n### Starting baseline task: LLM='{llm_key}', Dataset='{dataset_key}', CorpusCount='{corpus_count}' ###")

    with open(dataset_file, 'r', encoding='utf-8') as f:
        dataset_data = [json.loads(line) for line in f]

    prompt_builder = PromptBuilder(max_examples=corpus_count)

    processed_ids = set()
    if answer_file.exists():
        with open(answer_file, 'r', encoding='utf-8') as f:
            processed_ids = {json.loads(line)["task_id"] for line in f if line.strip()}
        if len(processed_ids) == len(dataset_data):
            print(f"All tasks processed, skipping.")
            return
        print(f"Found {len(processed_ids)} processed tasks, resuming.")

    for i, task in enumerate(tqdm(dataset_data, desc=f"{llm_key}/{dataset_key}/{corpus_count}")):
        task_id = task[dataset_config["id_field"]]
        if task_id in processed_ids:
            continue

        prompt, result_base = "", {}

        if dataset_key == "apps":
            task_question = task["question"]
            result_base = {"task_id": task_id, "difficulty": task.get("difficulty")}
            if corpus_count == '0':
                prompt = prompt_builder.gen_zero_shot_prompt(task_question, task.get("starter_code", ""))
            elif corpus_count.startswith('g'):
                golden_corpus = [{"corpus_source": "apps", "content": {"question": task_question, "solutions": task["solutions"]}}]
                prompt = prompt_builder.gen_general_prompt(task_question, golden_corpus, task.get("starter_code", ""))

        elif dataset_key == "livecodebench-gen":
            full_question = f"Title: {task['title']}\n\n{task['content']}"
            result_base = {"task_id": task_id, "difficulty": task.get("difficulty")}
            if corpus_count == '0':
                prompt = prompt_builder.gen_zero_shot_prompt(full_question, task["starter_code"])
            elif corpus_count.startswith('g'):
                golden_corpus = [{"corpus_source": "livecodebench", "content": {"title": task["title"], "content": task["content"], "solution": task["solution"]}}]
                prompt = prompt_builder.gen_general_prompt(full_question, golden_corpus, task["starter_code"])

        elif dataset_key.startswith("codexglue"):
            result_base = {"task_id": task_id}
            if corpus_count == '0':
                prompt = prompt_builder.sum_zero_shot_prompt(task["code"])
            elif corpus_count.startswith('g'):
                golden_corpus = [{"corpus_source": "codexglue", "content": {"code": task["code"], "docstring": task["docstring"]}}]
                prompt = prompt_builder.sum_general_prompt(task["code"], golden_corpus)

        elif dataset_key.startswith("livecodebench-sum"):
            result_base = {"task_id": task_id, "difficulty": task.get("difficulty")}
            if corpus_count == '0':
                prompt = prompt_builder.sum_zero_shot_prompt(task["solution"])
            elif corpus_count.startswith('g'):
                golden_corpus = [{"corpus_source": "livecodebench", "content": {"title": task["title"], "content": task["content"], "solution": task["solution"]}}]
                prompt = prompt_builder.sum_general_prompt(task["solution"], golden_corpus)

        elif dataset_key == "humanevalpack":
            buggy_function = task["declaration"] + task["buggy_solution"]
            canonical_function = task["declaration"] + task["canonical_solution"]
            result_base = {"task_id": task_id}
            if corpus_count == '0':
                prompt = prompt_builder.repair_zero_shot_prompt(buggy_function, task["docstring"])
            elif corpus_count.startswith('g'):
                golden_corpus = [{"corpus_source": "humanevalpack", "content": {"question": task["docstring"], "solution": canonical_function}}]
                prompt = prompt_builder.repair_general_prompt(buggy_function, task["docstring"], golden_corpus)

        elif dataset_key == "debugbench":
            result_base = {"task_id": task_id}
            if corpus_count == '0':
                prompt = prompt_builder.repair_zero_shot_prompt(task["buggy_code"], task["question"])
            elif corpus_count.startswith('g'):
                golden_corpus = [{"corpus_source": "debugbench", "content": {"question": task["question"], "solution": task["solution"]}}]
                prompt = prompt_builder.repair_general_prompt(task["buggy_code"], task["question"], golden_corpus)

        elif dataset_key == "livecodebench-repair":
            result_base = {"task_id": task_id}
            if corpus_count == '0':
                prompt = prompt_builder.repair_zero_shot_prompt(task["buggy_code"], task["code_content"])
            elif corpus_count.startswith('g'):
                golden_corpus = [{"corpus_source": "livecodebench", "content": {"title": task["title"], "content": task["code_content"], "solution": task["correct_code"]}}]
                prompt = prompt_builder.repair_general_prompt(task["buggy_code"], task["code_content"], golden_corpus)

        else:
            continue

        if not prompt: continue

        api_key_names = list(api_key_names)
        response = generator.generate(llm_key, prompt, api_key_names)
        if isinstance(response, dict) and response.get("error"):
            print(f"Task {task_id} API call failed: {response}")
            continue
        elif not response:
            print(f"Task {task_id} returned empty result.")
            continue

        result_base.update({"response": response, "prompt": prompt})
        with open(answer_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(result_base, ensure_ascii=False) + '\n')


if __name__ == "__main__":
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        main_config = json.load(f)

    llm_generator = Generator(main_config['llm_providers'], main_config['llm_models'])

    tasks_to_run = expand_tasks(EXPERIMENT_GROUPS_TO_RUN, main_config)
    print(f"--- Tasks expanded, total {len(tasks_to_run)} baseline experiments to run ---")

    for i, task_def in enumerate(tasks_to_run):
        run_single_baseline_task(llm_generator, task_def, main_config)
