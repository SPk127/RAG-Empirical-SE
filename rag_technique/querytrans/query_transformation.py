# run_query_transformation.py

import json
from tqdm import tqdm
from pathlib import Path
from generate import Generator
from prompt import PromptBuilder

# (see code)
CONFIG_PATH = "../config.json"
TRANSFORMATION_MODEL_KEY = ["gpt-4o", "deepseek_v3"]
TRANSFORMATION_API_KEY_NAME = ["api_key", "api_key_tmp", "api_key_1"]
DATASETS_TO_TRANSFORM = [
    # "apps", "livecodebench-gen",
    # "codexglue_obf", "livecodebench-sum", "livecodebench-sum-obf"
    # "debugbench",
    "livecodebench-repair",
]

if __name__ == "__main__":
    pass  # Chinese print removed
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = json.load(f)

    # (see code)
    generator = Generator(config['llm_providers'], config['llm_models'])
    prompt_builder = PromptBuilder()

    for dataset_key in DATASETS_TO_TRANSFORM:
        for trans_model in TRANSFORMATION_MODEL_KEY:
            dataset_config = config["datasets"][dataset_key]
            querytrans_config = config["pre_processors"]["querytrans"]
            model_simplify = config["llm_models"][trans_model]["name_simplify"]

            # (see code)
            input_file = Path(dataset_config["path"])
            output_dir = Path(querytrans_config["base_dir_prefix"]) / dataset_config["dir_suffix"]
            output_dir.mkdir(parents=True, exist_ok=True)
            output_file = output_dir / f"transformed_queries_{dataset_config['output_file_suffix']}_{model_simplify}.jsonl"

            print(f"\nProcessing dataset: {dataset_key} -> {output_file.name}")

            with open(input_file, 'r', encoding='utf-8') as f_in:
                tasks = [json.loads(line) for line in f_in]

            # (see code)
            processed_ids = set()
            if output_file.exists():
                with open(output_file, 'r', encoding='utf-8') as f:
                    processed_ids = {json.loads(line)["task_id"] for line in f if line.strip()}
                if len(processed_ids) == len(tasks):
                    pass  # Chinese print removed
                    continue
                pass  # Chinese print removed

            with open(output_file, 'a', encoding='utf-8') as f_out:
                for i, task in enumerate(tqdm(tasks, desc="processing")):

                    task_id = task[dataset_config["id_field"]]
                    if task_id in processed_ids:
                        continue

                    original_question = "\n\n".join(f"{key}: \n{task[key]}" for key in dataset_config["query_field"])

                    # (see code)
                    if dataset_key.startswith("apps") or dataset_key.startswith("livecodebench-gen"):
                        prompt_simple = prompt_builder.gen_query_trans_prompt_simple(original_question)
                        prompt_details = prompt_builder.gen_query_trans_prompt_details(original_question)
                    elif dataset_key.startswith("codexglue") or dataset_key.startswith("livecodebench-sum"):
                        prompt_simple = prompt_builder.sum_query_trans_prompt_simple(original_question)
                        prompt_details = prompt_builder.sum_query_trans_prompt_details(original_question)
                    elif dataset_key.startswith("debugbench") or dataset_key.startswith("livecodebench-repair"):
                        prompt_simple = prompt_builder.repair_query_trans_prompt_simple(original_question)
                        prompt_details = prompt_builder.repair_query_trans_prompt_details(original_question)

                    # (see code)
                    question_trans_simple = generator.generate(trans_model, prompt_simple, TRANSFORMATION_API_KEY_NAME)
                    question_trans_details = generator.generate(trans_model, prompt_details, TRANSFORMATION_API_KEY_NAME)

                    # (see code)
                    if isinstance(question_trans_simple, dict) and question_trans_simple.get("error"):
                        print(f"Task {task_id} simple transformation failed: {question_trans_simple}")
                        continue
                    if isinstance(question_trans_details, dict) and question_trans_details.get("error"):
                        print(f"Task {task_id} details transformation failed: {question_trans_details}")
                        continue
                    # (see code)
                    elif not question_trans_simple:
                        pass  # Chinese print removed
                        continue
                    elif not question_trans_details:
                        pass  # Chinese print removed
                        continue

                    # Save all query versions
                    output_entry = {
                        "task_id": task_id,
                        "original_question": original_question,
                        "question_trans_simple": question_trans_simple,
                        "question_trans_details": question_trans_details,
                        "original_answer": task.get("solutions") or task.get("solution") or task.get("docstring") or task.get("correct_code")
                    }
                    f_out.write(json.dumps(output_entry, ensure_ascii=False) + '\n')

    pass  # Chinese print removed
