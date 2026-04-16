# run_recomp_compression.py
import json
import re
from tqdm import tqdm
from pathlib import Path
import time
from generate import Generator
from prompt import PromptBuilder

CONFIG_PATH = "../config.json"
DATASETS_TO_PROCESS = [
    # "apps", "livecodebench-gen",
    # "codexglue_obf", "livecodebench-sum", "livecodebench-sum-obf"
    # "debugbench",
    "livecodebench-repair"
]
COMPRESSION_UNIT_COUNTS = [10, 20, 40, 80]
API_KEY_NAME = ["api_key"]

def process_ranked_file(
    generator: Generator,
    prompt_builder: 'PromptBuilder',
    ranked_file: Path,
    output_dir: Path,
    compression_model_key: str,
    config: dict
):
    """
    Process a single ranked unit file, generating summary files for each specified unit count.
    """
    print(f"\n--- Processing source file: {ranked_file.name} ---")

    ranker_key = ranked_file.stem.split("ranked_by_")[-1].replace('_', '-')

    with open(ranked_file, 'r', encoding='utf-8') as f_in:
        ranked_datas = [json.loads(line) for line in f_in]

    for count in COMPRESSION_UNIT_COUNTS:
        new_filename = f"comp_{count}_recomp-{ranker_key}.jsonl"
        output_file = output_dir / new_filename

        print(f"  -> Target file: {output_file.name}")

        processed_ids = set()
        if output_file.exists():
            with open(output_file, 'r', encoding='utf-8') as f:
                processed_ids = {json.loads(line)["task_id"] for line in f}
            if len(processed_ids) >= len(ranked_datas):
                print(f"     All tasks processed, skipping.")
                continue
            print(f"     Found {len(processed_ids)} processed tasks, resuming.")

        tasks_to_process = [data for data in ranked_datas if data["task_id"] not in processed_ids]

        with open(output_file, 'a', encoding='utf-8') as f_out:
            for data in tqdm(tasks_to_process, desc=f"  Compressing Top-{count} units"):
                task_id = data["task_id"]
                top_units = data["ranked_units"][:count]

                prompt = prompt_builder.recomp_compression_prompt(data["question"], top_units)

                compression = generator.generate(compression_model_key, prompt, API_KEY_NAME)
                if not compression or not isinstance(compression, str):
                    print(f"Task {task_id} API call failed, retrying after 60s...")
                    time.sleep(60)
                    compression = generator.generate(compression_model_key, prompt, API_KEY_NAME)
                    if not compression or not isinstance(compression, str):
                        print(f"Task {task_id} retry failed, skipping.")
                        continue

                final_result = {
                    "task_id": task_id,
                    "question": data["question"],
                    "compressed_context": compression
                }
                f_out.write(json.dumps(final_result, ensure_ascii=False) + '\n')

if __name__ == "__main__":
    print("--- Starting Recomp compression flow (summarization) ---")
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = json.load(f)

    compression_config = config["post_processors"]["compression"]
    recomp_config = compression_config["recomp"]
    base_dir = Path(compression_config["base_dir_prefix"])
    compression_model_key = recomp_config["compression_model"]

    generator = Generator(config['llm_providers'], config['llm_models'])
    prompt_builder = PromptBuilder()

    for dataset_key in DATASETS_TO_PROCESS:
        dataset_config = config["datasets"][dataset_key]

        input_dir = base_dir / dataset_config["dir_suffix"] / "recomp" / "top_100_units"
        output_dir = base_dir / dataset_config["dir_suffix"] / "recomp" / "compressed_contexts"
        output_dir.mkdir(parents=True, exist_ok=True)

        if not input_dir.exists():
            print(f"Warning: Input directory not found, skipping dataset '{dataset_key}': {input_dir}")
            continue

        for ranked_file in sorted(input_dir.glob("ranked_by_*.jsonl")):
            process_ranked_file(
                generator=generator,
                prompt_builder=prompt_builder,
                ranked_file=ranked_file,
                output_dir=output_dir,
                compression_model_key=compression_model_key,
                config=config
            )

    print("\n--- All summarization compression tasks complete! ---")
