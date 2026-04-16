# run_lingua_compression.py
import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# os.environ['HF_HUB_OFFLINE'] = '1'

import json
from tqdm import tqdm
from pathlib import Path
from llmlingua import PromptCompressor
import time
from typing import List

# --- Configuration ---
CONFIG_PATH = "../config.json"
TASKS_TO_COMPRESS = [
    # {"dataset": "apps", "embedder": "gte", "lingua_methods": ["llmlingua2"]},
    # {"dataset": "livecodebench-gen", "embedder": "gte", "lingua_methods": ["llmlingua2"]},
    # {"dataset": "codexglue", "embedder": "sfr", "lingua_methods": ["llmlingua2"]},
    # {"dataset": "codexglue_obf", "embedder": "sfr", "lingua_methods": ["llmlingua2"]},
    # {"dataset": "livecodebench-sum", "embedder": "sfr", "lingua_methods": ["llmlingua2"]},
    # {"dataset": "livecodebench-sum-obf", "embedder": "sfr", "lingua_methods": ["llmlingua2"]},
    # {"dataset": "debugbench", "embedder": "gte", "lingua_methods": ["llmlingua2"]},
    {"dataset": "livecodebench-repair", "embedder": "gte", "lingua_methods": ["llmlingua2"]},
]
INITIAL_K = 20
TARGET_TOKEN_COUNTS = [2000, 4000, 8000, 16000]


class LinguaCompressor:
    """A wrapper to encapsulate calls to different LLMLingua models."""
    def __init__(self, method_key: str, config: dict):
        self.method_key = method_key
        self.config = config

        method_config = config["post_processors"]["compression"]["llmlingua"]["methods"][method_key]
        self.model_identifier = method_config["model_identifier"]

        self.is_llmlingua2 = "llmlingua2" in self.method_key

        print(f"\nInitializing LLMLingua compressor: {self.model_identifier} (LLMLingua-2 mode: {self.is_llmlingua2})")

        self.compressor = PromptCompressor(
            model_name=self.model_identifier,
            device_map="auto",
            use_llmlingua2=self.is_llmlingua2
        )
        print("Compressor initialized.")

    def compress(self, question: str, context_docs: list, target_tokens: int) -> str:
        """Perform context compression."""
        if not context_docs: return ""
        try:
            if self.is_llmlingua2:
                context_str = "\n\n".join(context_docs)
                compressed_result = self.compressor.compress_prompt(
                    context_str,
                    question=question,
                    target_token=target_tokens,
                    force_tokens=["!", ".", "?", "\n"],
                    drop_consecutive=True,
                )
            return compressed_result['compressed_prompt']
        except Exception as e:
            print(f"LLMLingua compression error: {e}")
            return f"Error during compression: {str(e)}"


if __name__ == "__main__":
    print("--- Starting LLMLingua context compression ---")
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = json.load(f)

    compression_config = config["post_processors"]["compression"]
    compression_base_dir = Path(compression_config["base_dir_prefix"])
    lingua_global_config = config["post_processors"]["compression"]["llmlingua"]

    for task_group in TASKS_TO_COMPRESS:
        dataset_key = task_group["dataset"]
        embedder_key = task_group["embedder"]
        lingua_methods_to_run = list(lingua_global_config["methods"].keys()) if "all" in task_group["lingua_methods"] else task_group["lingua_methods"]

        dataset_config = config["datasets"][dataset_key]
        embed_config = config["embedding_models"][embedder_key]

        input_file = Path(embed_config["base_dir_prefix"]) / dataset_config["dir_suffix"] / f"top_{INITIAL_K}_{dataset_config['output_file_suffix']}.jsonl"
        output_dir = compression_base_dir / dataset_config["dir_suffix"] / "llmlingua" / "compressed_contexts"
        output_dir.mkdir(parents=True, exist_ok=True)

        if not input_file.exists():
            print(f"[Warning] Input file not found, skipping task group: {input_file}")
            continue

        with open(input_file, 'r', encoding='utf-8') as f:
            tasks = [json.loads(line) for line in f]

        for method_key in lingua_methods_to_run:
            print("\n" + "="*80)
            print(f"Running compression: Dataset='{dataset_key}', Embedder='{embedder_key}', Method='{method_key}'")

            compressor_instance = LinguaCompressor(method_key, config)

            for target_tokens in TARGET_TOKEN_COUNTS:
                output_file = output_dir / f"comp_{target_tokens}_{method_key}.jsonl"

                processed_ids = set()
                if output_file.exists():
                    with open(output_file, 'r', encoding='utf-8') as f_check:
                        processed_ids = {json.loads(line)["task_id"] for line in f_check if line.strip()}
                    if len(processed_ids) >= len(tasks):
                        print(f"File {output_file.name} fully processed, skipping.")
                        continue
                    print(f"File {output_file.name} resuming ({len(processed_ids)}/{len(tasks)})...")

                tasks_to_process = [task for task in tasks if task["task_id"] not in processed_ids]

                with open(output_file, 'a', encoding='utf-8') as f_out:
                    for task in tqdm(tasks_to_process, desc=f"Compressing to {target_tokens} tokens with {method_key}"):
                        context_docs = [json.dumps(doc.get("content", {}), ensure_ascii=False) for doc in task.get("retrieved_results", [])]

                        compressed_context = compressor_instance.compress(
                            question=task["question"],
                            context_docs=context_docs,
                            target_tokens=target_tokens
                        )

                        final_result = {
                            "task_id": task["task_id"],
                            "question": task["question"],
                            "compressed_context": compressed_context
                        }
                        f_out.write(json.dumps(final_result, ensure_ascii=False) + '\n')

    print("\n--- All LLMLingua compression tasks complete! ---")
