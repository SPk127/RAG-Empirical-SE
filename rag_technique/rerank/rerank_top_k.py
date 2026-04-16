# run_reranking.py
import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# os.environ['HF_HUB_OFFLINE'] = '1'

import json
from tqdm import tqdm
from pathlib import Path
from rerank import Reranker

# --- Configuration ---
CONFIG_PATH = "../config.json"
TASKS_TO_RUN = [
    # {
    #     "dataset": "apps",
    #     "embedders_to_rerank": ["bge", "bm25", "gte"],
    #     "rerankers_to_use": ["bge_reranker", "qwen_reranker"],
    #     "initial_k": 20,
    #     "final_k": 5
    # },
    # {
    #     "dataset": "livecodebench-gen",
    #     "embedders_to_rerank": ["bge", "bm25", "gte"],
    #     "rerankers_to_use": ["bge_reranker", "qwen_reranker"],
    #     "initial_k": 20,
    #     "final_k": 5
    # },
    # {
    #     "dataset": "codexglue",
    #     "embedders_to_rerank": ["bm25", "bge", "sfr"],
    #     "rerankers_to_use": ["all"],
    #     "initial_k": 20,
    #     "final_k": 5
    # },
    # {
    #     "dataset": "codexglue_obf",
    #     "embedders_to_rerank": ["bm25", "bge", "sfr"],
    #     "rerankers_to_use": ["qwen_reranker", "bge_reranker"],
    #     "initial_k": 20,
    #     "final_k": 5
    # },
    # {
    #     "dataset": "livecodebench-sum",
    #     "embedders_to_rerank": ["bm25", "bge", "sfr"],
    #     "rerankers_to_use": ["qwen_reranker", "bge_reranker"],
    #     "initial_k": 20,
    #     "final_k": 5
    # },
    # {
    #     "dataset": "livecodebench-sum-obf",
    #     "embedders_to_rerank": ["bm25", "bge", "sfr"],
    #     "rerankers_to_use": ["qwen_reranker", "bge_reranker"],
    #     "initial_k": 20,
    #     "final_k": 5
    # },
    # {
    #     "dataset": "debugbench",
    #     "embedders_to_rerank": ["bm25", "bge", "gte"],
    #     "rerankers_to_use": ["qwen_reranker", "bge_reranker"],
    #     "initial_k": 20,
    #     "final_k": 5
    # },
    {
        "dataset": "livecodebench-repair",
        "embedders_to_rerank": ["bm25", "bge", "gte"],
        "rerankers_to_use": ["qwen_reranker", "bge_reranker"],
        "initial_k": 20,
        "final_k": 5
    },
]

def process_file(reranker: Reranker, input_file: Path, output_file: Path, final_k: int):
    """Process a single file, performing reranking and saving results."""
    exist_id = set()
    if output_file.exists():
        with open(output_file, 'r', encoding='utf-8') as f:
            exist_id = {json.loads(line)["task_id"] for line in f}
        print(f"Output file exists, {len(exist_id)} task IDs found. These will be skipped.")

    print(f"\n- Input file: {input_file.name}")
    print(f"- Output file: {output_file.name}")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'a', encoding='utf-8') as f_out:

        lines = f_in.readlines()
        for line in tqdm(lines, desc=f"Reranking with {reranker.model_name.split('/')[-1]}"):
            data = json.loads(line.strip())
            task_id = data['task_id']
            query = data['question']
            documents = data.get('retrieved_results', [])

            if task_id in exist_id: continue
            if not documents: continue

            reranked_results = reranker.rerank(query, documents, top_k=final_k)

            result = {
                'task_id': task_id,
                'question': query,
                'retrieved_results': [res['retrieved_document'] for res in reranked_results]
            }
            f_out.write(json.dumps(result, ensure_ascii=False) + '\n')

if __name__ == "__main__":
    print("--- Starting Rerank post-processing ---")
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = json.load(f)

    reranker_models_config = config["post_processors"]["reranker"]["model"]
    reranker_base_dir = Path(config["post_processors"]["reranker"]["base_dir_prefix"])

    for task_group in TASKS_TO_RUN:
        dataset_key = task_group["dataset"]
        initial_k = task_group["initial_k"]
        final_k = task_group["final_k"]

        rerankers_to_use = list(reranker_models_config.keys()) if "all" in task_group["rerankers_to_use"] else task_group["rerankers_to_use"]
        embedders_to_rerank = task_group["embedders_to_rerank"]

        print("\n" + "="*80)
        print(f"Processing task group: Dataset='{dataset_key}'")

        for reranker_key in rerankers_to_use:
            reranker_instance = Reranker(reranker_key, config)

            for embedder_key in embedders_to_rerank:
                print(f"\n--> Reranker='{reranker_key}', Embedder='{embedder_key}'")

                embed_config = config["embedding_models"][embedder_key]
                dataset_config = config["datasets"][dataset_key]

                input_dir = Path(embed_config["base_dir_prefix"]) / dataset_config["dir_suffix"]
                input_file = input_dir / f"top_{initial_k}_{dataset_config['output_file_suffix']}.jsonl"

                if not input_file.exists():
                    print(f"[Warning] Input file not found, skipping: {input_file}")
                    continue

                output_dir = reranker_base_dir / dataset_config["dir_suffix"] / "top_k"
                output_file = output_dir / f"top_{final_k}_{dataset_config['output_file_suffix']}_{reranker_key}_on_{embedder_key}.jsonl"

                process_file(reranker_instance, input_file, output_file, final_k)

    print("\n--- All Rerank tasks complete! ---")
