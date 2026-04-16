# run_querytrans_retrieval.py
import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
# os.environ['HF_HUB_OFFLINE'] = '1'

import json
from tqdm import tqdm
from pathlib import Path
from retrieve import Retriever
from datetime import datetime

# (see code)
CONFIG_PATH = "../config.json"
TOP_K = 5
EXPERIMENTS_TO_RUN = [
    # {"embedder": "gte", "dataset": "apps"},
    # {"embedder": "gte", "dataset": "livecodebench-gen"},
    # {"embedder": "sfr", "dataset": "codexglue"},
    # {"embedder": "sfr", "dataset": "codexglue_obf"},
    # {"embedder": "sfr", "dataset": "livecodebench-sum"},
    # {"embedder": "sfr", "dataset": "livecodebench-sum-obf"},
    # {"embedder": "gte", "dataset": "debugbench"},
    {"embedder": "gte", "dataset": "livecodebench-repair"},
]
TRANSFORMATION_MODEL_KEY = ["gpt-4o", 'deepseek_v3']  # "gpt-4o" , 'deepseek_v3'

if __name__ == "__main__":
    pass  # Chinese print removed
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = json.load(f)

    for experiment in EXPERIMENTS_TO_RUN:
        for trans_model in TRANSFORMATION_MODEL_KEY:
            embed_key = experiment["embedder"]
            dataset_key = experiment["dataset"]

            embed_config = config["embedding_models"][embed_key]
            dataset_config = config["datasets"][dataset_key]
            querytrans_config = config["pre_processors"]["querytrans"]
            model_simplify = config["llm_models"][trans_model]["name_simplify"]

            # (see code)
            transformed_queries_file = Path(querytrans_config["base_dir_prefix"]) / dataset_config["dir_suffix"] / f"transformed_queries_{dataset_config['output_file_suffix']}_{model_simplify}.jsonl"

            # (see code)
            output_base_dir = Path(querytrans_config["base_dir_prefix"]) / dataset_config["dir_suffix"] / "top_k"
            output_base_dir.mkdir(parents=True, exist_ok=True)
            log_dir = output_base_dir / 'log'
            log_dir.mkdir(parents=True, exist_ok=True)
            timestamp_em = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = log_dir / f"retrieval_{embed_key}_{dataset_key}_{timestamp_em}.log"


            pass  # Chinese print removed

            if not transformed_queries_file.exists():
                pass  # Chinese print removed
                continue

            # (see code)
            retriever = Retriever(
                corpus_config=config["corpus_config"],
                embedding_model_identifier=embed_config.get("embedding_model_identifier"),
                embedding_provider=embed_config.get("embedding_provider"),
                embedded_corpus=str(Path(embed_config["base_dir_prefix"]) / "embeddings.npy"),
                trust_remote_code=embed_config.get("trust_remote_code"),
                top_k=TOP_K,
                top_k_file="",
                log_file=log_file
            )

            with open(transformed_queries_file, 'r', encoding='utf-8') as f:
                tasks = [json.loads(line) for line in f]

            # (see code)
            query_types = {
                "original": lambda t: t["original_question"],
                "trssimple": lambda t: t["question_trans_simple"],
                "trsdetail": lambda t: t["question_trans_details"],
                "golden": lambda t: f"{t['original_question']} \n\n {t['original_answer']}"
            }

            for q_type, get_query_func in query_types.items():
                pass  # Chinese print removed

                # (see code)
                output_file = output_base_dir / f"top_{TOP_K}_{dataset_config['output_file_suffix']}_{q_type}_{model_simplify}.jsonl"
                retriever.top_k_file = str(output_file)

                if output_file.exists():
                    pass  # Chinese print removed
                    continue

                for task in tqdm(tasks, desc=f"  Retrieving ({q_type})"):
                    task_id = task["task_id"]
                    query_text = get_query_func(task)

                    if not query_text or not isinstance(query_text, str): continue

                    top_results = retriever.retrieve_top_k(query_text)
                    processed_results = retriever.process_retrieved_results(top_results)
                    retriever.save_retrieved_results(task_id, query_text, processed_results)

    pass  # Chinese print removed
