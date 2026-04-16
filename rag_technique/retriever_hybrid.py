import json
import os
import pickle
from tqdm import tqdm
from pathlib import Path
import numpy as np
from multiprocessing import Pool
import time
from retrieve import Retriever

HYBRID_TASKS_TO_RUN = [
    # ("apps", "gte"),
    # ("codexglue", "sfr"),
    # ("codexglue_obf", "sfr"),
    # ("debugbench", "gte"),
    # ("livecodebench-gen", "gte"),
    # ("livecodebench-sum", "sfr"),
    # ("livecodebench-sum-obf", "sfr"),
    ("livecodebench-repair", "gte"),
]
CONFIG_PATH = "config.json"

# (see code)
TOP_K_EMBEDDING = 20
TOP_K_BM25 = 50
RRF_K = 60
DEFAULT_RANK = 50
FINAL_TOP_N = 5 # (see code)

# (see code)
NUM_PROCESSES = 8

# (see code)
bm25_model = None
all_bm25_doc_ids = None

def init_worker(model_path):
    """"""
    global bm25_model, all_bm25_doc_ids
    with open(model_path, 'rb') as f:
        data = pickle.load(f)
        bm25_model = data['bm25']
        all_bm25_doc_ids = data['doc_ids']

def process_fusion_task(task_item):
    """"""
    global bm25_model, all_bm25_doc_ids

    query_text = task_item["question"]
    dense_retrieved_docs = task_item["retrieved_results"]

    dense_rank_map = {f"{doc['corpus_source']}_{doc['original_id']}": rank
                      for rank, doc in enumerate(dense_retrieved_docs, 1)}

    # BM25 real-time retrieval
    tokenized_query = query_text.lower().split()
    doc_scores = bm25_model.get_scores(tokenized_query)
    top_n_indices = np.argsort(doc_scores)[-TOP_K_BM25:][::-1]
    bm25_rank_map = {all_bm25_doc_ids[i]: rank + 1 for rank, i in enumerate(top_n_indices)}

    # RRF fusion
    fused_scores = {}
    all_doc_ids_set = set(dense_rank_map.keys()) | set(bm25_rank_map.keys())
    for doc_id in all_doc_ids_set:
        rank_dense = dense_rank_map.get(doc_id, DEFAULT_RANK)
        rank_bm25 = bm25_rank_map.get(doc_id, DEFAULT_RANK)
        score = (1 / (RRF_K + rank_dense)) + (1 / (RRF_K + rank_bm25))
        fused_scores[doc_id] = score

    reranked_results = [{"doc_id": doc_id, "score": score} for doc_id, score in fused_scores.items()]
    sorted_fused_results = sorted(reranked_results, key=lambda x: x['score'], reverse=True)

    return {
        "task_id": task_item["task_id"],
        "question": query_text,
        "retrieved_results": sorted_fused_results[:FINAL_TOP_N]
    }

if __name__ == "__main__":
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = json.load(f)

    for dataset_key, dense_model_key in HYBRID_TASKS_TO_RUN:
        print(f"### (see code)

        dataset_config = config["datasets"][dataset_key]
        bm25_config = config["embedding_models"]["bm25"]
        dense_config = config["embedding_models"][dense_model_key]
        hybrid_config = config["embedding_models"]["rag_hybrid"]

        dataset_suffix = dataset_config['dir_suffix']

        bm25_model_path = Path(bm25_config["base_dir_prefix"]) / "bm25_model.pkl"
        dense_results_file = Path(dense_config["base_dir_prefix"]) / dataset_suffix / f"top_{TOP_K_EMBEDDING}_{dataset_config['output_file_suffix']}.jsonl"

        hybrid_dir = Path(hybrid_config["base_dir_prefix"]) / dataset_suffix
        hybrid_dir.mkdir(parents=True, exist_ok=True)

        fused_temp_file = hybrid_dir / f"fused_with_{dense_model_key}_temp.jsonl"
        final_output_file = hybrid_dir / f"top_{FINAL_TOP_N}_{dataset_config['output_file_suffix']}.jsonl"

        log_dir = hybrid_dir / "log"
        os.makedirs(log_dir, exist_ok=True)

        pass  # Chinese print removed

        if not bm25_model_path.exists():
            pass  # Chinese print removed
            continue
        if not dense_results_file.exists():
            pass  # Chinese print removed
            continue

        tasks_to_fuse = [json.loads(line) for line in open(dense_results_file, 'r', encoding='utf-8')]
        pass  # Chinese print removed

        with Pool(processes=NUM_PROCESSES, initializer=init_worker, initargs=(bm25_model_path,)) as pool:
            fused_results = list(tqdm(pool.imap(process_fusion_task, tasks_to_fuse), total=len(tasks_to_fuse), desc="processing"))

        # Write fused results to temp file
        with open(fused_temp_file, 'w', encoding='utf-8') as f:
            for item in fused_results:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

        # (see code)
        # (see code)
        dummy_retriever = Retriever(
            top_k=FINAL_TOP_N,
            top_k_file=final_output_file,
            corpus_config=config["corpus_config"],
            log_file=log_dir / f"hybrid_retrieval_{time.strftime('%Y%m%d_%H%M%S')}.log"
        )

        # Prepare final output file
        if os.path.exists(final_output_file):
            os.remove(final_output_file)

        with open(fused_temp_file, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc="processing"):
                item = json.loads(line)
                task_id = item["task_id"]
                query = item["question"]
                top_results_fused = item["retrieved_results"]  # List of {"doc_id": ..., "score": ...}

                # (see code)
                processed_results = dummy_retriever.process_retrieved_results(top_results_fused)
                dummy_retriever.save_retrieved_results(task_id, query, processed_results)

        # (see code)
        os.remove(fused_temp_file)

        pass  # Chinese print removed

    pass  # Chinese print removed
