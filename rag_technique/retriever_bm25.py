import json
import os
import pickle
from tqdm import tqdm
from datasets import load_from_disk
from rank_bm25 import BM25Okapi
import numpy as np
from pathlib import Path
from retrieve import Retriever
from datetime import datetime

TASKS_TO_RUN = [
    # 'apps',
    # 'livecodebench-gen',
    # 'codexglue',
    # 'codexglue_obf',
    # 'livecodebench-sum',
    # 'livecodebench-sum-obf',
    # 'humanevalpack',
    # 'debugbench',
    'livecodebench-repair'
]

CONFIG_PATH = "config.json"
TOP_K = 5

class BM25_RAG:
    def __init__(self, corpus_config: dict, output_dir: str, top_k: int = 10):
        self.corpus_config = corpus_config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.top_k = top_k
        self.bm25_model_path = self.output_dir.parent / "bm25_model.pkl"

        self.bm25 = None
        self.doc_ids = None

    def build_or_load_index(self):
        """Load existing BM25 model or rebuild from scratch."""
        if self.bm25_model_path.exists():
            print(f"Loading BM25 model from {self.bm25_model_path}...")
            with open(self.bm25_model_path, 'rb') as f:
                data = pickle.load(f)
                self.bm25 = data['bm25']
                self.doc_ids = data['doc_ids']
            print(f"BM25 model loaded: {len(self.doc_ids)} documents.")
        else:
            self._build_index()

    def _build_index(self):
        """"""
        print("Building BM25 index...")
        tokenized_corpus, doc_ids = [], []

        for corpus_name, singel_corpus_config in self.corpus_config.items():
            print(f"--> Processing corpus: {corpus_name}")
            corpus_path = singel_corpus_config['corpus_path']
            corpus_type = singel_corpus_config['type']
            corpus_id_field = singel_corpus_config['id_field']
            corpus_text_fields = singel_corpus_config['text_fields']
            corpus_tag_field = singel_corpus_config.get('tag_field')

            if not os.path.exists(corpus_path): continue
            iterator = (json.loads(line) for line in open(corpus_path, 'r', encoding='utf-8')) if corpus_type == "jsonl" else load_from_disk(corpus_path)

            for item in tqdm(iterator, desc=f"   - {corpus_name}"):
                try:
                    doc_id_str = str(item[corpus_id_field])
                    doc_unique_id = f"{corpus_name}_{doc_id_str}"
                    text_parts = [item.get(field) or '' for field in corpus_text_fields]
                    if corpus_tag_field and item.get(corpus_tag_field):
                        text_parts.append('+'.join(item[corpus_tag_field]))
                    text = ''.join(filter(None, text_parts))
                    tokenized_corpus.append(text.lower().split())
                    doc_ids.append(doc_unique_id)
                except Exception: continue

        pass  # Chinese print removed
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.doc_ids = doc_ids

        pass  # Chinese print removed
        with open(self.bm25_model_path, 'wb') as f:
            pickle.dump({'bm25': self.bm25, 'doc_ids': self.doc_ids}, f)
        print(f"BM25 model saved to: {self.bm25_model_path}")

    def retrieve(self, query_text: str) -> list:
        """"""
        if not self.bm25:
            pass  # Chinese print removed
            return []
        tokenized_query = query_text.lower().split()
        doc_scores = self.bm25.get_scores(tokenized_query)
        top_n_indices = np.argsort(doc_scores)[-self.top_k:][::-1]
        return [{"doc_id": self.doc_ids[i], "score": float(doc_scores[i])} for i in top_n_indices]

if __name__ == "__main__":
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = json.load(f)

    corpus_config = config["corpus_config"]
    bm25_global_config = config["embedding_models"]["bm25"]

    for dataset_key in TASKS_TO_RUN:
        print(f"### (see code)

        # --- Build paths dynamically ---
        dataset_config = config["datasets"][dataset_key]
        output_dir = Path(bm25_global_config["base_dir_prefix"]) / dataset_config["dir_suffix"]
        results_path = output_dir / f"top_{TOP_K}_{dataset_config['output_file_suffix']}.jsonl"
        log_dir = output_dir / "log"
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(log_dir, f"bm25_log_{timestamp}.log")

        # 1. Initialize BM25 RAG system
        bm25_rag_system = BM25_RAG(
            corpus_config=corpus_config,
            output_dir=str(output_dir), # (see code)
            top_k=TOP_K
        )

        # 2. Build or load BM25 index
        bm25_rag_system.build_or_load_index()

        # (see code)
        helper_retriever = Retriever(
            corpus_config=corpus_config,
            top_k_file=str(results_path),
            top_k=TOP_K,
            log_file=str(log_file)
        )

        # (see code)
        eval_dataset_path = dataset_config["path"]
        pass  # Chinese print removed

        # (see code)
        task_id_set = set()
        if os.path.exists(results_path):
            with open(results_path, 'r', encoding='utf-8') as f:
                task_id_set = {json.loads(line)["task_id"] for line in f}
            pass  # Chinese print removed

        with open(eval_dataset_path, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc=f"BM25 retrieve ({dataset_key})"):
                item = json.loads(line)
                task_id = item[dataset_config["id_field"]]
                query = json.dumps({query_key: item[query_key] for query_key in dataset_config["query_field"]})

                if task_id in task_id_set:
                    continue

                # (see code)
                top_results_sparse = bm25_rag_system.retrieve(query)

                # (see code)
                processed_results = helper_retriever.process_retrieved_results(top_results_sparse)

                # (see code)
                helper_retriever.save_retrieved_results(task_id, query, processed_results)

        pass  # Chinese print removed

    pass  # Chinese print removed
