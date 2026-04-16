# run_recomp_ranking.py
import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# os.environ['HF_HUB_OFFLINE'] = '1'

import json
import re
from tqdm import tqdm
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rerank import Reranker

CONFIG_PATH = "../config.json"
TASKS_TO_PROCESS = {
    # "apps": "gte",
    # "livecodebench-gen": "gte",
    # "codexglue": "sfr",
    # "codexglue_obf": "sfr",
    # "livecodebench-sum": "sfr",
    # "livecodebench-sum-obf": "sfr",
    # "debugbench": "gte",
    "livecodebench-repair": "gte",
}
INITIAL_K = 20
FINAL_RANKED_UNITS_K = 100
MIN_UNIT_LENGTH = 60        # average English sentence

def segment_document(doc: dict) -> list:
    """
    Segment a document into units based on its corpus source,
    filtering out units that are too short.
    """
    corpus_source = doc.get("corpus_source")
    content = doc.get("content")
    if not content or not isinstance(content, dict):
        return []

    def _split_text_into_units(text: str) -> list:
        """Split text into paragraphs, filter out empty and too-short units."""
        if not text or not isinstance(text, str):
            return []
        return [
            unit.strip() for unit in text.split('\n\n')
            if unit.strip() and len(unit.strip()) >= MIN_UNIT_LENGTH
        ]

    all_units = []

    if corpus_source == "stackoverflow":
        if content.get("type") == "answer":
            all_units.extend(_split_text_into_units(content.get("body", "")))
        elif content.get("type") == "question":
            best_answer = content.get("best_answer")
            if best_answer:
                all_units.extend(_split_text_into_units(best_answer))
            else:
                all_units.extend(_split_text_into_units(content.get("body", "")))
        return all_units

    elif corpus_source == "code_search_net":
        code = content.get("code")
        docstring = content.get("docstring")
        if code:
            all_units.append(f"```python\n{code}\n```")
        if docstring:
            all_units.extend(_split_text_into_units(docstring))
        return all_units

    elif corpus_source in ["code_contest_py", "leecode"]:
        code = content.get("solution") or content.get("completion")
        description = content.get("description", "")
        tags = content.get("tags", [])
        difficulty = content.get("difficulty")

        if code:
            all_units.append(f"```python\n{code}\n```")
        if description:
            all_units.extend(_split_text_into_units(description))
        if tags or difficulty:
            meta_info = f"Info: Difficulty is '{difficulty}', Tags are [{', '.join(tags)}]."
            all_units.append(meta_info)
        return all_units

    elif corpus_source == "python_api":
        doc_content = content.get("doc_content", "")
        all_units.extend(_split_text_into_units(doc_content))
        return all_units

    else:
        doc_str = json.dumps(content, ensure_ascii=False)
        code_block_pattern = re.compile(r"```.*?```", re.DOTALL)
        parts, code_blocks = code_block_pattern.split(doc_str), code_block_pattern.findall(doc_str)
        interleaved = []
        for i, part in enumerate(parts):
            if part.strip(): interleaved.append(("text", part.strip()))
        for i, code_block in enumerate(code_blocks):
            interleaved.insert(i * 2 + 1, ("code", code_block))

        for unit_type, text_content in interleaved:
            if unit_type == "text":
                all_units.extend(_split_text_into_units(text_content))
            else:
                all_units.append(text_content)
        return all_units

class UnitRanker:
    """A wrapper to unify ranking interfaces for different models."""
    def __init__(self, model_key: str, config: dict):
        self.model_key = model_key
        self.config = config

        if model_key in config["post_processors"]["reranker"]["model"]:
            self.ranker_type = "reranker"
            print(f"Loading Reranker model: {model_key}")
            self.model = Reranker(model_key, config)
        elif model_key in config["embedding_models"]:
            self.ranker_type = "dense_embedder"
            print(f"Loading Dense Embedding model: {model_key}")
            model_config = config["embedding_models"][model_key]
            model_id = model_config["embedding_model_identifier"]
            trust_code = model_config.get("trust_remote_code", False)
            self.model = SentenceTransformer(model_id, trust_remote_code=trust_code)
        else:
            raise ValueError(f"No valid ranking model found in config: {model_key}")

    def rank(self, query: str, units: list) -> list:
        if not units: return []

        if self.ranker_type == "reranker":
            docs = [{"content": unit} for unit in units]
            reranked_results = self.model.rerank(query, docs, top_k=len(units))
            return [res['retrieved_document']['content'] for res in reranked_results]

        elif self.ranker_type == "dense_embedder":
            query_emb = self.model.encode(query, normalize_embeddings=True)
            unit_embs = self.model.encode(units, normalize_embeddings=True)
            query_emb = np.asarray(query_emb, dtype='float32').reshape(1, -1)
            unit_embs = np.asarray(unit_embs, dtype='float32')
            dimension = unit_embs.shape[1]
            index = faiss.IndexFlatIP(dimension)
            index.add(unit_embs)
            distances, indices = index.search(query_emb, k=len(units))
            ranked_units = [units[i] for i in indices[0]]
            return ranked_units

if __name__ == "__main__":
    print("--- Starting Recomp flow (segmentation and ranking) ---")
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = json.load(f)

    recomp_config = config["post_processors"]["compression"]["recomp"]
    recomp_base_dir = Path(config["post_processors"]["compression"]["base_dir_prefix"])
    ranking_models = recomp_config["ranking_models"]

    for dataset_key, embedder_key in TASKS_TO_PROCESS.items():
        dataset_config = config["datasets"][dataset_key]
        embed_config = config["embedding_models"][embedder_key]

        input_file = Path(embed_config["base_dir_prefix"]) / dataset_config["dir_suffix"] / f"top_{INITIAL_K}_{dataset_config['output_file_suffix']}.jsonl"

        with open(input_file, 'r', encoding='utf-8') as f:
            tasks = [json.loads(line) for line in f]

        for ranker_key in ranking_models:
            output_dir = recomp_base_dir / dataset_config["dir_suffix"] / "recomp" / f"top_{FINAL_RANKED_UNITS_K}_units"
            output_dir.mkdir(parents=True, exist_ok=True)
            output_file = output_dir / f"ranked_by_{ranker_key}.jsonl"

            processed_ids = set()
            if output_file.exists():
                print(f"File exists, resuming: {output_file.name}")
                with open(output_file, 'r', encoding='utf-8') as f_check:
                    processed_ids.update(json.loads(line)['task_id'] for line in f_check)

            tasks_to_process = [task for task in tasks if task['task_id'] not in processed_ids]
            if not tasks_to_process:
                print(f"All tasks complete, nothing to resume.")
                continue

            print(f"\nProcessing: Dataset='{dataset_key}', Embedder='{embedder_key}', Ranker='{ranker_key}'")
            print(f"Total {len(tasks)} tasks, {len(tasks_to_process)} pending.")
            ranker = UnitRanker(ranker_key, config)

            with open(output_file, 'a', encoding='utf-8') as f_out:
                for task in tqdm(tasks_to_process, desc=f"Segmenting & Ranking with {ranker_key}"):
                    all_units = []
                    for doc in task.get("retrieved_results", []):
                        all_units.extend(segment_document(doc))

                    ranked_units = ranker.rank(task["question"], list(dict.fromkeys(all_units)))

                    f_out.write(json.dumps({
                        "task_id": task["task_id"],
                        "question": task["question"],
                        "ranked_units": ranked_units[:FINAL_RANKED_UNITS_K]
                    }) + '\n')

    print("\n--- Recomp segmentation and ranking complete ---")
