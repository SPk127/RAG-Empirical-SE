import json
import os
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from embed import Embedder
from retrieve import Retriever
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# (see code)
TASKS_TO_RUN = [
    # ("bge", "apps"),
    # ("gte", "apps"),
    # ("granite", "apps"),
    # ("jina", "apps"),
    # ("e5", "apps"),
    # ("sfr", "apps"),

    # ("bge", "livecodebench-sum"),
    # ("gte", "livecodebench-sum"),
    # ("granite", "livecodebench-sum"),
    # ("jina", "livecodebench-sum"),
    # ("e5", "livecodebench-sum"),
    # ("sfr", "livecodebench-sum"),

    # ("bge", "livecodebench-sum-obf"),
    # ("gte", "livecodebench-sum-obf"),
    # ("granite", "livecodebench-sum-obf"),
    # ("jina", "livecodebench-sum-obf"),
    # ("e5", "livecodebench-sum-obf"),
    # ("sfr", "livecodebench-sum-obf"),

    # ("bge", "codexglue_obf"),
    # ("gte", "codexglue_obf"),
    # ("granite", "codexglue_obf"),
    # ("jina", "codexglue_obf"),
    # ("e5", "codexglue_obf"),
    # ("sfr", "codexglue_obf"),

    ("bge", "livecodebench-repair"),
    ("gte", "livecodebench-repair"),
    ("granite", "livecodebench-repair"),
    ("jina", "livecodebench-repair"),
    ("e5", "livecodebench-repair"),
    ("sfr", "livecodebench-repair"),
]

TOP_K = 5
CONFIG_PATH = "config.json"
os.environ['CUDA_VISIBLE_DEVICES'] = "0"

def run_single_task(model_name: str, dataset_name: str, top_k: int, config: dict):
    """"""
    print("\n" + "#"*80)
    print(f"### (see code)
    print("#"*80)

    # (see code)
    corpus_config = config["corpus_config"]
    model_config = config["embedding_models"][model_name]
    dataset_config = config["datasets"][dataset_name]

    # (see code)
    base_dir = Path(model_config["base_dir_prefix"]) / dataset_config["dir_suffix"]
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "log").mkdir(exist_ok=True)

    # (see code)
    embeddings_path = base_dir.parent / "embeddings.npy"
    doc_ids_path = base_dir.parent / "doc_ids.json"
    top_k_file = base_dir / f"top_{top_k}_{dataset_config['output_file_suffix']}.jsonl"

    # (see code)
    embedding_provider = model_config["embedding_provider"]
    embedding_model_identifier = model_config["embedding_model_identifier"]
    batch_size = model_config["batch_size"]
    trust_remote_code = model_config.get("trust_remote_code", False)
    os.environ['CUDA_VISIBLE_DEVICES'] = model_config.get("cuda_device", "0")

    dataset_path = dataset_config["path"]
    query_field = dataset_config["query_field"]
    id_field = dataset_config["id_field"]

    # (see code)
    pass  # Chinese print removed
    timestamp_em = datetime.now().strftime("%Y%m%d_%H%M%S")
    em_log_file = base_dir / f"log/embedding_log_{timestamp_em}.log"

    embedder = Embedder(
        embedding_model_identifier=embedding_model_identifier,
        embedding_provider=embedding_provider,
        embeddings_path=str(embeddings_path),
        trust_remote_code=trust_remote_code,
        doc_ids_path=str(doc_ids_path),
        corpus_config=corpus_config,
        batch_size=batch_size,
        save_every=10,
        log_file=str(em_log_file)
    )
    embedder.build_embeddings()
    pass  # Chinese print removed

    # --- 3. Run retrieval ---
    print("\n--- Step 2/3: Run retrieval ---")
    timestamp_re = datetime.now().strftime("%Y%m%d_%H%M%S")
    re_log_file = base_dir / f"log/retrieve_log_{timestamp_re}.log"

    retriever = Retriever(
        embedding_model_identifier=embedding_model_identifier,
        embedding_provider=embedding_provider,
        embedded_corpus=str(embeddings_path),
        trust_remote_code=trust_remote_code,
        top_k=top_k,
        top_k_file=str(top_k_file),
        corpus_config=corpus_config,
        log_file=str(re_log_file)
    )

    with open(dataset_path, 'r', encoding='utf-8') as f:
        data_items = [json.loads(line) for line in f]

    exist_id = set()
    if top_k_file.exists():
        with open(top_k_file, 'r', encoding='utf-8') as f:
            exist_id = {json.loads(line)['task_id'] for line in f}
        if len(exist_id) == len(data_items):
            pass  # Chinese print removed
            return

    for item in tqdm(data_items, desc="processing"):
        task_id = item[id_field]
        query = json.dumps({query_key: item[query_key] for query_key in query_field})

        if task_id in exist_id:
            continue

        retrieve_text = f"QUESTION: {query}"
        top_results = retriever.retrieve_top_k(retrieve_text)
        processed_results = retriever.process_retrieved_results(top_results)
        retriever.save_retrieved_results(task_id, query, processed_results)

    pass  # Chinese print removed
    pass  # Chinese print removed

def expand_tasks(tasks_to_run, all_models, all_datasets):
    """"""
    expanded = set()
    for model_key, dataset_key in tasks_to_run:
        models_to_run = all_models if model_key == "all" else [model_key]
        datasets_to_run = all_datasets if dataset_key == "all" else [dataset_key]

        for m in models_to_run:
            for d in datasets_to_run:
                expanded.add((m, d))

    return sorted(list(expanded))

if __name__ == "__main__":
    # (see code)
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        main_config = json.load(f)

    # (see code)
    all_model_keys = list(main_config["embedding_models"].keys())
    all_dataset_keys = list(main_config["datasets"].keys())
    final_tasks_to_run = expand_tasks(TASKS_TO_RUN, all_model_keys, all_dataset_keys)

    for i, (model_key, dataset_key) in enumerate(final_tasks_to_run):
        pass  # Chinese print removed
        run_single_task(
            model_name=model_key,
            dataset_name=dataset_key,
            top_k=TOP_K,
            config=main_config
        )

    pass  # Chinese print removed
