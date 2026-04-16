import json
import os
import csv
import re
from pathlib import Path
from tqdm import tqdm
import evaluate # Hugging Face's library
from sentence_transformers import SentenceTransformer, util

GROUPS_TO_EVALUATE = {
    # "embedder": {
    #     "embedding_models": ["all"],
    #     "llm_models": ["qwen25"],
    #     "dataset": "livecodebench-sum",
    # },
    "generator": {
        "embedding_models": ["sfr", "no_embedder"],
        "llm_models": ["all"],
        "dataset": "livecodebench-sum",
    },
    # "generator": {
    #     "embedding_models": ["sfr", "no_embedder"],
    #     "llm_models": ["all"],
    #     "dataset": "livecodebench-sum-obf",
    # },
    # "querytrans": {
    #     "pre_processors": ["querytrans"],
    #     "llm_models": ["qwen25"],
    #     "dataset": "livecodebench-sum",
    # },
    # "rerank": {
    #     "post_processors": ["reranker"],
    #     "llm_models": ["qwen25"],
    #     "dataset": "livecodebench-sum",
    # },
    # "compression": {
    #     "post_processors": ["compression"],
    #     "llm_models": ["qwen25"],
    #     "dataset": "livecodebench-sum",
    # },
}
DYNAMIC_KEYS = {"post_processors", "pre_processors", "embedding_models"}
SUMMARY_DIR = "."   # Current directory = results_lcb-sum/
CONFIG_PATH = "../config.json"
os.environ['CUDA_VISIBLE_DEVICES'] = "0"
model = SentenceTransformer('intfloat/e5-mistral-7b-instruct', device='cuda')

def parse_summary_from_response(response: str) -> str:
    match = re.search(r"\[Code-Summary\]\s*(.*)", response, re.DOTALL)
    return match.group(1).strip() if match else ""

def load_ground_truth(dataset_path: Path) -> dict:
    with open(dataset_path, 'r', encoding='utf-8') as f:
        return {json.loads(line)['id']: json.loads(line)['content'] for line in f}

def evaluate_metrics(predictions: list[str], references: list[str]) -> dict:
    if not predictions or not references: return {}
    rouge = evaluate.load('rouge').compute(predictions=predictions, references=references)
    bleu = evaluate.load('sacrebleu').compute(predictions=predictions, references=[[ref] for ref in references])

    embeddings_pred = model.encode(predictions, convert_to_tensor=True, batch_size=16)
    embeddings_ref = model.encode(references, convert_to_tensor=True, batch_size=16)

    # Compute semantic similarity (cosine)
    cosine_scores = util.cos_sim(embeddings_pred, embeddings_ref)
    avg_semantic_score = float(cosine_scores.diag().mean())

    return {
        "bleu": round(bleu['score'], 4),
        "rougeL": round(rouge['rougeL'] * 100, 4),
        "semantic_sim": round(avg_semantic_score * 100, 4),
    }
    
def main():
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        main_config = json.load(f)
    
    for technic_root, group in GROUPS_TO_EVALUATE.items():
        print(f"\n### Evaluating: {technic_root.upper()} ###")

        technic_key = DYNAMIC_KEYS.intersection(group.keys()).pop()            
        technics = list(main_config[technic_key].keys()) if "all" in group[technic_key] else group[technic_key]
        llm_models = list(main_config['llm_models'].keys()) if "all" in group['llm_models'] else group['llm_models']
                    
        dataset_key = group['dataset']
        dataset_config = main_config['datasets'][dataset_key]
        dataset_path = Path(dataset_config['path'])
        dataset_result_suffix = dataset_key.split('livecodebench-sum')[-1]
        
        ground_truth_map = load_ground_truth(dataset_path)
        
        
        summary_csv_path = Path(SUMMARY_DIR) / f"result_{technic_root}{dataset_result_suffix}.csv"
        summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
        summary_results = []

        for technic_name in tqdm(technics, desc=f"Processing Techniques in '{technic_root}'"):
            base_dir_prefix = Path(main_config[technic_key][technic_name]['base_dir_prefix'])
            for llm_key in llm_models:
                llm_config = main_config['llm_models'][llm_key]
                llm_name_simple = llm_config['name_simplify']

                ans_dir = base_dir_prefix / dataset_config['dir_suffix'] / "llms_ans"
                
                if not ans_dir.exists(): continue
                file_pattern = f"ans_*_{llm_name_simple}_*.jsonl"
                answer_files = sorted(ans_dir.glob(file_pattern))
                
                for answer_file in tqdm(answer_files, desc=f"  -> Files for {technic_name}/{llm_key}", leave=False):
                    predictions, references = [], []
                    parsing_errors = 0
                    with open(answer_file, 'r', encoding='utf-8') as f:
                        generated_data = [json.loads(line) for line in f]

                    for item in generated_data:
                        task_id = item['task_id']
                        predicted_summary = parse_summary_from_response(item['response'])
                        
                        if not predicted_summary:
                            parsing_errors += 1
                            continue
                        
                        reference_summary = ground_truth_map.get(task_id)
                        if reference_summary:
                            predictions.append(predicted_summary)
                            references.append(reference_summary)
                    
                    scores = evaluate_metrics(predictions, references)
                    if not scores: continue

                    # Prepare a row to write to CSV
                    result_row = {
                        "technic_type": technic_key,
                        "technic_name": technic_name,
                        "file_name": answer_file.name,
                        "num_samples": len(predictions),
                        "parsing_errors": parsing_errors,
                        "bleu": scores.get("bleu"),
                        "rougeL": scores.get("rougeL"),
                        "semantic_sim": scores.get("semantic_sim"),
                    }
                    summary_results.append(result_row)

        
        if summary_results:
            print(f"\nSaving {technic_root} dimension results to {summary_csv_path}")
            with open(summary_csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=summary_results[0].keys())
                writer.writeheader()
                writer.writerows(summary_results)
            print("Saved successfully.\n")

if __name__ == "__main__":
    main()