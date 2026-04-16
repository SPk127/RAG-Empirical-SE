import json
import numpy as np
import os
from sentence_transformers import SentenceTransformer
import requests
from datasets import load_from_disk
from tqdm import tqdm
import faiss
import logging
from datetime import datetime

class Retriever:
    def __init__(self, corpus_config: dict, top_k_file: str, top_k: int = 10, 
                 embedding_model_identifier: str = None, 
                 embedding_provider: str = None, 
                 embedded_corpus: str = None, 
                 trust_remote_code: bool = False, 
                 log_file: str = None):
        # --- Save config ---
        self.corpus_config = corpus_config
        self.top_k_file = top_k_file
        self.top_k = top_k
        self.embedding_model_identifier = embedding_model_identifier
        self.embedding_provider = embedding_provider
        self.embedded_corpus = embedded_corpus
        self.trust_remote_code = trust_remote_code

        # --- Heavy resources initialized lazily ---
        self.model = None
        self.index = None
        self.ids = None
        self.corpus_embeddings = None
        self.corpus_cache = {}

        # --- Logging and cache setup ---
        self.setup_logging(log_file)
        self.corpus_cache = {
            "python_api": None,
            "leecode": None,
            "code_search_net": None,
            "stackoverflow": None,
            "code_contest_py": None
        }
        
        self.logger.info("=" * 50)
        self.logger.info("Retriever initialized (lazy). Heavy resources will be loaded on first retrieval call.")

    def _load_retrieval_components(self):
        """
        Load all heavy retrieval resources (model, embeddings, FAISS index, corpus cache).
        """
        self.logger.info("="*50)
        self.logger.info("Retrieval requested — loading heavy resources...")
        
        # Validate required config
        if not all([self.embedding_provider, self.embedding_model_identifier, self.embedded_corpus]):
            raise ValueError("To perform retrieval, embedding_provider, embedding_model_identifier, and embedded_corpus must be provided at init.")

        # --- Load embedding model ---
        self.logger.info(f"Loading model '{self.embedding_model_identifier}' from '{self.embedding_provider}'...")
        if self.embedding_provider == 'sentence_transformer':
            if self.trust_remote_code == True:
                self.model = SentenceTransformer(self.embedding_model_identifier, trust_remote_code=True)
            else:
                self.model = SentenceTransformer(self.embedding_model_identifier)
        elif self.embedding_provider == 'ollama':
            self.model = self.embedding_model_identifier
        else:
            self.logger.error(f"Unsupported embedding_provider: {self.embedding_provider}")
            raise ValueError(f"Unsupported embedding_provider: {self.embedding_provider}")
        
        # Load embedding vectors
        self.logger.info("-" * 50)
        self.logger.info("Loading embeddings...")
        self.ids, self.corpus_embeddings = self.load_embeddings(self.embedded_corpus)
        self.logger.info(f"Embeddings loaded: {len(self.ids)} documents, dimension: {self.corpus_embeddings.shape[1]}")
        self.logger.info(f"Building FAISS index...")
        faiss.normalize_L2(self.corpus_embeddings)
        self.index = faiss.IndexFlatIP(self.corpus_embeddings.shape[1])
        self.index.add(self.corpus_embeddings)
        self.logger.info("FAISS index built.")
        self.logger.info("="*50)
        
        # Preload dataset corpora into memory cache
        self.logger.info("-" * 50)
        self.logger.info("Initializing corpus cache...")
        self.preload_datasets()

    def _ensure_retrieval_ready(self):
        """
        Guard: ensure all retrieval components are loaded before executing a search.
        """
        if self.model is None or self.index is None:
            self._load_retrieval_components()

    def preload_datasets(self):
        """
        Preload all corpora into memory and build ID-to-item lookup dicts for O(1) access.
        """
        self.logger.info("-" * 50)
        self.logger.info("Preloading all corpora into memory...")

        for corpus_name, single_corpus_config in self.corpus_config.items():
            # Validate path and config
            path = single_corpus_config['corpus_path']
            if not (path and os.path.exists(path)):
                self.logger.warning(f"Corpus '{corpus_name}' path '{path}' not found, skipping preload.")
                continue
            
            # Skip if already cached
            if self.corpus_cache.get(corpus_name):
                self.logger.info(f"Corpus '{corpus_name}' already cached, skipping reload.")
                continue

            self.logger.info(f"--> Preloading: {corpus_name}")
            
            iterator = None
            if single_corpus_config["type"] == "jsonl":
                # For jsonl, use a generator to read lazily
                iterator = (json.loads(line) for line in open(path, 'r', encoding='utf-8'))
            elif single_corpus_config["type"] == "dataset":
                iterator = load_from_disk(path)
            
            if not iterator: continue

            # Build ID-to-item dict for fast O(1) lookups
            id_field = single_corpus_config["id_field"]
            try:
                self.corpus_cache[corpus_name] = {
                    str(item[id_field]): item 
                    for item in tqdm(iterator, desc=f"   - Caching {corpus_name}")
                }
                self.logger.info(f"    '{corpus_name}' cached: {len(self.corpus_cache[corpus_name])} items.")
            except Exception as e:
                self.logger.error(f"Error caching corpus '{corpus_name}': {e}")

        self.logger.info("All corpora preloaded and cached.")


    def setup_logging(self, log_file=None):
        """
        Configure the logger.
        """
        # Reuse the same logger instance
        self.logger = logging.getLogger('retriever') 
        self.logger.setLevel(logging.INFO)

        # Clear existing handlers before adding new ones to avoid duplication
        # Ensures each Retriever instance uses its own log file path
        if self.logger.hasHandlers():
            self.logger.handlers.clear()

        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        
        if log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)

    def _generate_embedding_with_ollama(self, text: str):
        """
        Generate an embedding for a single text string via the Ollama API.
        See embed.py generate_embeddings_with_ollama for the batch version.
        """
        if not text:
            self.logger.error("Input text for Ollama embedding is empty.")
            return None

        api_url = "http://localhost:11434/v1/embeddings"
        try:
            response = requests.post(
                api_url,
                json={
                    "model": self.model,  # self.model is the model name string for Ollama
                    "input": [text]  # Ollama API expects a list for "input"
                },
                timeout=60
            )
            response.raise_for_status()
            response_data = response.json()

            if "data" in response_data and isinstance(response_data["data"], list) and len(response_data["data"]) > 0:
                if "embedding" in response_data["data"][0]:
                    return response_data["data"][0]["embedding"]
                else:
                    self.logger.error(f"Ollama API response missing 'embedding' key in data item. Item: {response_data['data'][0]}")
                    return None
            else:
                self.logger.error(f"Ollama API response format incorrect or empty data list. Response: {response.text}")
                return None

        except requests.exceptions.RequestException as e:
            self.logger.error(f"Error requesting Ollama API for single text ('{text[:50]}...'): {e}")
            return None
        except KeyError as e:
            self.logger.error(f"KeyError parsing Ollama API response for single text ('{text[:50]}...'): {e}")
            if 'response' in locals():
                self.logger.error(f"Received response: {response.text}")
            return None
        except json.JSONDecodeError as e:
            self.logger.error(f"JSONDecodeError parsing Ollama API response for single text ('{text[:50]}...'): {e}")
            if 'response' in locals():
                self.logger.error(f"Received response text: {response.text}")
            return None

    def load_embeddings(self, path):
        embeddings = []
        ids = []
        with open(path, 'rb') as f:
            try:
                while True:
                    obj = np.load(f, allow_pickle=True).item()
                    ids.append(obj['id'])
                    embeddings.append(obj['embedding'])
            except EOFError:
                pass
        embeddings = np.array(embeddings).astype('float32')
        return ids, embeddings

    def retrieve_top_k(self, text):
        """
        Retrieve the top-k most similar documents for the given query text.
        :param text: Query string.
        :return: List of dicts with doc_id and similarity score.
        """
        # --- Ensure resources are loaded ---
        self._ensure_retrieval_ready()
        
        text_embedding_np = None
        if self.embedding_provider == 'ollama':
            text_embedding_list = self._generate_embedding_with_ollama(text)
            if text_embedding_list is None:
                self.logger.error(f"Failed to generate Ollama embedding for query: {text[:100]}...")
                return [] # Return empty if embedding failed
            text_embedding_np = np.array(text_embedding_list).astype('float32').reshape(1, -1)
        elif self.embedding_provider == 'sentence_transformer':
            text_embedding_np = self.model.encode(text).reshape(1, -1).astype('float32')
        else:
            self.logger.error(f"Unsupported embedding_provider in retrieve_top_k: {self.embedding_provider}")
            return []

        if text_embedding_np is None: # Should be caught by earlier checks, but as a safeguard
            self.logger.error(f"Text embedding is None after attempting generation for: {text[:100]}...")
            return []
            
        faiss.normalize_L2(text_embedding_np)
        distances, indices = self.index.search(text_embedding_np, self.top_k)
        return [{"doc_id": self.ids[i], "score": float(distances[0][j])} for j, i in enumerate(indices[0])]

    def load_corpus_item(self, corpus_source, doc_id):
        """
        Retrieve a single item from the corpus cache by source and ID.
        :param corpus_source: Corpus name (python_api/stackoverflow/...).
        :param doc_id: Document ID.
        :return: Item dict or None.
        """
        try:
            # Check if corpus is in cache
            if corpus_source in self.corpus_cache:
                # O(1) dict lookup
                if self.corpus_cache[corpus_source] is None:
                    self.logger.warning(f"Corpus {corpus_source} not yet preloaded — loading now...")
                    self.preload_datasets()
                return self.corpus_cache[corpus_source].get(str(doc_id))
            else:
                self.logger.warning(f"Attempting to access uncached corpus: {corpus_source}")
                self.preload_datasets()
                # Check cache again after reload
                if corpus_source in self.corpus_cache:
                    return self.corpus_cache[corpus_source].get(str(doc_id))
                self.logger.warning(f"Failed to load corpus after retry: {corpus_source}")
                return None
        except Exception as e:
            self.logger.error(f"Error loading item from cache {corpus_source}/{doc_id}: {e}")
            return None

    def process_retrieved_results(self, top_results):
        """
        Enrich retrieved results with full corpus content.
        :param top_results: Raw retrieval results.
        :return: List of enriched result dicts.
        """
        processed_results = []
        for result in top_results:
            doc_id = str(result['doc_id'])
            score = result['score']
            
            # --- Parse doc_id to determine corpus source and original ID ---
            corpus_source, original_id = "", ""
            for source_name in self.corpus_config.keys():
                prefix = f"{source_name}_"
                if doc_id.startswith(prefix):
                    corpus_source = source_name
                    original_id = doc_id[len(prefix):]
                    break
            
            if not corpus_source:
                self.logger.warning(f"Could not parse corpus source from doc_id '{doc_id}'.")
                continue

            # --- Load document info ---
            doc_info = self.load_corpus_item(corpus_source, original_id)
            if not doc_info:
                self.logger.warning(f"Could not load document info for ID '{original_id}' from '{corpus_source}'.")
                continue

            # --- Build standardized result dict ---
            result_data = {
                "corpus_source": corpus_source,
                "original_id": original_id,
                "score": score,
                "content": doc_info  # Full corpus item as content
            }

            # --- Special handling for StackOverflow questions ---
            if corpus_source == "stackoverflow" and "ParentId" not in doc_info:
                highest_score_answer = None
                # Iterate over cached StackOverflow data to find the best answer
                if self.corpus_cache.get("stackoverflow"):
                    for answer_item in self.corpus_cache["stackoverflow"].values():
                        if answer_item.get("ParentId") == doc_info["Id"]:
                            if (highest_score_answer is None or 
                                answer_item.get("Score", 0) > highest_score_answer.get("Score", 0)):
                                highest_score_answer = answer_item
                
                # Replace content with structured question+answer dict
                result_data["content"] = {
                    "type": "question",
                    "title": doc_info.get("Title"),
                    "body": doc_info.get("Body"),
                    "best_answer": highest_score_answer.get("Body") if highest_score_answer else None,
                    "best_answer_score": highest_score_answer.get("Score") if highest_score_answer else None
                }
            
            processed_results.append(result_data)
        
        return processed_results

    def save_retrieved_results(self, task_id, question, processed_results):
        """
        Append retrieval results for one query to the output JSONL file.
        :param task_id: Task identifier.
        :param question: Original query text.
        :param processed_results: Enriched result list.
        """
        result_entry = {
            "task_id": task_id,
            "question": question,
            "retrieved_results": processed_results
        }
        self.logger.info(f"Saving task_id={task_id}: {len(processed_results)} results")
        with open(self.top_k_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(result_entry, ensure_ascii=False) + '\n')


if __name__ == "__main__":
    
    os.environ['CUDA_VISIBLE_DEVICES'] = '1'
    
    # Example usage — update paths to match your local setup.
    CORPUS_CC_NUMS = 10
    CORPUS_CONFIG = {
        "python_api": {
            "corpus_path": "/path/to/corpus/code_api/python_api.jsonl",
            "type": "jsonl",
            "id_field": "doc_id",
            "text_fields": ["doc_id", "doc_content"]
        },
        "stackoverflow": {
            "corpus_path": "/path/to/corpus/stackoverflow/so_py/filtered_data_3",
            "type": "dataset",
            "id_field": "Id",
            "text_fields": ["Body", "Title"]
        },
        "leecode": {
            "corpus_path": "/path/to/corpus/leecode/leecode.jsonl",
            "type": "jsonl",
            "id_field": "question_id",
            "text_fields": ["question_title", "completion"],
            "tag_field": "tags"
        },
        "code_search_net": {
            "corpus_path": "/path/to/corpus/code_search_net/CodeSearchNet.jsonl",
            "type": "jsonl",
            "id_field": "id",
            "text_fields": ["docstring", "code"]
        },
        "code_contest_py": {
            "corpus_path": "/path/to/corpus/code_contest/code_contests_py_10",
            "type": "dataset",
            "id_field": "cf_contest_id",
            "text_fields": ["description", "solution"],
            "tag_field": "cf_tags"
        }
    },

    EMBEDDING_PROVIDER = "sentence_transformer"
    EMBEDDING_MODEL_IDENTIFIER = "intfloat/multilingual-e5-small"
    BASE_DIR = f"/path/to/output/multilingual_e5_small/answers/corpus_cc_{CORPUS_CC_NUMS}"

    EMBEDDINGS_PATH = os.path.join(BASE_DIR, "embeddings.npy")
    DOC_IDS_PATH = os.path.join(BASE_DIR, "doc_ids.json")

    TOP_K = 10
    TOP_K_FILE = os.path.join(BASE_DIR, f"top_{TOP_K}_apps.jsonl")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    LOG_FILE = os.path.join(BASE_DIR, f"retrieve_log_{timestamp}.log")

    retriever = Retriever(
        embedding_model_identifier=EMBEDDING_MODEL_IDENTIFIER,
        embedding_provider=EMBEDDING_PROVIDER,
        embedded_corpus=EMBEDDINGS_PATH,
        top_k=TOP_K,
        top_k_file=TOP_K_FILE,
        corpus_config=CORPUS_CONFIG,
        log_file=LOG_FILE
    )
    with open("/path/to/dataset/code_gen/apps.jsonl", 'r', encoding='utf-8') as f:
        apps_data = [json.loads(line) for line in f]

    for item in tqdm(apps_data, desc="task processing"):
        question = item["question"]
        answer = item["solutions"]
        task_id = item["problem_id"]
        
        retrieve_text = f"QUESTION: {question} \n\n ANSWER: {answer}"        
        top_results = retriever.retrieve_top_k(retrieve_text)
        processed_results = retriever.process_retrieved_results(top_results)
        retriever.save_retrieved_results(task_id, question, processed_results)