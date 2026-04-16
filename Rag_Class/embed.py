import json
import numpy as np
import os
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from datasets import load_from_disk
import torch
import gc
import requests # Added for Ollama
import logging
import time
from datetime import datetime

class Embedder:
    def __init__(self, embedding_model_identifier, embedding_provider, embeddings_path, doc_ids_path, corpus_config, trust_remote_code=False, batch_size=256, save_every=10, log_file=None):
        """
        Initialize the Embedder.

        Args:
        - embedding_model_identifier (str): Model name or local path (SentenceTransformer) or model name string (Ollama).
        - embedding_provider (str): 'sentence_transformer' or 'ollama'.
        - embeddings_path (str): Path where embedding vectors are saved.
        - doc_ids_path (str): Path where processed document IDs are saved.
        - corpus_config (dict): Dict mapping corpus names to path/type config.
        - batch_size (int): Number of documents per processing batch.
        - save_every (int): Save processed IDs every N batches.
        - log_file (str): Log file path. Defaults to None (console only).
        """
        self.embedding_provider = embedding_provider
        self.model_identifier = embedding_model_identifier 
        self.embeddings_path = embeddings_path
        self.trust_remote_code=trust_remote_code
        self.doc_ids_path = doc_ids_path
        self.corpus_config = corpus_config
        self.batch_size = batch_size
        self.save_every = save_every
        
        # Configure logging
        self.setup_logging(log_file)
        
        # Log initialization info
        self.logger.info("=" * 50)
        self.logger.info("Embedder initialization config:")
        self.logger.info("-" * 50)
        self.logger.info(f"Embedding provider: {self.embedding_provider}")
        self.logger.info(f"Model identifier: {self.model_identifier}")
        self.logger.info(f"Embeddings path: {self.embeddings_path}")
        self.logger.info(f"Doc IDs path: {self.doc_ids_path}")
        self.logger.info(f"Batch size: {self.batch_size}")
        self.logger.info(f"Save every: {self.save_every} batches")
        self.logger.info(f"Number of corpora: {len(self.corpus_config)}")
        # Log corpus info
        self.logger.info("Corpus list:")
        for name, single_corpus_config in self.corpus_config.items():
            self.logger.info(f"  - {name}: {single_corpus_config['corpus_path']}")
        # Load model
        self.logger.info("-" * 50)
        self.logger.info(f"Loading model ({self.embedding_provider})...")
        
        if self.embedding_provider == 'sentence_transformer':
            if self.trust_remote_code == True:
                self.model = SentenceTransformer(self.model_identifier, trust_remote_code=True)
            else:
                self.model = SentenceTransformer(self.model_identifier)
        elif self.embedding_provider == 'ollama':
            self.model = self.model_identifier # For Ollama, self.model stores the model name string for the API.
        else:
            self.logger.error(f"Unsupported embedding_provider: {self.embedding_provider}")
            raise ValueError(f"Unsupported embedding_provider: {self.embedding_provider}")

        self.processed_docs = set()
        if os.path.exists(self.doc_ids_path):
            with open(self.doc_ids_path, 'r') as f:
                self.processed_docs = set(json.load(f))
                self.logger.info(f"Loaded {len(self.processed_docs)} previously processed doc IDs.")
        else:
            self.logger.info("No existing doc IDs file found; will create a new one.")
        
        self.logger.info("=" * 50)
    
    def setup_logging(self, log_file=None):
        """
        Configure the logger.
        
        Args:
        - log_file (str): Log file path. If None, only console output is used.
        """
        self.logger = logging.getLogger('embedder')
        self.logger.setLevel(logging.INFO)
        
        if self.logger.hasHandlers():
            self.logger.handlers.clear()
        # Create formatter
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        
        # # Add console handler (disabled)
        # console_handler = logging.StreamHandler()
        # console_handler.setFormatter(formatter)
        # self.logger.addHandler(console_handler)
        
        # Add file handler if a log file path is provided
        if log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)

    def generate_embeddings_with_ollama(self, texts):
        """
        Generate embeddings via the Ollama API (batch mode).

        Args:
        - texts (list): List of input text strings.

        Returns:
        - list: Embedding vectors on success, or list of None values on failure.
        """
        if not texts:
            return []

        embeddings = []
        api_url = "http://localhost:11434/v1/embeddings"  # Ollama API endpoint

        try:
            response = requests.post(
                api_url,
                json={
                    "model": self.model,
                    "input": texts
                },
                timeout=60  # Adjust timeout as needed
            )
            response.raise_for_status()  # Raise on HTTP errors
            response_data = response.json()
            
            # Validate response structure
            if "data" in response_data and isinstance(response_data["data"], list):
                for item in response_data["data"]:
                    if "embedding" in item:
                        embeddings.append(item["embedding"])
                    else:
                        self.logger.error(f"Ollama API response item missing 'embedding' key. Item: {item}")
                        embeddings.append(None)
                # Handle count mismatch between returned embeddings and input texts
                if len(embeddings) != len(texts):
                    self.logger.error(f"Ollama API returned {len(embeddings)} embeddings but expected {len(texts)}.")
                    # Pad with None to match input count
                    return [None] * len(texts)
            else:
                self.logger.error(f"Ollama API response missing 'data' list. Response: {response.text}")
                return [None] * len(texts)

        except requests.exceptions.RequestException as e:
            self.logger.error(f"Error requesting Ollama API (batch size {len(texts)}): {e}")
            return [None] * len(texts)
        except KeyError as e:
            self.logger.error(f"Failed to extract 'data'/'embedding' from Ollama response (batch size {len(texts)}): {e}")
            self.logger.error(f"Received response: {response.text if 'response' in locals() else 'N/A'}")
            return [None] * len(texts)
        except json.JSONDecodeError as e:
            self.logger.error(f"Failed to parse Ollama API JSON response (batch size {len(texts)}): {e}")
            self.logger.error(f"Received response text: {response.text if 'response' in locals() else 'N/A'}")
            return [None] * len(texts)

        return embeddings

    def build_embeddings(self):
        """
        Iterate over all corpora and generate embeddings.
        """
        first_batch = True # This flag determines 'wb' or 'ab' mode for the very first batch of the entire run
        start_time = time.time()
        total_processed = 0
        
        self.logger.info("Starting processing of all corpora")

        for corpus_name, single_corpus_config in self.corpus_config.items():
            if not single_corpus_config:
                self.logger.warning(f"No config found for corpus '{corpus_name}', skipping.")
                continue
            corpus_start_time = time.time()
            corpus_processed = 0
            path = single_corpus_config['corpus_path']
            
            if not os.path.exists(path):
                self.logger.warning(f"Corpus path does not exist: {path}. Skipping {corpus_name}.")
                continue
                
            # Process corpus
            self.logger.info(f"Processing corpus: {corpus_name}")
            corpus_processed = self.process_corpus(corpus_name, path, single_corpus_config, first_batch)
            
            if first_batch and corpus_processed > 0:
                first_batch = False
                
            # corpus_end_time = time.time()
            # corpus_duration = corpus_end_time - corpus_start_time
            # total_processed += corpus_processed
            
        #     self.logger.info(f"Finished corpus: {corpus_name}")
        #     self.logger.info(f"  Documents processed: {corpus_processed}")
        #     self.logger.info(f"  Time: {corpus_duration:.2f}s")
        #     if corpus_duration > 0:
        #         self.logger.info(f"  Speed: {corpus_processed/corpus_duration:.2f} docs/s")
        
        total_duration = time.time() - start_time
        self.logger.info("All corpora processed.")
        self.logger.info(f"  Total documents processed: {total_processed}")
        self.logger.info(f"  Total time: {total_duration:.2f}s")
        if total_duration > 0:
            self.logger.info(f"  Average speed: {total_processed/total_duration:.2f} docs/s")

    def process_corpus(self, corpus_name, path, config, first_batch):
        """
        Process a single corpus file.
        
        Args:
        - corpus_name (str): Corpus name key.
        - path (str): Corpus file or directory path.
        - config (dict): Corpus configuration dict.
        - first_batch (bool): True if this is the very first batch of the run.
        
        Returns:
        - int: Number of documents successfully processed.
        """
        current_batch_texts = []
        current_batch_ids = []
        batch_count = 1
        processed_count = 0
        skipped_count = 0
        
        try:
            if config["type"] == "jsonl":
                with open(path, 'r', encoding='utf-8') as f:
                    for line in tqdm(f, desc=f"Processing {corpus_name}"):
                        try:
                            item = json.loads(line)
                            doc_id = item[config["id_field"]]
                            doc_unique_id = f"{corpus_name}_{doc_id}"
                            
                            if doc_unique_id not in self.processed_docs:
                                # Build text string
                                text_parts = []
                                for field in config["text_fields"]:
                                    text_parts.append(item.get(field) or '')
                                
                                # Append tag field if present
                                if "tag_field" in config and config["tag_field"] in item:
                                    tags = item.get(config["tag_field"]) or []
                                    if tags:
                                        text_parts.append('+'.join(tags))
                                
                                text = ''.join(text_parts)
                                current_batch_texts.append(text)
                                current_batch_ids.append(doc_id)
                                processed_count += 1
                                
                                if len(current_batch_texts) >= self.batch_size:
                                    self.process_batch(current_batch_texts, current_batch_ids, first_batch, corpus_name, batch_count)
                                    if first_batch:
                                        first_batch = False
                                    current_batch_texts = []
                                    current_batch_ids = []
                                    batch_count += 1
                            else:  # Already processed — skip
                                skipped_count += 1
                                continue
                        except json.JSONDecodeError as e:
                            self.logger.error(f"Error parsing JSON line: {e}")
                            continue
                        except Exception as e:
                            self.logger.error(f"Error processing document: {e}")
                            continue
                            
            elif config["type"] == "dataset":
                dataset = load_from_disk(path)
                for item in tqdm(dataset, desc=f"Processing {corpus_name}"):
                    try:
                        doc_id = item[config["id_field"]]
                        doc_unique_id = f"{corpus_name}_{doc_id}"
                        
                        if doc_unique_id not in self.processed_docs:
                            # Build text string
                            text_parts = []
                            for field in config["text_fields"]:
                                text_parts.append(item.get(field) or '')
                            
                            # Append tag field if present
                            if "tag_field" in config and config["tag_field"] in item:
                                tags = item.get(config["tag_field"]) or []
                                if tags:
                                    text_parts.append('+'.join(tags))
                            
                            text = ''.join(text_parts)
                            current_batch_texts.append(text)
                            current_batch_ids.append(doc_id)
                            processed_count += 1
                            
                            if len(current_batch_texts) >= self.batch_size:
                                self.process_batch(current_batch_texts, current_batch_ids, first_batch, corpus_name, batch_count)
                                if first_batch:
                                    first_batch = False
                                current_batch_texts = []
                                current_batch_ids = []
                                batch_count += 1
                        else:  # Already processed — skip
                            skipped_count += 1
                    except Exception as e:
                        self.logger.error(f"Error processing dataset item: {e}")
                        continue
            
            # Process remaining items in the last partial batch
            if current_batch_texts:
                self.process_batch(current_batch_texts, current_batch_ids, first_batch, corpus_name, batch_count)
                
            if skipped_count > 0:
                self.logger.warning(f"Skipped {skipped_count} already-processed documents in {corpus_name}.")
                
        except Exception as e:
            self.logger.error(f"Error processing corpus {corpus_name}: {e}")
            
        return processed_count
    
    def process_batch(self, batch_texts, batch_ids, first_batch, corpus_name, batch_count):
        """
        Process one batch of documents.
        
        Args:
        - batch_texts (list): List of document text strings.
        - batch_ids (list): List of document IDs.
        - first_batch (bool): True if this is the very first batch of the run.
        - corpus_name (str): Corpus name key.
        - batch_count (int): Running batch counter.
        """
        self.process_and_save_batch(batch_texts, batch_ids, first_batch, corpus_name)
        
        if batch_count % self.save_every == 0:
            self.save_doc_ids()
            
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def process_and_save_batch(self, batch_texts, batch_ids, is_first_batch_overall, corpus_name):
        """
        Process a batch and save embeddings to disk.

        Args:
        - batch_texts (list): Document text strings.
        - batch_ids (list): List of document IDs.
        - first_batch (bool): Determines write mode ('wb' for first batch, 'ab' otherwise).
        - corpus_name (str): Name of the current corpus.
        """
        successful_embeddings_data = [] # List to hold tuples of (labeled_id, embedding_array)

        if self.embedding_provider == 'sentence_transformer':
            # Filter out None or empty texts before sending to sentence transformer
            valid_texts_for_st = []
            valid_ids_for_st = []
            original_indices_for_st = []

            for i, text in enumerate(batch_texts):
                if text and text.strip(): # Ensure text is not None and not just whitespace
                    valid_texts_for_st.append(text)
                    valid_ids_for_st.append(batch_ids[i])
                    original_indices_for_st.append(i)
                # else:
                #     self.logger.warning(f"Skipping empty text, ID: {corpus_name}_{batch_ids[i]}")

            if not valid_texts_for_st:
                self.logger.warning(f"No valid texts in batch for corpus: {corpus_name}. Skipping.")
                return
            elif len(valid_texts_for_st) != len(batch_texts):
                self.logger.warning(f"Number of invalid (empty) texts: {len(batch_texts) - len(valid_texts_for_st)}")

            batch_embeddings_np = None # Define to ensure it's available for del
            try:
                with torch.no_grad():
                    batch_embeddings_np = self.model.encode(
                        valid_texts_for_st,
                        batch_size=self.batch_size, # STransformer's internal batching
                        show_progress_bar=False,
                        convert_to_numpy=True
                    )
                
                for i, emb_np in enumerate(batch_embeddings_np):
                    labeled_id = f"{corpus_name}_{valid_ids_for_st[i]}"
                    successful_embeddings_data.append((labeled_id, emb_np))

            except Exception as e:
                self.logger.error(f"Error during SentenceTransformer encoding: {e}")
                # Decide how to handle partial batch failure if necessary
            finally:
                if batch_embeddings_np is not None:
                    del batch_embeddings_np
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        elif self.embedding_provider == 'ollama':
            # Filter out None or empty texts before sending to Ollama
            valid_texts_for_ollama = []
            original_indices_for_ollama = []
            for i, text in enumerate(batch_texts):
                if text and text.strip():
                    valid_texts_for_ollama.append(text)
                    original_indices_for_ollama.append(i)
                # else:
                #     self.logger.warning(f"Skipping empty text, ID: {corpus_name}_{batch_ids[i]}")
            
            if not valid_texts_for_ollama:
                self.logger.warning(f"No valid texts in batch for corpus: {corpus_name}. Skipping.")
                return
            elif len(valid_texts_for_ollama) != len(batch_texts):
                self.logger.warning(f"Number of invalid (empty) texts: {len(batch_texts) - len(valid_texts_for_ollama)}")

            raw_ollama_embeddings = self.generate_embeddings_with_ollama(valid_texts_for_ollama)

            for i, emb_list in enumerate(raw_ollama_embeddings):
                original_batch_idx = original_indices_for_ollama[i]
                current_doc_id = batch_ids[original_batch_idx]
                labeled_id = f"{corpus_name}_{current_doc_id}"
                if emb_list is not None:
                    successful_embeddings_data.append((labeled_id, np.array(emb_list)))
                else:
                    # Error already printed in generate_embeddings_with_ollama
                    self.logger.warning(f"Ollama embedding returned None for ID: {labeled_id}")
        else:
            raise ValueError(f"Unsupported embedding provider: {self.embedding_provider}")

        if not successful_embeddings_data:
            self.logger.warning(f"No embeddings generated in batch for corpus: {corpus_name}. Skipping save.")
            return

        # Determine file opening mode based on whether it's the very first batch of the entire run
        # This ensures the file is overwritten only once at the beginning if it's the first run.
        mode = 'wb' if is_first_batch_overall and not os.path.exists(self.embeddings_path) else 'ab'

        # Ensure embeddings_path directory exists
        os.makedirs(os.path.dirname(self.embeddings_path), exist_ok=True)

        with open(self.embeddings_path, mode) as f:
            for labeled_id, embedding_array in successful_embeddings_data:
                np.save(f, {"id": labeled_id, "embedding": embedding_array})
        
        # Update processed_docs with the IDs that were successfully processed and saved
        self.processed_docs.update([item[0] for item in successful_embeddings_data])


    def save_doc_ids(self):
        """
        Persist the set of processed document IDs to disk.
        """
        # Ensure doc_ids_path directory exists
        os.makedirs(os.path.dirname(self.doc_ids_path), exist_ok=True)
        with open(self.doc_ids_path, 'w') as f:
            json.dump(list(self.processed_docs), f)
        self.logger.info(f"Saved {len(self.processed_docs)} processed doc IDs to {self.doc_ids_path}")


if __name__ == "__main__":
    # Example usage — update paths to match your local corpus location.
    # Corpus files are NOT included in this repository due to size.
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
        "code_contest_py": {
            "corpus_path": "/path/to/corpus/code_contest/code_contests_py_10",
            "type": "dataset",
            "id_field": "cf_contest_id",
            "text_fields": ["description", "solution"],
            "tag_field": "cf_tags"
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
        }
    }

    # --- CHOOSE YOUR CONFIGURATION ---
    # Option 1: Sentence Transformer
    # EMBEDDING_PROVIDER = "sentence_transformer"
    # EMBEDDING_MODEL_IDENTIFIER = "intfloat/multilingual-e5-small"

    # Option 2: Ollama (ensure Ollama server is running and model is pulled)
    EMBEDDING_PROVIDER = "ollama"
    EMBEDDING_MODEL_IDENTIFIER = "unclemusclez/jina-embeddings-v2-base-code:latest"

    # --- COMMON CONFIG ---
    BASE_OUTPUT_DIR = "/path/to/output/answers/corpus_cc_10"
    EMBEDDINGS_PATH = os.path.join(BASE_OUTPUT_DIR, "embeddings_test.npy")
    DOC_IDS_PATH = os.path.join(BASE_OUTPUT_DIR, "doc_ids_test.json")
    
    # Configure log file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    LOG_FILE = os.path.join(BASE_OUTPUT_DIR, f"embedding_log_{timestamp}.log")

    BATCH_SIZE = 64 # Adjusted for potentially slower Ollama calls; STransformer can handle larger.
    SAVE_EVERY = 5  # Save processed IDs more frequently for testing

    print(f"Embedder Configuration:")
    print(f"  Provider: {EMBEDDING_PROVIDER}")
    print(f"  Model: {EMBEDDING_MODEL_IDENTIFIER}")
    print(f"  Embeddings Path: {EMBEDDINGS_PATH}")
    print(f"  Doc IDs Path: {DOC_IDS_PATH}")
    print(f"  Log File: {LOG_FILE}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Save Every: {SAVE_EVERY} batches")


    # Instantiate Embedder and run
    embedder = Embedder(
        embedding_model_identifier=EMBEDDING_MODEL_IDENTIFIER,
        embedding_provider=EMBEDDING_PROVIDER,
        embeddings_path=EMBEDDINGS_PATH,
        doc_ids_path=DOC_IDS_PATH,
        corpus_config=CORPUS_CONFIG,
        batch_size=BATCH_SIZE,
        save_every=SAVE_EVERY,
        log_file=LOG_FILE
    )
    embedder.build_embeddings()
    print("Embedding generation complete.")