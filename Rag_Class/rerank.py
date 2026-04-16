# reranker.py
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
from typing import List, Dict

class Reranker:
    def __init__(self, reranker_key: str, config: dict):
        """
        Initialize the Reranker and load the model specified by reranker_key.
        """
        try:
            reranker_config = config["post_processors"]["reranker"]["model"][reranker_key]
        except KeyError:
            raise ValueError(f"reranker_key '{reranker_key}' not found in config['post_processors']['reranker']['model']")

        self.model_name = reranker_config["model_identifier"]
        self.type = reranker_config["type"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"Loading reranker model: {self.model_name} (type: {self.type})")
        if self.type == "sequence_classification":
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self.device)
        elif self.type == "causal_lm":
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding_side='left')
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype="auto", device_map="auto")
            self._setup_qwen_tokens()
        else:
            raise ValueError(f"Unsupported reranker type: {self.type}")
        
        self.model.eval()
        print("Reranker model loaded.")

    # Methods: _setup_qwen_tokens, rerank, _rerank_seq_class, _rerank_causal_lm
    def _setup_qwen_tokens(self):
        """Prepare Qwen-specific prompt components and token IDs for causal LM reranking."""
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.max_length = 4096
        prefix_str = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
        suffix_str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = self.tokenizer.encode(prefix_str, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(suffix_str, add_special_tokens=False)
        self.default_instruction = 'Given a web search query, retrieve relevant passages that answer the query'

    @torch.no_grad()
    def rerank(self, query: str, documents: List[Dict], top_k: int) -> List[Dict]:
        """Dispatch to the appropriate rerank method based on model type."""
        if self.type == "sequence_classification":
            return self._rerank_seq_class(query, documents, top_k)
        elif self.type == "causal_lm":
            return self._rerank_causal_lm(query, documents, top_k)

    def _rerank_seq_class(self, query, documents, top_k):
        texts_to_rank = [json.dumps(doc.get("content", {})) for doc in documents]
        pairs = [[query, text] for text in texts_to_rank]
        inputs = self.tokenizer(pairs, padding=True, truncation=True, return_tensors='pt', max_length=512).to(self.device)
        scores = self.model(**inputs, return_dict=True).logits.view(-1,).float()
        
        doc_score_pairs = sorted(zip(documents, scores.cpu().tolist()), key=lambda x: x[1], reverse=True)
        
        # Wrap into standard output format
        return [{'retrieved_document': doc, 'rerank_score': score} for doc, score in doc_score_pairs[:top_k]]

    def _rerank_causal_lm(self, query, documents, top_k):
        texts_to_rank = [json.dumps(doc.get("content", {})) for doc in documents]
        prompts = [f"<Instruct>: {self.default_instruction}\n<Query>: {query}\n<Document>: {text}" for text in texts_to_rank]
        
        inputs = self.tokenizer(prompts, padding=False, truncation='longest_first', return_attention_mask=False, max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens))
        for i in range(len(inputs['input_ids'])):
            inputs['input_ids'][i] = self.prefix_tokens + inputs['input_ids'][i] + self.suffix_tokens
        
        inputs = self.tokenizer.pad(inputs, padding=True, return_tensors="pt").to(self.model.device)
        
        batch_logits = self.model(**inputs).logits[:, -1, :]
        batch_scores = torch.stack([batch_logits[:, self.token_false_id], batch_logits[:, self.token_true_id]], dim=1)
        scores = torch.nn.functional.log_softmax(batch_scores, dim=1)[:, 1].exp().cpu().tolist()

        doc_score_pairs = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
        
        return [{'retrieved_document': doc, 'rerank_score': score} for doc, score in doc_score_pairs[:top_k]]