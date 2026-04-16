# Knowledge Base of Empirical Rules for Code RAG

This knowledge base synthesizes the findings from our large-scale empirical study into a set of actionable guidelines for building effective RAG pipelines for software engineering tasks.

## 1.0 Query Processing Rules (RQ1)

* **Rule 1.1 (Principle: Default to the Baseline)**
    * For tasks with **high query clarity** (e.g., well-defined competitive programming problems), the original, unaltered query is a powerful and often superior baseline.
    * **Guideline:** Use the original query by default. Apply transformations only when a clear need, such as query ambiguity, is identified.

* **Rule 1.2 (Guideline: Use Elaboration for Ambiguity)**
    * For tasks with **low query clarity** or noisy inputs (e.g., obfuscated code), query elaboration is the most effective strategy.
    * **Reasoning:** Expanding the query provides crucial context that significantly improves retrieval relevance.

* **Rule 1.3 (Caution: Transformation Risks)**
    * Automated query transformations risk **"semantic drift"**—unintentionally altering the query's core intent or omitting critical details.
    * **Trade-off Alert:** Simplification can create a misleading trade-off, improving superficial code structure at the direct expense of functional correctness.

## 2.0 Retrieval Rules (RQ2)

* **Rule 2.1 (Principle: The Primacy of the Retriever)**
    * The retrieval stage is the most critical determinant of the pipeline's overall performance. All retrieval paradigms significantly outperform a zero-shot (non-RAG) baseline.
    * **Guideline:** Prioritize investment in a robust retriever over focusing solely on the generator's scale.

* **Rule 2.2 (Guideline: Select Retriever by Task Need)**
    * **Sparse Retrieval (`BM25`):** Prescribe for tasks reliant on **precise keyword matching** (e.g., algorithm names, library functions, error messages). It excels in text-to-code and code-to-code tasks.
    * **Dense Retrieval:** Prescribe for tasks where **semantic understanding** is paramount. Note that model scale and code-specialization do not guarantee superior performance; smaller, general-purpose models like `GTE` can be highly effective.

* **Rule 2.3 (Strategy: Hybrid as a Safe Default)**
    * Hybrid retrieval is a reliable but conservative strategy that consistently delivers strong results but rarely outperforms the single best retriever for a task.
    * **Guideline:** Use as a robust default when the optimal retrieval paradigm for a new or unknown task is uncertain.

* **Rule 2.4 (Trade-off Alert: Correctness vs. Fidelity)**
    * RAG for code repair introduces a fundamental trade-off, boosting **functional correctness** while degrading **structural fidelity** to the original code.
    * **Reasoning:** The generator is guided by external examples to produce a working fix, rather than a minimal, structurally similar edit.

## 3.0 Context Refinement Rules (RQ3)

* **Rule 3.1 (Principle: Avoid Re-ranking)**
    * For code tasks, re-ranking is an unreliable, high-cost component that provides minimal and often **negative** returns.
    * **Reasoning:** It degrades strong, keyword-based retrievals and fails to salvage weaker semantic retrievals.

* **Rule 3.2 (Guideline: Compression as a Last Resort)**
    * Context compression is a specialized tool for models with **strict context length limitations**. A native long-context model is always the superior strategy.
    * **Conditions for Use:** If absolutely necessary, its utility depends on:
        1.  **Sufficient Token Budget:** A budget of at least 8,000 tokens is crucial. Aggressive compression is consistently harmful.
        2.  **Compressor Choice:** Code-specialized compressors are significantly more robust for software engineering tasks.

* **Rule 3.3 (Trade-off Alert: Compression's Dual Effect)**
    * Compression can act as a **noise filter**, sometimes boosting functional correctness. However, this gain comes at the cost of discarding the code's original structural and stylistic context, exacerbating the Correctness vs. Fidelity trade-off.

## 4.0 Generation Rules (RQ4)

* **Rule 4.1 (Principle: The Generator Sets the Ceiling)**
    * A generator's effectiveness depends on both its **intrinsic reasoning capability** and its **skill in synthesizing retrieved context**. A model strong in both is a prerequisite for a high-performing system.

* **Rule 4.2 (Guideline: Select Generator by Task)**
    * There is no universally superior generator; model strengths are task-dependent.
    * **High-Complexity Reasoning** (e.g., algorithmic code generation): Prescribe powerful, large-scale generalist models like `DeepSeek-V3`.
    * **Specialized or Ambiguous Tasks** (e.g., code repair, obfuscated code): Prescribe well-tuned, instruction- or code-specific models like `Qwen2.5` or `Qwen2.5-C`.

* **Rule 4.3 (Guideline: Optimize Context Quantity 'k')**
    * More context is not always better. For most code tasks, performance peaks with a small number of documents (typically **k=3**).
    * **Reasoning:** Additional context beyond this optimum is more likely to introduce distracting noise than useful signal, causing performance to plateau or degrade.