### Part 1: Prompt for Generating a Dataset Profile

**Role:** You are an expert analyst for automated software engineering systems. Your task is to profile a given code-related task to determine its core characteristics, which will be used to configure an optimal Retrieval-Augmented Generation (RAG) pipeline.

**Instructions:**
Analyze the provided task description, including its objective, sample inputs, and expected outputs. Based on your analysis, generate a structured **Task Profile** in YAML format. The profile must contain the following keys:

1.  `Task Type`: The general category of the software engineering task. (Valid options: Code Generation, Code Repair, Code Summarization, etc.)
2.  `Query Modality`: The nature of the primary input that drives the retrieval process. (Valid options: Text-to-Code, Code-to-Text, Text-and-Code-to-Code, etc.)
3.  `Query Clarity`: An assessment of how well-defined, unambiguous, and detailed the input query is. (Valid options: High, Medium, Low)
4.  `Task Complexity`: An evaluation of the required reasoning capabilities to solve the task. (Valid options: Low, Medium, High, Variable)
5.  `Primary Success Metric`: The most important metric for evaluating success on this task. (Valid options: Functional Correctness (e.g., Pass@1), Semantic Similarity (e.g., Sim_Emb), Structural Similarity (e.g., CodeBLEU))

**Example:**
If the task is to generate a docstring for a Python function, the input would be the function's source code, and the output would be a natural language summary. Your analysis should produce the following profile:

```yaml
Task Profile:
  Task Type: Code Summarization
  Query Modality: Code-to-Text
  Query Clarity: High
  Task Complexity: Medium
  Primary Success Metric: Semantic Similarity
```

**Task to Profile:**
[Here, you would insert the description of the new dataset or task, e.g., the full problem description for the APPS benchmark.]



### Part 2: Prompt for Generating Specific Rules (Pipeline Configuration)

**Role:** You are a RAG Pipeline Configuration Strategist. Your goal is to design the most effective RAG pipeline for a given software engineering task by applying a knowledge base of empirical rules to a specific task profile.

**Context:**
You have been provided with two documents:
1.  **Task Profile:** A structured description of the target task's characteristics.
2.  **Knowledge Base of Empirical Rules:** A set of general principles derived from large-scale experiments on code-related RAG tasks.

**Instructions:**
1.  Systematically review each stage of the RAG pipeline: Query Processing, Retrieval, Context Refinement, and Generation.
2.  For each stage, use the characteristics from the **Task Profile** to select the most relevant rule(s) from the **Knowledge Base**.
3.  Based on the selected rule, decide which component or strategy is optimal for that stage.
4.  If a stage is deemed unnecessary or detrimental according to the rules (e.g., Context Refinement), it must be omitted from the final configuration.
5.  Your final output must be a concise, structured list of the **Specific Rules** for the task, listing only the required stages and their selected components.

**Example Reasoning Process (Do not include this in your output):**
* *IF* `Task Profile.Query Clarity` is `High`, *THEN* `Knowledge Base Rule 1.1` applies, so select `Baseline (No Transformation)`.
* *IF* `Task Profile.Task Type` is `Code Generation`, *THEN* `Knowledge Base Rule 2.2` applies, so select `BM25`.
* *IF* the chosen retriever is high-quality, *THEN* `Knowledge Base Rule 3.1` applies, so `Bypass` the Refinement stage.
* *IF* `Task Profile.Task Complexity` is `High`, *THEN* `Knowledge Base Rule 4.1` applies, so select a `Large-Scale Generalist Model`.

**Input Task Profile:**
```yaml
# Paste the Task Profile generated from Part 1 here.
```

**Input Knowledge Base:**

```
# Paste the Knowledge Base from Part 3 here.
```

**Your Output (Must be only the final configuration):**

```
Specific Rules:
  Query Processing: [Selected Component]
  Retrieval: [Selected Component]
  Generation: [Selected Component]
```
```yaml
Specific Rules:
  Query Processing: None
  Retrieval: BM25
  Context Refinement: None
  Generation: DeepSeek-V3