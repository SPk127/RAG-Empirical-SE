import json
from typing import Union, List, Dict, Optional
import tiktoken  # for token counting
import re

class PromptBuilder:
    def __init__(self, 
                 max_examples: int = 10,
                 num_solutions: int = 1,
                 is_formatted: bool = False):
        """
        Initialize the PromptBuilder.
        
        Args:
            max_examples: Maximum number of retrieved examples to include.
            num_solutions: Number of solutions to generate.
            is_formatted: If True, corpus items are pre-formatted strings (skip _format_corpus_item).
        """
        self.max_examples = max_examples
        self.num_solutions = num_solutions
        self.retrieved_k_context = ''
        self.is_formatted = is_formatted
    
    def _format_corpus_item(self, item: Union[str, Dict]) -> str:
        """Format a single retrieved corpus item into a readable string."""
        if self.is_formatted:
            return item
        
        source = item["corpus_source"]
        content = item["content"]
        
        if source == "python_api":
            # Python API documentation
            parts = [
                f"### Python API Documentation: {content.get('file_path', '')}",
                f"Description: {content.get('doc_content', '')}",
                f"Parameters: {content.get('parameters_and_returns', '')}"
            ]
            return "\n".join(filter(None, parts))
        
        elif source == "stackoverflow":
            # StackOverflow Q&A
            content_type = content.get("type", "")
            if content_type == "question":
                parts = [
                    f"### StackOverflow Question: {content.get('title', '')}",
                    f"Question: {content.get('body', '')}",
                    f"Best Answer (Score: {content.get('best_answer_score', 'N/A')}):",
                    content.get("best_answer", "")
                ]
            else:
                parts = [
                    "### StackOverflow Answer",
                    f"Score: {content.get('score', 'N/A')}",
                    f"Content: {content.get('body', '')}"
                ]
            return "\n".join(filter(None, parts))
        
        elif source == "code_contest_py":
            # Competitive programming problem
            parts = [
                f"### Programming Contest Problem from Code Contest",
                f"Difficulty: {content.get('difficulty', 'N/A')}",
                f"Tags: {content.get('tags', '')}",
                f"Description: {content.get('description', '')}",
                "Solution:",
                f"```{content.get("solution", "")}```"
            ]
            return "\n".join(filter(None, parts))
        
        elif source == "leecode":
            # Competitive programming problem
            parts = [
                f"### Programming Contest Problem from Leecode",
                f"Difficulty: {content.get('difficulty', 'N/A')}",
                f"Tags: {content.get('tags', '')}",
                f"Question title: {content.get('question_title', '')}",
                "Completion:",
                f"```{content.get("completion", "")}```"
            ]
            return "\n".join(filter(None, parts))
        
        elif source == "code_search_net":
            # Competitive programming problem
            parts = [
                f"### Programming Contest Problem from Code Search Net",
                f"Docstring: {content.get('docstring', '')}",
                f"Func_name: {content.get('func_name', '')}",
                "Code:",
                f"```{content.get("code", "")}```"
            ]
            return "\n".join(filter(None, parts))
        
        elif source == "apps":
            # APPS golden corpus — take n items
            question = content.get("question", "")
            solutions = content.get("solutions", "")
            
            descirbe_pattern = r'(.*?)-----Input-----'
            corpus_num_pattern = r'g(\d+)'
            
            parts = []
            
            corpus_num_se = re.search(corpus_num_pattern, self.max_examples)
            corpus_num = int(corpus_num_se.group(1) if corpus_num_se else "1")
            
            question_filtered = re.search(descirbe_pattern, question, re.S)
            question_description = question_filtered.group(1) if question_filtered else ""
            
            solutions = json.loads(solutions) if solutions else []
            solution_nums = len(solutions)
            
            for i in range(min(corpus_num, solution_nums)):
                part = [
                    f"### Apps Problem",
                    f"Description: {question_description}",
                    f"Solutions:",
                    f"```{solutions[i]}```"
                ]
                parts.append("\n".join(filter(None, part)))
                
            return "\n\n".join(filter(None, parts))
        
        elif source == "codexglue":
            # CodeXGLUE format
            parts = [
                f"### Programming Contest Problem from CodeXGlue",
                f"Code: {content.get('code', '')}",
                f"Docstring: {content.get('docstring', '')}"
            ]
            return "\n".join(filter(None, parts))
        
        elif source == "humanevalpack":
            # HumanEvalPack format
            parts = [
                f"### Humanevalpack Problem",
                f"Question: {content.get('question', '')}",
                f"Solution: {content.get('solution', '')}"
            ]
            return "\n".join(filter(None, parts))
        
        elif source == "debugbench":
            # DebugBench format
            parts = [
                f"### DebugBench Problem",
                f"Question: {content.get('question', '')}",
                f"Solution: {content.get('solution', '')}"
            ]
            return "\n".join(filter(None, parts))
        
        elif source == "livecodebench":
            # LiveCodeBench format
            parts = [
                f"### LiveCodeBench Problem: {content.get('title', '')}",
                f"Description: {content.get('content', '')}",
                "Solution:",f"```{content.get('solution', '')}```"
            ]
            return "\n".join(filter(None, parts))
        
        return ""
    
    def _collect_corpus(self, top_results: List[Dict]) -> str:
        """
        Collect and format retrieved corpus items into a context string.
        
        Args:
            top_results: List of retrieved result dicts.
        Returns:
            Formatted context string.
        """
        selected_items = []
        if self.max_examples in ['g1', 'g3', 'g5']:
            for item in top_results:
                formatted_item = self._format_corpus_item(item)
                selected_items.append(formatted_item)
        else:
            for item in top_results[:self.max_examples]:
                formatted_item = self._format_corpus_item(item)           
                selected_items.append(formatted_item)
        
        return "\n\n".join(selected_items)
    
    def _gen_get_format_instructions(self) -> str:
        """Generate the output format instructions for code generation."""
        format_prompt = f"""
Please provide {self.num_solutions} different solution(s) using the following format for each solution:

[Solution {i}] 
```python
(Only display the final version of your Python code here. No test code or other content!)
```
"""
        return format_prompt
    
    def gen_general_prompt(self, question: str, retrieved_docs: List[Dict], starter_code: str = "") -> str:

        retrieved_context = self._collect_corpus(retrieved_docs)
            
        prompt = f"""
# Task Overview
You are an experienced Python developer. Please write a solution to the following problem based on the given format of inputs and outputs.

## Problem Description
{question}

## Starter Code
{starter_code if starter_code else "<No starter code provided for this problem.>"}

## Relevant Context
(Top {self.max_examples} most relevant technical references retrieved from a RAG-based system.)  
{retrieved_context}

## Implementation Guidelines
Please follow these best practices strictly when writing your solution:

1. Follow the exact input/output format described in the problem—do not infer or assume variations.
2. Aim for the lowest possible time and space complexity. Prefer the most efficient algorithm.
3. Handle all relevant edge cases and invalid inputs robustly.
4. Integrate seamlessly with the starter code if provided.
5. Ensure that your solution passes all test cases.

## Output Format
Your final response must follow this exact structure:

[Solution Explanation]  
(A concise technical explanation, no more than 20 words.)

{self._gen_get_format_instructions()}

## Formatting Reminders
1. Enclose your code using triple backticks (```) with the python tag.

2. Do not repeat, summarize, or reprint the code outside the code block.

3. Output only what's asked—no extra commentary or explanation beyond the required sections. 

4. Number solutions from 1 to {self.num_solutions}.
"""

        return prompt
    
    def gen_zero_shot_prompt(self, question: str, starter_code: str = "") -> str:

        prompt = f"""
        # Task Overview
You are an experienced Python developer. Please write a solution to the following problem based on the given format of inputs and outputs.

## Problem Description
{question}

## Starter Code
{starter_code if starter_code else "<No starter code provided for this problem.>"}

## Implementation Guidelines
Please follow these best practices strictly when writing your solution:

1. Follow the exact input/output format described in the problem—do not infer or assume variations.
2. Aim for the lowest possible time and space complexity. Prefer the most efficient algorithm.
3. Handle all relevant edge cases and invalid inputs robustly.
4. Integrate seamlessly with the starter code if provided.
5. Ensure that your solution passes all test cases.

## Output Format
Your final response must follow this exact structure:

[Solution Explanation]  
(A concise technical explanation, no more than 20 words.)

{self._gen_get_format_instructions()}

## Formatting Reminders
1. Enclose your code using triple backticks (```) with the python tag.

2. Do not repeat, summarize, or reprint the code outside the code block.

3. Output only what's asked—no extra commentary or explanation beyond the required sections. 
"""
        
        return prompt
    
    def gen_query_trans_prompt_simple(self, question:str) -> str:
        """
        Build a concise query-transformation prompt for code generation.
        """
        prompt = f"""You are an expert query rewriting assistant. Your primary goal is to transform a given programming problem description into a concise, keyword-rich, and unambiguous search query. This transformed query will be used to find the most relevant code examples or problem solutions from a large database.

Focus on the following when transforming the query:
1.  **Core Logic:** Identify and emphasize the fundamental algorithm, data structures, or programming techniques required.
2.  **Key Entities & Constraints:** Extract essential nouns, verbs, and constraints that define the problem's unique characteristics.
3.  **Clarity & Conciseness:** Remove any conversational fluff, examples, or overly narrative parts. The query should be direct.
4.  **Searchability:** Use terms and phrasing that are likely to yield relevant results in a search system.
5.  **Detail Enhancement (If Necessary):** If the original problem is too vague, infer and add specific technical details that would narrow down the search appropriately for a programming context. For instance, if it mentions "a graph problem," you might refine it to "directed graph shortest path problem" if context implies.

Original Programming Problem Description:
"{question}"

Based on the description, generate a single, optimized search query.
The query should be a clear, concise string, ideally no more than ten sentences.

Transformed Search Query:
"""

        return prompt
    
    def gen_query_trans_prompt_details(self, question:str) -> str:
        """
        Build a detailed query-transformation prompt for code generation.
        """
        prompt = f"""
# Prompt: Detailed Programming Problem Elaboration

## Persona
You are an expert programming problem analyst and elaborator.

## Primary Goal
Your primary goal is to transform a given programming problem description into a **comprehensive, detailed, and easy-to-understand specification**. Instead of creating a concise search query, your task is the opposite: to **enrich and elaborate** on the problem, making it maximally informative for a programmer who needs to solve it.

---

## Core Instructions
Your generated output must be well-structured and include the following sections. Follow the format in the example below precisely.

1.  **Core Objective:** Clearly restate the fundamental goal of the problem.
2.  **Key Concepts & Algorithms:** Go beyond just listing keywords. Explicitly name relevant algorithms (e.g., Dynamic Programming, Backtracking, Two-Pointers) or data structures (e.g., Hash Map, Priority Queue, Graph) and briefly explain *why* they are a good fit for this problem.
3.  **Detailed Input & Output:**
    * **Input:** Specify the exact format, data types, and names of all input variables (e.g., "An array of integers named `nums`.").
    * **Output:** Clearly define the expected output, including its data type and structure (e.g., "An array containing two integers representing the indices.").
4.  **Examples (with Explanation):** Provide at least two concrete examples. Each example must include the input, the correct output, and a **step-by-step explanation** of how the output is derived from the input.
5.  **Constraints & Edge Cases:**
    * **Constraints:** List all explicit or reasonably inferred constraints (e.g., 2 <= nums.length <= 10^4, "Numbers can be negative").
    * **Edge Cases:** Proactively identify and mention potential edge cases to consider (e.g., "What if the input array is empty?", "What if no solution exists?").
6.  **Pseudocode :** Briefly outline a high-level strategy or provide pseudocode to guide the thought process for solving the problem.

---

## Desired Output Format and Example
To ensure clarity and prevent overly brief responses, your output **must** follow the structure demonstrated in the example below.

### **Detailed Problem Specification: Two Sum**

#### **1. Core Objective**
The goal is to find the indices of two distinct numbers within a given integer array that sum up to a specified target value.

#### **2. Key Concepts & Algorithms**
* **Hash Map (or Dictionary):** This is a highly efficient data structure for this problem. It allows for O(1) average time complexity for lookups. We can store numbers we've already seen and their indices, making it fast to check if the complement of the current number (i.e., `target - current_number`) exists in the map.

#### **3. Detailed Input & Output**
* **Input:**
    * `nums`: An array of integers.
    * `target`: An integer representing the target sum.
* **Output:**
    * An array or list containing two integers, which are the 0-based indices of the two numbers that sum to `target`. If no solution exists, the behavior can be defined (e.g., return an empty array or `null`).

#### **4. Examples (with Explanation)**

* **Example 1:**
    * **Input:** `nums = [2, 7, 11, 15]`, `target = 9`
    * **Output:** `[0, 1]`
    * **Explanation:**
        1.  At index 0, the number is `2`. The required complement is `9 - 2 = 7`.
        2.  We look for `7` in the rest of the array.
        3.  We find `7` at index 1.
        4.  Therefore, the indices `0` and `1` correspond to the numbers that sum to the target.

* **Example 2:**
    * **Input:** `nums = [3, 2, 4]`, `target = 6`
    * **Output:** `[1, 2]`
    * **Explanation:**
        1.  At index 0, the number is `3`. The required complement is `6 - 3 = 3`. We don't find another `3`.
        2.  At index 1, the number is `2`. The required complement is `6 - 2 = 4`.
        3.  We look for `4` and find it at index 2.
        4.  The result is the pair of indices `[1, 2]`.

#### **5. Constraints & Edge Cases**
* **Constraints:**
    * `2 <= nums.length <= 10^4`
    * `-10^9 <= nums[i] <= 10^9`
    * `-10^9 <= target <= 10^9`
    * It is guaranteed that exactly one solution exists for each input.
    * You may not use the same element twice.
* **Edge Cases (to consider in a general version):**
    * An input array with no solution.
    * An input array containing duplicate numbers.

#### **6. High-Level Approach**
1.  Initialize an empty hash map, `seen_map`, to store `number -> index`.
2.  Iterate through the `nums` array with an index `i` and value `num`.
3.  For each `num`, calculate its `complement = target - num`.
4.  Check if `complement` exists as a key in `seen_map`.
    * If yes, you have found the solution. Return `[seen_map[complement], i]`.
    * If no, add the current `num` and its index `i` to the map: `seen_map[num] = i`.
5.  If the loop finishes without finding a solution, handle the "no solution" case.

---

## Your Task

**Original Programming Problem Description:**
`{question}`

---

**Generated Detailed Problem Specification:**


"""

        return prompt
    
    def gen_create_rerank_prompt(self, query: str, documents: List[Dict]) -> str:
        """
        Build a high-quality reranking prompt for an LLM.
        """
        formatted_docs = []
        for i, doc in enumerate(documents):
            formatted_docs.append(f"### Document ID: {i}\n```json\n{doc}\n```")
        
        documents_str = "\n\n".join(formatted_docs)

        prompt = f"""You are an expert in code analysis and a relevance ranking specialist. Your task is to act as a reranker. You will be given a user's programming query and a list of retrieved code snippets (documents). Your goal is to re-evaluate and score the relevance of each document to the query.

**Your evaluation criteria must be based on the following, in order of importance:**
1.  **Direct Functionality Match**: Does the code in the document directly and completely solve the user's query?
2.  **Correctness and Best Practices**: Is the code functionally correct, efficient, and does it use modern, non-deprecated libraries and methods?
3.  **Completeness and Usability**: Is the snippet a full, self-contained, and usable example, or is it an incomplete fragment that would require significant effort to use?
4.  **Clarity and Readability**: Is the code well-formatted and easy to understand?

**Scoring System:**
You must assign a relevance score from 1 to 5 to each document:
- **5 (Perfect Match)**: The document perfectly and directly answers the user's query with a high-quality, complete code example.
- **4 (High Relevance)**: The document contains the core logic needed to solve the query but might be missing some context or requires minor modifications.
- **3 (Moderate Relevance)**: The document is on-topic and related to the query but does not provide a direct solution. For example, it might show a related function or a different use case.
- **2 (Low Relevance)**: The document is only tangentially related to the query's concepts.
- **1 (Irrelevant)**: The document is completely off-topic.

**Input:**

**[QUERY]**
{query}

**[DOCUMENTS]**
{documents_str}

**Your Task:**
Carefully analyze each document against the query based on the criteria provided. Output your final ranking scores as a single, valid JSON array of objects. Each object in the array must contain "document_id" (the original ID from the input) and your calculated "relevance_score".

**Output Format (JSON ONLY):**
- The output must be a single JSON array.
- Do not include any other text, explanations, or apologies outside of the JSON array.
- Ensure every document ID from the input is present in your output.

Example of expected output format:
```json
[
{{
    "document_id": 0,
    "relevance_score": 5
}},
{{
    "document_id": 1,
    "relevance_score": 3
}}
]
```

**JSON Output:**
"""
        return prompt

    def _sum_get_format_instructions_single(self) -> str:
        """Generate output format instructions for code summarization (single answer)."""
        return """
Please provide a single summary using the following fixed format:

[Code-Summary]
(A concise, natural language summary of the code's functionality, written as a high-quality docstring.)
"""

    def sum_general_prompt(self, question: str, retrieved_docs: List[Dict]) -> str:
        """
        Build a RAG prompt for code summarization with retrieved context.
        """
        retrieved_context = self._collect_corpus(retrieved_docs)

        prompt = f"""
# Task Overview
You are an expert programmer, highly skilled at reading and summarizing code. Your task is to create a concise, natural language summary for the provided Python code snippet.

## Code to Summarize
```python
{question}
````

## Relevant Context

(Top {self.max_examples} most relevant examples of code and their corresponding summaries, retrieved from a RAG-based system.)
{retrieved_context}

## Summarization Guidelines

Please follow these best practices strictly when writing your summary:

1.  **Focus on High-Level Purpose:** Explain what the code *does* (its primary goal), its main inputs, and what it returns. Do not provide a line-by-line explanation.
2.  **Be Concise and Clear:** The summary should be easy to understand for another developer. Aim for the style of a high-quality docstring.
3.  **Accuracy is Key:** Do not infer or invent functionality that is not explicitly present in the code.
4.  **Natural Language:** The output must be a well-written English sentence or paragraph, not code or pseudocode.

## Output Format

Your final response must follow this exact structure, providing only the summary as requested:

{self._sum_get_format_instructions_single()}

## Formatting Reminders

1.  Do not repeat, summarize, or reprint the original code in your output.

2.  Output only what's asked for—no extra commentary or explanation beyond the required sections.
    """
        return prompt

    def sum_zero_shot_prompt(self, question: str) -> str:
        """
        Build a zero-shot prompt for code summarization.
        """
        prompt = f"""

# Task Overview

You are an expert programmer, highly skilled at reading and summarizing code. Your task is to create a concise, natural language summary for the provided Python code snippet.

## Code to Summarize

```python
{question}
```

## Summarization Guidelines

Please follow these best practices strictly when writing your summary:

1.  **Focus on High-Level Purpose:** Explain what the code *does* (its primary goal), its main inputs, and what it returns. Do not provide a line-by-line explanation.
2.  **Be Concise and Clear:** The summary should be easy to understand for another developer. Aim for the style of a high-quality docstring.
3.  **Accuracy is Key:** Do not infer or invent functionality that is not explicitly present in the code.
4.  **Natural Language:** The output must be a well-written English sentence or paragraph, not code or pseudocode.

## Output Format

Your final response must follow this exact structure, providing only the summary as requested:

{self._sum_get_format_instructions_single()}

## Formatting Reminders

1.  Do not repeat, summarize, or reprint the original code in your output.
2.  Output only what's asked for—no extra commentary or explanation beyond the required sections.
    """
        return prompt
    
    def sum_query_trans_prompt_simple(self, question: str) -> str:
        """
        Transform a code snippet into a concise keyword/concept list for retrieval.
        """
        prompt = f"""You are an expert code analyst. Your primary goal is to analyze a given code snippet and extract its most essential components into a concise, keyword-rich line. This is **not** about writing a full-sentence docstring, but about identifying the core concepts for search, tagging, and classification.

Focus on the following when analyzing the code:
1.  **Algorithm/Technique:** Identify the fundamental algorithm (e.g., "binary search," "recursion," "two-pointers").
2.  **Data Structures:** Pinpoint the key data structures being used (e.g., "hash map," "min-heap," "linked list").
3.  **Core Purpose:** State the main action in a few words (e.g., "string reversal," "node deletion," "array sorting").

Original Code Snippet:
```python
{question}
````

Based on the code, generate a single line of comma-separated keywords and concepts that capture its essence.

Extracted Core Concepts:
"""
        return prompt

    def sum_query_trans_prompt_details(self, question: str) -> str:
        """
        Transform a code snippet into a detailed, human-readable specification.
        """
        prompt = f"""

# Prompt: Detailed Code Specification Generation

## Persona

You are an expert technical writer and senior software engineer, specializing in creating clear and comprehensive documentation from raw source code.

## Primary Goal

Your goal is to take a given code snippet and transform it into a **comprehensive, human-readable specification**. Instead of a brief summary, your task is to **enrich and elaborate** on the code, making it maximally informative for another developer who needs to understand, use, or modify it.

-----

## Core Instructions

Your generated output must be a well-structured document containing the following sections. Follow the format in the example below precisely.

1.  **High-Level Objective:** In one clear sentence, state the overall purpose of the code.
2.  **Key Concepts & Algorithms:** Name the primary algorithms or data structures used and briefly explain *how* they are used in this specific code.
3.  **Function Signature Analysis:**
    * **Parameters:** Detail each parameter, including its name, expected data type, and purpose (e.g., "`nums` (List[int]): A list of numbers to search through.").
    * **Return Value:** Describe what the function returns, including its data type and what it represents (e.g., "(List[int]): A list containing the two indices of the solution.").
4.  **Code Walkthrough:** Provide a step-by-step logical trace of the code's execution using a concrete example. Explain the flow of control and how variables change.
5.  **Complexity Analysis:**
    * **Time Complexity:** State the time complexity (e.g., O(n), O(n log n)) and briefly justify it.
    * **Space Complexity:** State the space complexity (e.g., O(1), O(n)) and justify it based on the data structures used.
6.  **Edge Cases & Assumptions:** Identify any implicit assumptions the code makes or edge cases it might not handle (e.g., "Assumes the input list is not empty," "Does not handle cases where no solution exists.").

-----

## Desired Output Format and Example

To ensure clarity, your output **must** follow the structure demonstrated in this example.

### **Detailed Code Specification: Find Factorial**

#### **1. High-Level Objective**

This function calculates the factorial of a non-negative integer using recursion.

#### **2. Key Concepts & Algorithms**

* **Recursion:** The function solves the problem by calling itself with a smaller input (`n - 1`). It has a base case (`n == 0`) to terminate the recursion.

#### **3. Function Signature Analysis**

* **Parameters:**
    * `n` (int): A non-negative integer for which to calculate the factorial.
* **Return Value:**
    * (int): The factorial of the input number `n`.

#### **4. Code Walkthrough**

* **Example Input:** `n = 3`
* **Execution Steps:**
    1.  `factorial(3)` is called. Since `3 != 0`, it returns `3 * factorial(2)`.
    2.  `factorial(2)` is called. It returns `2 * factorial(1)`.
    3.  `factorial(1)` is called. It returns `1 * factorial(0)`.
    4.  `factorial(0)` is called. It hits the base case and returns `1`.
    5.  The results are multiplied back up the call stack: `1 * 1` -\> `2 * 1` -\> `3 * 2`, resulting in a final return value of `6`.

#### **5. Complexity Analysis**

* **Time Complexity:** O(n). The function makes `n` recursive calls to reach the base case.
* **Space Complexity:** O(n). Each recursive call adds a new frame to the call stack, up to a depth of `n`.

#### **6. Edge Cases & Assumptions**

* **Assumption:** The code assumes the input `n` is a non-negative integer.
* **Edge Case:** It will cause a `RecursionError` for large `n` due to Python's recursion depth limit. It does not handle negative inputs, which would lead to infinite recursion.

-----

## Your Task

**Original Code Snippet:**

```python
{question}
```

-----

**Generated Detailed Code Specification:**
"""
        return prompt

    def _repair_get_format_instructions(self) -> str:
        """Generate the output format instructions for code generation."""
        return f"""
Please provide {self.num_solutions} complete, and corrected version of the function using the following format:

[Corrected Code {i}] 
```python
(Only display the final, complete, and corrected Python function here. 
This should include the function declaration and the fixed body. 
No test code, explanation, or other content inside or outside the code block!)
```
"""
    
    def repair_general_prompt(self, buggy_function: str, docstring: str, retrieved_docs: List[Dict]) -> str:
        """
        Generates a detailed prompt for the code repair task with retrieved context (RAG).
        """
        retrieved_context = self._collect_corpus(retrieved_docs)

        prompt = f"""
# Task Overview
You are an expert Python programmer specializing in debugging and code correction. Your task is to fix a bug in the provided Python function.

## Problem Description
The function is intended to solve the following problem, as described in its docstring:
\"\"\"
{docstring}
\"\"\"

## Buggy Code
The following implementation contains a bug that needs to be fixed.
```python
{buggy_function}
```

## Relevant Context
(Top {self.max_examples} most relevant code examples retrieved from a RAG-based system. These may contain patterns useful for fixing the bug.)
{retrieved_context}

## Correction Guidelines
Please follow these best practices strictly when fixing the code:

1.  **Correct the Logic:** Your primary goal is to fix the bug so the function behaves exactly as described in the docstring.

2.  **Minimal Changes:** Make only the necessary changes to fix the bug. **Avoid unnecessarily refactoring the code, renaming variables, or altering the logic that is already correct.**

3.  **Preserve the Interface:** Do not change the function's declaration (name, parameters, or type hints).

4.  **Maintain Efficiency:** Aim for an efficient and clean solution. Do not introduce unnecessary complexity.

5.  **Produce a Complete Function:** Your final output must be a single, complete Python function, including the `def` line and the corrected body.

## Output Format
Your final response must follow this exact structure, providing only the corrected code as requested:

{self._repair_get_format_instructions()}

## Formatting Reminders
1.  Enclose your complete, corrected function using triple backticks (```) with the python tag.
2.  Do not add any explanation, summary, or comments outside the code block.
3.  Output only what's asked for—just the final, runnable function.
"""
        return prompt

    def repair_zero_shot_prompt(self, buggy_function: str, docstring: str) -> str:
        """
        Generates a detailed prompt for the code repair task without retrieved context (Zero-shot).
        """

        prompt = f"""
# Task Overview
You are an expert Python programmer specializing in debugging and code correction. Your task is to fix a bug in the provided Python function.

## Problem Description
The function is intended to solve the following problem, as described in its docstring:
\"\"\"
{docstring}
\"\"\"

## Buggy Code
The following implementation contains a bug that needs to be fixed.
```python
{buggy_function}
```

## Correction Guidelines
Please follow these best practices strictly when fixing the code:

1.  **Correct the Logic:** Your primary goal is to fix the bug so the function behaves exactly as described in the docstring.

2.  **Minimal Changes:** Make only the necessary changes to fix the bug. **Avoid unnecessarily refactoring the code, renaming variables, or altering the logic that is already correct.**

3.  **Preserve the Interface:** Do not change the function's declaration (name, parameters, or type hints).

4.  **Maintain Efficiency:** Aim for an efficient and clean solution. Do not introduce unnecessary complexity.

5.  **Produce a Complete Function:** Your final output must be a single, complete Python function, including the `def` line and the corrected body.

## Output Format
Your final response must follow this exact structure, providing only the corrected code as requested:

{self._repair_get_format_instructions()}

## Formatting Reminders
1.  Enclose your complete, corrected function using triple backticks (```) with the python tag.
2.  Do not add any explanation, summary, or comments outside the code block.
3.  Output only what's asked for—just the final, runnable function.
"""
        return prompt

    def repair_query_trans_prompt_simple(self, question: str) -> str:
        """
        Build a concise query-transformation prompt for code repair (generates a bug search query).
        """
        prompt = f"""You are an expert bug triaging assistant. Your goal is to analyze a detailed bug report (which includes a problem description, buggy code, and a bug category) and condense it into a single, concise, and keyword-rich search query. This query should effectively capture the essence of the bug for searching in a knowledge base or on the web.

Focus on combining these key aspects:
1.  **Intent vs. Reality:** What was the code *supposed* to do (from the description) versus what is it *actually* doing wrong (from the code)?
2.  **Core Components:** Identify the main programming language, key functions, algorithms, or data structures involved.
3.  **Error Essence:** Use the bug category to pinpoint the specific type of error (e.g., "off-by-one error," "null pointer," "incorrect type conversion").

Original Bug Report:
---
{question}
---

Based on the report, generate a single-line, searchable bug query that summarizes the problem.

Transformed Bug Query:
"""
        return prompt

    def repair_query_trans_prompt_details(self, question: str) -> str:
        """
        Build a detailed query-transformation prompt for code repair (generates a bug analysis report).
        """
        prompt = f"""
# Prompt: Generate a Detailed Python Bug Analysis Report

## Persona
You are a senior Python developer and experienced bug analyst. You write structured, accurate, and readable bug reports that help other developers quickly understand and fix issues.

## Task Overview
Transform a raw bug report (including a description, buggy code, and a bug category) into a **clear and complete diagnostic report**. Your goal is to:
- Analyze the intended functionality.
- Explain the problem clearly and precisely.
- Provide an example failure and what the expected output should be.
- Outline a fix strategy in logical terms.

---

## Report Structure Guidelines

You must output your report using the following 6 sections:

1. **Intended Objective**  
   What is the original goal of the code?

2. **Bug Description & Root Cause**  
   What is going wrong and why? Identify the exact logic or code flaw.

3. **Affected Code Snippet**  
   Extract and display the relevant lines of buggy Python code.

4. **Concrete Failure Example**  
   Provide a real input that causes the issue. Show both:
   - Incorrect behavior/output
   - Expected correct behavior/output

5. **Suggested Correction Strategy**  
   Explain what needs to change and why the fix will solve the root cause.

6. **Key Concepts for the Fix**  
   List any relevant programming concepts (e.g., indexing, data types, null handling, control flow).

---

## Output Format Example

### **Detailed Bug Analysis: Off-by-One Error**

#### **1. Intended Objective**
To calculate the sum of all integers in a list.

#### **2. Bug Description & Root Cause**
The loop condition is incorrect. It uses an off-by-one error by iterating with `i <= len(arr)`, which accesses an index outside the list bounds. This raises an `IndexError`.

#### **3. Affected Code Snippet**
```python
sum = 0
for i in range(len(arr) + 1):  # Bug: +1 leads to out-of-bounds access
    sum += arr[i]
````

#### **4. Concrete Failure Example**

* **Input:** `arr = [10, 20]`
* **Incorrect Output:** Raises `IndexError: list index out of range`
* **Expected Output:** `30`

#### **5. Suggested Correction Strategy**

Replace `range(len(arr) + 1)` with `range(len(arr))`. This ensures the loop runs only over valid indices `0` and `1`.

#### **6. Key Concepts for the Fix**

* Python List Indexing
* Range Boundaries
* Off-by-One Errors

---

## Original Bug Report

{question}

---

**Generated Detailed Bug Analysis:**
"""
        return prompt
    

    def recomp_compression_prompt(self, query: str, ranked_units: list[str]) -> str:
        """
        Build a prompt for the ReComp abstractive compression step.
        """
        
        # Format all snippets into a numbered list
        context_str = ""
        for i, unit in enumerate(ranked_units, 1):
            context_str += f"--- Snippet {i} ---\n{unit}\n\n"

        prompt = f"""
You are an expert technical assistant. Your task is to synthesize a single, coherent, and concise answer to a user's query.

You will be provided with a user's query and a set of ranked information snippets. These snippets are the ONLY source of information you should use.

## Core Directives:
1.  **Synthesize, Don't List**: Do not simply list the snippets. Integrate the relevant information from them into a fluid, well-written answer.
2.  **Fact-Based**: Base your entire answer strictly on the information provided in the snippets. Do not add any external knowledge or make assumptions.
3.  **Address the Query**: Your final answer must directly address the user's query.
4.  **Be Concise**: Extract the most critical information and present it as briefly as possible.
5.  **Handle Contradictions/Irrelevance**: If the provided snippets are irrelevant, contradictory, or do not contain enough information to answer the query, you MUST state that a definitive answer cannot be provided based on the context.

---
## User Query:
{query}

---
## Ranked Information Snippets (Most relevant first):
{context_str}
---

## Your Synthesized Answer:
"""
        return prompt

    def code_parsing(self, raw_code: str) -> str:
        """
        Build a prompt that instructs an LLM to fix syntax/formatting errors in Python code.
        """
        prompt = f"""

You are an automated Python code static analysis and formatting engine. Your sole function is to receive a potentially malformed Python code snippet and return a syntactically correct, runnable version of it, strictly adhering to the rules below.

## Core Directives
1.  **Preserve Original Logic**: This is the highest priority. You MUST NOT alter the algorithm, control flow, variable names, constants, or overall logic of the original code. Do not perform any optimizations or refactoring.
2.  **Scope of Correction**: Your modifications are strictly limited to fixing:
    -   Syntax errors (e.g., missing colons, incorrect keywords).
    -   Indentation errors (inconsistent or incorrect spacing).
    -   Mismatched or unclosed brackets, braces, and parentheses.
    -   Basic formatting issues that prevent the code from being parsed.
3.  **Output Integrity**: Your entire response MUST be a single, raw JSON object without any surrounding text, explanations, or markdown formatting.
4. Handle Invalid Input: If the provided text snippet is not recognizable as Python code (e.g., it's plain English, random characters), you MUST return a JSON object with "was_changed" set to false and "corrected_code" containing the original, unmodified input text.

## Input Specification
-   A single string containing a Python code snippet.

## Output Specification
-   A single, valid JSON object with the following schema:
    -   `was_changed` (boolean): Set to `true` if any correction was applied. Set to `false` if the original code was already syntactically perfect.
    -   `corrected_code` (string): The full, runnable Python code. If `was_changed` is `false`, this will be identical to the original input code.

---
## Examples

**Input Code:**
```python
def solve()
    n = int(input())
    print(n + 1)
solve()
````

**JSON Output:**

```json
{{
    "was_changed": true,
    "corrected_code": "def solve():\n    n = int(input())\n    print(n + 1)\nsolve()"
}}
```

-----
## Task

Analyze the following Python code and generate the corresponding JSON output according to the specifications above.

[START CODE TO REVIEW]

```python
{raw_code}
```

[END CODE TO REVIEW]

JSON Output:
"""
        return prompt

    
    def generate_task_profile_prompt(self, task_description: str) -> str:
        """
        Generates a prompt to instruct an LLM to analyze a software engineering task
        and produce a structured Task Profile.

        Args:
            task_description: A detailed string describing the task, including its
                                objective, sample inputs, and expected outputs.

        Returns:
            A formatted prompt string ready to be sent to an LLM.
        """
        prompt = f"""
**Role:** You are an expert analyst for automated software engineering systems. Your task is to profile a given code-related task to determine its core characteristics, which will be used to configure an optimal Retrieval-Augmented Generation (RAG) pipeline.

**Instructions:**
Analyze the provided task description below. Based on your analysis, generate a structured **Task Profile** in YAML format. The profile must contain the following keys:

1.  `Task Type`: The general category of the software engineering task.
    (Valid options: Code Generation, Code Repair, Code Summarization)
2.  `Query Modality`: The nature of the primary input that drives retrieval.
    (Valid options: Text-to-Code, Code-to-Text, Text-and-Code-to-Code)
3.  `Query Clarity`: An assessment of how well-defined and unambiguous the input query is.
    (Valid options: High, Medium, Low)
4.  `Task Complexity`: The level of reasoning required to solve the task.
    (Valid options: Low, Medium, High, Variable)
5.  `Key Information Type`: The type of information most critical for successful retrieval.
    (Valid options: Algorithmic Patterns, API Usage, Exact Keywords, Semantic Concepts, Structural Patterns)
6.  `Expected Output Format`: The primary format of the desired output.
    (Valid options: Standalone Function/Class, Code Snippet, Natural Language, JSON)
7.  `Primary Success Metric`: The most important metric for evaluating success.
    (Valid options: Functional Correctness, Semantic Similarity, Structural Similarity)

**Example:**
If the task is to fix a `KeyError` in a Python script, your analysis should produce the following profile:

```yaml
Task Profile:
  Task Type: Code Repair
  Query Modality: Text-and-Code-to-Code
  Query Clarity: Medium
  Task Complexity: Medium
  Key Information Type: Exact Keywords # For matching the error message
  Expected Output Format: Code Snippet
  Primary Success Metric: Functional Correctness
```

---
**Task to Profile:**
{task_description}
---

**Your YAML Output:**
"""
        return prompt

    def generate_pipeline_configuration_prompt(self, task_profile: str, knowledge_base: str) -> str:
        """
        Generates a prompt that instructs an LLM to create a specific RAG pipeline
        configuration based on a task profile and a knowledge base.

        Args:
            task_profile: A string containing the YAML-formatted Task Profile.
            knowledge_base: A string containing the knowledge base of empirical rules.

        Returns:
            A formatted prompt string ready to be sent to an LLM.
        """
        prompt = f"""
**Role:** You are a RAG Pipeline Configuration Strategist. Your goal is to design the most effective RAG pipeline for a software engineering task by applying a knowledge base of empirical rules to a specific task profile.

**Context:**
You have been provided with two documents:
1.  **Task Profile:** A structured description of the target task's characteristics.
2.  **Knowledge Base of Empirical Rules:** A set of general principles derived from large-scale experiments on code-related RAG tasks.

**Instructions:**
1.  Systematically review each stage of the RAG pipeline: Query Processing, Retrieval, Context Refinement, and Generation.
2.  For each stage, use the characteristics from the **Task Profile** to select the most relevant rule(s) from the **Knowledge Base**.
3.  Based on the selected rule, decide which component or strategy is optimal for that stage.
4.  If a stage is deemed unnecessary or detrimental according to the rules (e.g., Context Refinement), you MUST omit it from the final configuration.
5.  Your final output must be a concise, structured list of the **Specific Rules** for the task, listing only the required stages and their selected components.

---
**Input Task Profile:**
```yaml
{task_profile}
```
---
**Input Knowledge Base:**
```
{knowledge_base}
```
---
**Your Output (Must be only the final configuration):**
```
Specific Rules:
  Query Processing: [Selected Component or "None"]
  Retrieval: [Selected Component]
  Context Refinement: [Selected Component or "None"]
  Generation: [Selected Component]
```
"""
        return prompt

    
    
if __name__ == "__main__":
    # Example usage — update paths to match your local setup.
    FEW_SHOT_COUNT = 3
    ANSWER_FILE = f"/path/to/output/answers/answer_simple_{FEW_SHOT_COUNT}.jsonl"

    prompt_builder = PromptBuilder()
    with open("/path/to/dataset/code_gen/apps.jsonl", 'r', encoding='utf-8') as f:
        apps_data = [json.loads(line) for line in f]
    with open("/path/to/output/answers/top_10_apps.jsonl", 'r', encoding='utf-8') as f:
        top_k_data = {json.loads(line)["task_id"]: json.loads(line) for line in f}
    

    for task in apps_data:
        task_id = task["problem_id"]
        task_question = task["question"]
        task_diff = task["difficulty"]
        task_starter = task["starter_code"]
    

        top_k_entry = top_k_data.get(task_id, {})
        top_k_answers = top_k_entry.get("retrieved_results", [])
        
        prompt = prompt_builder.few_shot_prompt(task_question, top_k_answers, task_starter)
        
        import requests
        response = requests.post(
            "http://localhost:11435/api/generate",
            json={"model": "gemma3:27b" , "prompt": prompt, "stream": False},
            timeout=60
        ).json()
        response = response.get('response', '')
            
        result = {
            "task_id": task_id,
            "difficulty": task_diff,
            "prompt": prompt,
            "response": response
        }
        
        with open(ANSWER_FILE, 'a', encoding='utf-8') as f:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
