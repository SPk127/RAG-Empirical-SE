### 

#### Dataset: APPS
| K value | Python API | StackOverflow | GitHub | LeetCode |
| :--- | :--- | :--- | :--- | :--- |
| **K=1** | 1.13% | 3.22% | 80.93% | 14.72% |
| **K=3** | 1.41% | 2.81% | 84.27% | 11.50% |
| **K=5** | 1.51% | 2.72% | 85.69% | 10.07% |

#### Dataset: CodeXGLUE
| K value | Python API | StackOverflow | GitHub | LeetCode |
| :--- | :--- | :--- | :--- | :--- |
| **K=1** | 28.50% | 23.20% | 48.05% | 0.25% |
| **K=3** | 31.85% | 24.00% | 43.77% | 0.38% |
| **K=5** | 32.75% | 23.76% | 42.80% | 0.69% |

#### Dataset: CodeXGLUE_OBF
| K value | Python API | StackOverflow | GitHub | LeetCode |
| :--- | :--- | :--- | :--- | :--- |
| **K=1** | 12.40% | 32.03% | 53.38% | 2.20% |
| **K=3** | 14.47% | 29.15% | 53.51% | 2.88% |
| **K=5** | 15.68% | 27.82% | 53.36% | 3.14% |

#### Dataset: DebugBench
| K value | Python API | StackOverflow | GitHub | LeetCode |
| :--- | :--- | :--- | :--- | :--- |
| **K=1** | 1.14% | 1.61% | 9.13% | 88.11% |
| **K=3** | 1.34% | 2.69% | 15.34% | 80.63% |
| **K=5** | 1.36% | 3.11% | 18.39% | 77.14% |

---

###  (Query Transformation)  Token 
| Transformation Type | APPS | CodeXGLUE | CodeXGLUE_OBF | DebugBench |
| :--- | :--- | :--- | :--- | :--- |
| **Simple** | 118 | 39 | 31 | 154 |
| **Detailed/CoT** | 1019 | 1113 | 1067 | 749 |

---

### Generator Average Token Consumption (Input / Output)
**Note**: Format is `avg input tokens / avg output tokens`.

| Context | APPS | CodeXGLUE | CodeXGLUE_OBF | DebugBench |
| :--- | :--- | :--- | :--- | :--- |
| **K=0** | 740 / 266 | 1760 / 111 | 892 / 106 | 845 / 234 |
| **K=1** | 1500 / 216 | 3122 / 109 | 2150 / 106 | 1409 / 182 |
| **K=3** | 2926 / 217 | 5781 / 109 | 4811 / 107 | 2518 / 187 |
| **K=5** | 4363 / 213 | 8111 / 118 | 7087 / 106 | 3659 / 189 |