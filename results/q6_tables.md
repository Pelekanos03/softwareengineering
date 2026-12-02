### accuracy

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0      |                       0.9795 |               1      |
| statistical |                          0.9872 |                       0      |               0.9997 |

### precision

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0      |                       0.7838 |                    1 |
| statistical |                          0.8529 |                       0      |                    1 |

### recall

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                               0 |                            1 |               1      |
| statistical |                               1 |                            0 |               0.9966 |

### f1

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0      |                       0.8788 |               1      |
| statistical |                          0.9206 |                       0      |               0.9982 |

### correction_acc

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0      |                       0.4138 |               0.9103 |
| statistical |                          0.7586 |                       0      |               0.9104 |

### mae_min

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          nan    |                        64.66 |                8.485 |
| statistical |                           18.66 |                       nan    |                8.566 |

### hallucination

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          1      |                       0.5946 |                    0 |
| statistical |                          0.1471 |                       1      |                    0 |

## First try only (before the retry)

### accuracy (first try)

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0      |                            0 |               1      |
| statistical |                          0.9872 |                            0 |               0.9997 |

### precision (first try)

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0      |                            0 |                    1 |
| statistical |                          0.8529 |                            0 |                    1 |

### recall (first try)

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                               0 |                            0 |               1      |
| statistical |                               1 |                            0 |               0.9966 |

### f1 (first try)

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0      |                            0 |               1      |
| statistical |                          0.9206 |                            0 |               0.9982 |

### correction_acc (first try)

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0      |                            0 |               0.9103 |
| statistical |                          0.7586 |                            0 |               0.9104 |

### mae_min (first try)

| approach    |   Model A (openai/gpt-oss-120b) |   reference (no LLM) |
|:------------|--------------------------------:|---------------------:|
| ml          |                          nan    |                8.485 |
| statistical |                           18.66 |                8.566 |

### hallucination (first try)

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          1      |                            1 |                    0 |
| statistical |                          0.1471 |                            1 |                    0 |

