### accuracy

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0.9795 |                       0.0615 |               1      |
| statistical |                          0      |                       0.9872 |               0.9997 |

### precision

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0.8889 |                       0.0623 |                    1 |
| statistical |                          0      |                       0.8529 |                    1 |

### recall

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0.8276 |                       0.8276 |               1      |
| statistical |                          0      |                       1      |               0.9966 |

### f1

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0.8571 |                       0.1159 |               1      |
| statistical |                          0      |                       0.9206 |               0.9982 |

### correction_acc

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0.5862 |                       0      |               0.9103 |
| statistical |                          0      |                       0.7586 |               0.9104 |

### mae_min

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                           69.97 |                      1440    |                8.485 |
| statistical |                          nan    |                        18.12 |                8.566 |

### hallucination

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0.6296 |                       1      |                    0 |
| statistical |                          1      |                       0.1471 |                    0 |

## First try only (before the retry)

### accuracy (first try)

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0.9795 |                       0.0615 |               1      |
| statistical |                          0      |                       0      |               0.9997 |

### precision (first try)

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0.8889 |                       0.0623 |                    1 |
| statistical |                          0      |                       0      |                    1 |

### recall (first try)

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0.8276 |                       0.8276 |               1      |
| statistical |                          0      |                       0      |               0.9966 |

### f1 (first try)

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0.8571 |                       0.1159 |               1      |
| statistical |                          0      |                       0      |               0.9982 |

### correction_acc (first try)

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0.5862 |                            0 |               0.9103 |
| statistical |                          0      |                            0 |               0.9104 |

### mae_min (first try)

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                           69.97 |                         1440 |                8.485 |
| statistical |                          nan    |                          nan |                8.566 |

### hallucination (first try)

| approach    |   Model A (openai/gpt-oss-120b) |   Model B (gemini-2.5-flash) |   reference (no LLM) |
|:------------|--------------------------------:|-----------------------------:|---------------------:|
| ml          |                          0.6296 |                            1 |                    0 |
| statistical |                          1      |                            1 |                    0 |

