# Complete Technical Walkthrough

This Markdown file is intentionally self-contained. It includes a detailed explanation of `Section 9\testingllmsadvanced.ipynb`, followed by a full export of every notebook cell and stored output in the exact order they appear.

## High-Level Purpose

Theme: LLM evaluation with Hugging Face Evaluate.

This notebook demonstrates Hugging Face Evaluate metrics for model-output scoring. It computes accuracy, exact match, F1, precision, and recall, then applies those metrics to predictions from a Transformers sentiment pipeline.

## Architecture And Workflow

`	ext
References + predictions -> evaluate.load(metric) -> metric.compute(...) -> scalar report; Transformers pipeline outputs -> label normalization -> Evaluate metrics
`

The workflow is teaching-oriented: each section introduces a concept, executes a small example, and stores the notebook output so the result can be inspected later without rerunning the notebook.

## Notebook Structure

- Total cells: $cellCount
- Markdown cells: $markdownCount
- Code cells: $codeCount
- Kernel display name: $kernel
- Python version recorded in notebook metadata: $pyver

## Imported Dependencies In This Notebook

- `from transformers import pipeline`
- `import evaluate`

## Local Evaluation Artifacts

No local `.deepeval` artifact folder was found beside this notebook.

## Cell-By-Cell Inventory

| Cell | Type | Execution | Outputs | What It Does |
|---:|---|---:|---:|---|
| 0 | markdown |  | 0 | Markdown narrative/section marker: ### Testing LLMs using Hugging Face Evaluate. |
| 1 | markdown |  | 0 | Markdown narrative/section marker: #### Accuracy |
| 2 | code | 1 | 3 | Code cell. See full source and stored outputs below. Preview: import evaluate  accuracy = evaluate.load("accuracy")  references = [1,0,1,1] predications = [0,1,1,1]  results = accuracy.compute(references=references, predictions=predications) ... |
| 3 | code | 2 | 1 | Code cell. See full source and stored outputs below. Preview: import evaluate  accuracy = evaluate.load("accuracy")  references = [1,0,1,1] predications = [1,0,0,0]  results = accuracy.compute(references=references, predictions=predications) ... |
| 4 | markdown |  | 0 | Markdown narrative/section marker: ### Precision (Exact Match) |
| 5 | code | 3 | 3 | Code cell. See full source and stored outputs below. Preview: import evaluate  exact_match = evaluate.load("exact_match")  references = ["Execute", "Automation"] predications = ["Execute", "Automations"]  results = exact_match.compute(referen... |
| 6 | code | 4 | 1 | Code cell. See full source and stored outputs below. Preview: import evaluate  exact_match = evaluate.load("exact_match")  references = ["Execute", "Automation"] predications = ["Execute", "Automation"]  results = exact_match.compute(referenc... |
| 7 | markdown |  | 0 | Markdown narrative/section marker: #### F1-Score |
| 8 | code | 5 | 3 | Code cell. See full source and stored outputs below. Preview: import evaluate  f1 = evaluate.load("f1")  #True label/Ground truth/reference references = [1,0,1,1,0,1,0,1,1]  # Or ground Truth predications = [1,0,1,1,1,1,1,0,1]  results = f1.c... |
| 9 | markdown |  | 0 | Markdown narrative/section marker: ### Using Hugging Face Evaluate Method to Evalute a LLM using Pipeline function ðŸ¤–âš™ï¸ |
| 10 | code | 8 | 1 | Code cell. See full source and stored outputs below. Preview: from transformers import pipeline import evaluate  sentiment_pipeline = pipeline("sentiment-analysis")  accuracy = evaluate.load("accuracy")  datasets = [     {"text": "I love lear... |
| 11 | code | 9 | 1 | Code cell. See full source and stored outputs below. Preview: predictions |
| 12 | code | 10 | 1 | Code cell. See full source and stored outputs below. Preview: prediction_labels = [1 if pred["label"] == "POSITIVE" else 0 for pred in predications] true_labels = [dataset['label'] for dataset in datasets]  prediction_labels, true_labels  |
| 13 | code | 11 | 1 | Code cell. See full source and stored outputs below. Preview: results = accuracy.compute(predictions=prediction_labels, references=true_labels)  print(f"Accuracy: {results['accuracy']:.2%}")  |
| 14 | markdown |  | 0 | Markdown narrative/section marker: #### Precision, Recall, F1 |
| 15 | code | 12 | 2 | Code cell. See full source and stored outputs below. Preview: precision = evaluate.load("precision") recall = evaluate.load("recall") f1 = evaluate.load("f1")  accuracy_score = accuracy.compute(predictions=prediction_labels, references=true_l... |

## Important Implementation Notes

The exact source code, markdown text, warnings, displayed objects, tracebacks, and stored outputs are preserved in the full export below. The inventory above is a guide; the export below is the audit trail.

If a cell uses live services such as Ollama, DuckDuckGo, LangChain Hub, Hugging Face model downloads, RAGAS evaluator calls, or DeepEval/Confident AI, rerunning it can produce different results from the stored output. Live web search and model generation are especially non-deterministic.

Where metrics are used, remember that each metric only measures its own target. A tool-correctness score can pass even when the final answer is weak. A relevancy score can pass even when exact answer completeness is not verified. A RAG metric can fail because retrieved context is noisy even if some useful evidence is present.

## Improvement Opportunities

Use deterministic model settings for reproducible tests, capture all required outputs in structured test cases, prefer stable/mocked external tools for tests, and keep metric choice aligned with the behavior being evaluated. For RAG notebooks, clean source documents before chunking and make retriever settings explicit. For agent notebooks, capture every intermediate tool call instead of only the first one.

## Full Notebook Export

# testingllmsadvanced.ipynb - Full Notebook Export

Source notebook: `Section 9/testingllmsadvanced.ipynb`

## Cell 0 - markdown

### Testing LLMs using Hugging Face Evaluate.

## Cell 1 - markdown

#### Accuracy

## Cell 2 - code

```python
import evaluate

accuracy = evaluate.load("accuracy")

references = [1,0,1,1]
predications = [0,1,1,1]

results = accuracy.compute(references=references, predictions=predications)

print(results)
```

### Outputs

Output type: stream

Name: stderr

```text
c:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\tqdm\auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
  from .autonotebook import tqdm as notebook_tqdm
Downloading builder script: 4.20kB [00:00, 256kB/s]
```

Output type: stream

Name: stdout

```text
{'accuracy': 0.5}
```

Output type: stream

Name: stderr

```text

```

## Cell 3 - code

```python
import evaluate

accuracy = evaluate.load("accuracy")

references = [1,0,1,1]
predications = [1,0,0,0]

results = accuracy.compute(references=references, predictions=predications)

print(f"Accuracy: {results['accuracy']:.2%}")
```

### Outputs

Output type: stream

Name: stdout

```text
Accuracy: 50.00%
```

## Cell 4 - markdown

### Precision (Exact Match)

## Cell 5 - code

```python
import evaluate

exact_match = evaluate.load("exact_match")

references = ["Execute", "Automation"]
predications = ["Execute", "Automations"]

results = exact_match.compute(references=references, predictions=predications)

print(f"Exact Match: {results['exact_match']:.2%}")
```

### Outputs

Output type: stream

Name: stderr

```text
Downloading builder script: 5.67kB [00:00, 9.44MB/s]
```

Output type: stream

Name: stdout

```text
Exact Match: 50.00%
```

Output type: stream

Name: stderr

```text

```

## Cell 6 - code

```python
import evaluate

exact_match = evaluate.load("exact_match")

references = ["Execute", "Automation"]
predications = ["Execute", "Automation"]

results = exact_match.compute(references=references, predictions=predications)

print(f"Exact Match: {results['exact_match']:.2%}")
```

### Outputs

Output type: stream

Name: stdout

```text
Exact Match: 100.00%
```

## Cell 7 - markdown

#### F1-Score

## Cell 8 - code

```python
import evaluate

f1 = evaluate.load("f1")

#True label/Ground truth/reference
references = [1,0,1,1,0,1,0,1,1]  # Or ground Truth
predications = [1,0,1,1,1,1,1,0,1]

results = f1.compute(references=references, predictions=predications, average="binary")

print(f"F1-Score: {results['f1']:.2%}")
```

### Outputs

Output type: stream

Name: stderr

```text
Downloading builder script: 6.79kB [00:00, 6.62MB/s]
```

Output type: stream

Name: stdout

```text
F1-Score: 76.92%
```

Output type: stream

Name: stderr

```text

```

## Cell 9 - markdown

### Using Hugging Face Evaluate Method to Evalute a LLM using Pipeline function ðŸ¤–âš™ï¸

## Cell 10 - code

```python
from transformers import pipeline
import evaluate

sentiment_pipeline = pipeline("sentiment-analysis")

accuracy = evaluate.load("accuracy")

datasets = [
    {"text": "I love learning ML and AI in Testing", "label": 0},
    {"text": "I hate working with a machine which has got no GPU for my AI training", "label": 0},
    {"text": "I like driving fast cars", "label": 1}
]

predictions = sentiment_pipeline([data["text"] for data in datasets])
```

### Outputs

Output type: stream

Name: stderr

```text
[transformers] No model was supplied, defaulted to distilbert/distilbert-base-uncased-finetuned-sst-2-english and revision 714eb0f.
Using a pipeline without specifying a model name and revision in production is not recommended.
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Loading weights: 100%|â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ| 104/104 [00:00<00:00, 8581.36it/s]
```

## Cell 11 - code

```python
predictions
```

### Outputs

Output type: execute_result

```text
[{'label': 'POSITIVE', 'score': 0.9988466501235962},
 {'label': 'NEGATIVE', 'score': 0.9995275735855103},
 {'label': 'POSITIVE', 'score': 0.9991025924682617}]
```

## Cell 12 - code

```python
prediction_labels = [1 if pred["label"] == "POSITIVE" else 0 for pred in predications]
true_labels = [dataset['label'] for dataset in datasets]

prediction_labels, true_labels
```

### Outputs

Output type: execute_result

```text
([1, 0, 1], [0, 0, 1])
```

## Cell 13 - code

```python
results = accuracy.compute(predictions=prediction_labels, references=true_labels)

print(f"Accuracy: {results['accuracy']:.2%}")
```

### Outputs

Output type: stream

Name: stdout

```text
Accuracy: 66.67%
```

## Cell 14 - markdown

#### Precision, Recall, F1

## Cell 15 - code

```python
precision = evaluate.load("precision")
recall = evaluate.load("recall")
f1 = evaluate.load("f1")

accuracy_score = accuracy.compute(predictions=prediction_labels, references=true_labels)
precision_score = precision.compute(predictions=prediction_labels, references=true_labels)
recall_score = recall.compute(predictions=prediction_labels, references=true_labels)
f1_score = f1.compute(predictions=prediction_labels, references=true_labels)


print(f"Accuracy: {accuracy_score['accuracy']:.4f}")
print(f"Precision: {precision_score['precision']:.4f}")
print(f"Recall: {recall_score['recall']:.4f}")
print(f"F1 Score: {f1_score['f1']:.4f}")
```

### Outputs

Output type: stream

Name: stderr

```text
Downloading builder script: 7.56kB [00:00, 6.84MB/s]
Downloading builder script: 7.38kB [00:00, 7.36MB/s]
```

Output type: stream

Name: stdout

```text
Accuracy: 0.6667
Precision: 0.5000
Recall: 1.0000
F1 Score: 0.6667
```

