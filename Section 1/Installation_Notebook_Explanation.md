# Installation.ipynb Detailed Explanation

This document explains what was done in `Section 1/Installation.ipynb`, why each part exists, and what the core idea behind the code is.

I checked:

- `Section 1/Installation.ipynb`
- notebook saved outputs
- `.deepeval` logs
- `venv1`
- `requirements.txt`

## Important First Point

Even though the notebook is named `Installation.ipynb`, it does not actually install packages inside notebook cells.

The notebook is mainly a DeepEval setup and first evaluation walkthrough. It shows how to configure Azure OpenAI, create DeepEval test cases, evaluate them with metrics, sync results to Confident AI, work with datasets, and use a local Ollama model as an evaluation judge.

The actual Python environment already exists as `venv1`.

Notebook kernel:

```text
display_name = venv1
language = python
python version = 3.12.4
```

Virtual environment details from `venv1/pyvenv.cfg`:

```text
home = C:\Program Files\Python312
include-system-site-packages = false
version = 3.12.4
executable = C:\Program Files\Python312\python.exe
command = C:\Program Files\Python312\python.exe -m venv C:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1
```

So the notebook was run using a dedicated virtual environment named `venv1`.

## Security Note

The notebook output printed sensitive values such as:

- `CONFIDENT_API_KEY`
- Azure OpenAI endpoint

If this notebook is shared publicly or with anyone outside the project, those keys should be rotated. Secrets should not be printed in notebooks unless it is only for local debugging and the file stays private.

## Big Picture

The notebook does five major things:

1. Loads Azure OpenAI and Confident AI credentials from `.env`.
2. Creates DeepEval test cases using `LLMTestCase`.
3. Evaluates those test cases using metrics like `AnswerRelevancyMetric` and `ContextualPrecisionMetric`.
4. Demonstrates dataset workflows using `Golden`, `EvaluationDataset`, Confident AI push, and Confident AI pull.
5. Shows how to use a local Ollama model as the LLM judge instead of Azure OpenAI.

## Main Dependencies Used

The `requirements.txt` file contains many dependencies because later sections in the project appear to cover LangChain, RAGAS, Chroma, TensorFlow, Torch, Transformers, datasets, and other topics.

For this specific notebook, the most relevant dependencies are:

### `deepeval`

This is the core evaluation framework.

Used for:

- `LLMTestCase`
- `AnswerRelevancyMetric`
- `ContextualPrecisionMetric`
- `evaluate`
- `EvaluationDataset`
- `Golden`
- `AzureOpenAIModel`
- `OllamaModel`
- Confident AI syncing

This is the central package behind nearly everything in the notebook.

### `python-dotenv`

Used through:

```python
from dotenv import load_dotenv
load_dotenv(override=True)
```

Purpose:

- Loads secrets and configuration values from the `.env` file.
- Keeps API keys and endpoints outside the notebook code.
- Makes the notebook configurable without hardcoding credentials.

### `openai`

Used indirectly by DeepEval/Azure OpenAI integration.

Purpose:

- Allows communication with Azure OpenAI/OpenAI APIs.
- Required when using Azure OpenAI as the evaluation model.

### `ollama`

Used when evaluating with a local model through:

```python
from deepeval.models import OllamaModel
```

Purpose:

- Lets DeepEval use locally served Ollama models as the judge.
- Avoids cloud API cost for evaluations.
- Useful when testing locally or offline, assuming Ollama is running.

### `rich`

Used internally by DeepEval to print rich console outputs.

In notebook outputs, there was this warning:

```text
install "ipywidgets" for Jupyter support
```

This means DeepEval/Rich can still run, but the visual experience inside Jupyter would improve if `ipywidgets` is installed.

### Jupyter/IPython Dependencies

Relevant packages include:

- `ipykernel`
- `ipython`
- `jupyter_client`
- `jupyter_core`

Purpose:

- Allow the notebook to run inside the `venv1` Python kernel.

## Cell Wise Explanation

## Cells 1-3: Setup And Introduction

### Cell 1

This cell imports required modules and configures Azure OpenAI as the evaluation model.

Main code:

```python
import os
from dotenv import load_dotenv
from deepeval.models import AzureOpenAIModel

load_dotenv(override=True)

azure_model = AzureOpenAIModel(
    deployment_name=os.getenv("AZURE_DEPLOYMENT_NAME"),
    model=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME"),
    api_version=os.getenv("OPENAI_API_VERSION"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY")
)
```

What it does:

- Imports `os` to read environment variables.
- Imports `load_dotenv` to load `.env`.
- Imports `AzureOpenAIModel` from DeepEval.
- Loads environment variables from `.env`.
- Creates an Azure OpenAI model wrapper called `azure_model`.

Why it is needed:

DeepEval metrics often need an LLM to judge the output. For example, Answer Relevancy asks an LLM judge whether an answer is relevant to the user question. This cell tells DeepEval to use your Azure OpenAI deployment for that judging.

Environment variables used:

```text
AZURE_DEPLOYMENT_NAME
AZURE_OPENAI_CHAT_DEPLOYMENT_NAME
OPENAI_API_VERSION
AZURE_OPENAI_ENDPOINT
AZURE_OPENAI_API_KEY
CONFIDENT_API_KEY
```

The cell also prints:

- Azure endpoint
- working directory
- Confident AI key
- Azure endpoint again

Purpose of prints:

- Confirm that `.env` loaded successfully.
- Confirm the notebook is running from the expected directory.
- Confirm DeepEval can connect to Confident AI.

Crux:

This cell prepares the LLM judge. Without this, Azure-based DeepEval metrics may not know which model and endpoint to use.

### Cell 2

Markdown heading:

```markdown
### Writing simple deepeval test
```

Purpose:

Introduces the first DeepEval test example.

### Cell 3

Markdown heading:

```markdown
### Answer Relevancy metrics - Standalone
```

Purpose:

Introduces the standalone use of the Answer Relevancy metric.

Standalone here means the metric is measured directly using `.measure()` instead of using the full `evaluate()` runner.

## Cells 4-6: First Standalone Metrics

### Cell 4

This cell creates a single DeepEval test case and measures Answer Relevancy.

Main imports:

```python
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric
```

Objects created:

```python
answer_relevancy_metric = AnswerRelevancyMetric(model=azure_model)
```

This creates an Answer Relevancy metric using Azure OpenAI as the judge.

Test case:

```python
test_case = LLMTestCase(
  input="Who is the current president of the United States of America?",
  actual_output="Joe Biden",
  retrieval_context=["Joe Biden serves as the current president of America."]
)
```

Meaning of fields:

- `input`: The user question.
- `actual_output`: The answer produced by the LLM app or system being tested.
- `retrieval_context`: The supporting context retrieved by a RAG system or provided as background.

Metric execution:

```python
answer_relevancy_metric.measure(test_case)
print(answer_relevancy_metric.score)
```

Output:

```text
1.0
```

Interpretation:

The judge decided the answer was fully relevant to the input question.

The notebook also showed a warning:

```text
install "ipywidgets" for Jupyter support
```

This is not a failure. It only means the rich output display inside Jupyter can be improved with `ipywidgets`.

Crux:

This is the simplest DeepEval pattern:

```python
create test case -> create metric -> measure metric -> inspect score
```

### Cell 5

Markdown heading:

```markdown
### Test using Contextual Precision Metrics - Standalone (Regression Testing)
```

Purpose:

Introduces another metric: Contextual Precision.

This is more relevant to RAG systems because it evaluates the usefulness/ranking of retrieved context.

### Cell 6

This cell evaluates Contextual Precision.

Imports:

```python
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualPrecisionMetric
from deepeval.evaluate import evaluate
```

Metric:

```python
contextual_precision_metrics = ContextualPrecisionMetric()
```

Unlike earlier, this does not explicitly pass `model=azure_model`.

However, the output showed:

```text
using gpt-4o-mini (Azure)
```

So DeepEval still used Azure as the evaluation model, probably because Azure was configured through the current environment/session.

Test case:

```python
test_case = LLMTestCase(
    input="Who is the current president of USA in 2024",
    actual_output="Donald Trump",
    retrieval_context=["Donald Trump serves as the current president of America."],
    expected_output="Donald Trump is the current president of America."
)
```

Fields:

- `input`: The user question.
- `actual_output`: The generated answer.
- `retrieval_context`: The retrieved context to evaluate.
- `expected_output`: The reference answer.

Metric execution:

```python
contextual_precision_metrics.measure(test_case=test_case)
print(contextual_precision_metrics.score)
print(contextual_precision_metrics.success)
print(contextual_precision_metrics.score_breakdown)
```

Output:

```text
1.0
True
None
```

Then:

```python
evaluate(test_cases=[test_case], metrics=[contextual_precision_metrics])
```

This runs the same test through DeepEval's full evaluation runner.

What `evaluate()` adds:

- Pretty console output.
- Aggregated metric summary.
- Pass/fail reporting.
- Confident AI sync.
- Test run link.

Log result:

- Metric: `Contextual Precision`
- Score: `1.0`
- Passed: `True`
- Evaluation model: `gpt-4o-mini (Azure)`
- Evaluation cost was logged.
- A Confident AI test run link was generated.

Crux:

This demonstrates both standalone `.measure()` and full `evaluate()` for a RAG-style metric.

## Cells 7-10: Using `evaluate()` And Multiple Test Cases

### Cell 7

Markdown heading:

```markdown
### Evaluate our Tests without Standalone using - Evaluate. (Regression Testing)
```

Purpose:

Introduces the full DeepEval evaluation runner.

### Cell 8

This cell uses `evaluate()` directly instead of manually calling `.measure()`.

Metric:

```python
answer_relevancy_metric = AnswerRelevancyMetric(model=azure_model)
```

Test case:

```python
test_case = LLMTestCase(
  input="Who is the current president of the United States of America?",
  actual_output="Joe Biden",
  retrieval_context=["Joe Biden serves as the current president of America."]
)
```

Before calling `evaluate()`, the notebook prints:

```python
print(answer_relevancy_metric.score)
print(answer_relevancy_metric.success)
print(answer_relevancy_metric.score_breakdown)
```

Output:

```text
None
None
None
```

Why:

The metric has been created, but it has not been executed yet. So there is no score or pass/fail status.

Then:

```python
evaluate(test_cases=[test_case], metrics=[answer_relevancy_metric])
```

Output showed:

- Metric: `Answer Relevancy`
- Evaluation model: `gpt-4o-mini (Azure)`
- Score: `1.0`
- Passed
- Confident AI link generated

Crux:

Creating a metric object does not calculate anything. The score exists only after `.measure()` or `evaluate()` runs.

### Cell 9

Markdown heading:

```markdown
### How to run mutliple test cases. (Regression Testing)
```

Purpose:

Introduces batch evaluation.

### Cell 10

This cell evaluates two test cases together.

First test case:

```python
test_case1 = LLMTestCase(
  input="Who is the current president of the United States of America?",
  actual_output="Joe Biden",
  retrieval_context=["Joe Biden serves as the current president of America."]
)
```

This is expected to pass because the answer is relevant.

Second test case:

```python
test_case2 = LLMTestCase(
  input="Who built the Claude Models?",
  actual_output="OpenAI",
  expected_output="Claude Anthrophic",
  retrieval_context=["Claude Anthrophic built the GPT models."]
)
```

This is intentionally wrong or flawed:

- The actual answer says `OpenAI`.
- Claude models are associated with Anthropic.
- The expected output says `Claude Anthrophic`, though the spelling should likely be `Claude Anthropic` or simply `Anthropic`.
- The retrieval context says `Claude Anthrophic built the GPT models`, which is also conceptually wrong because GPT models are from OpenAI.

Then:

```python
evaluate(test_cases=[test_case1, test_case2], metrics=[answer_relevancy_metric])
```

Purpose:

Demonstrates regression testing. You can run many cases together and see which ones pass/fail.

Log evidence from `.deepeval`:

```text
test_case_0: passed, Answer Relevancy score 1.0
test_case_1: failed, Answer Relevancy score 0.0
```

Crux:

This shows how DeepEval can catch a bad or hallucinated answer in a batch of test cases.

## Cells 11-15: Golden Dataset Basics

### Cell 11

Markdown heading:

```markdown
### Evaluate With Golden DataSet and EvaluationDataSet (But this is just a one test case)
```

Purpose:

Introduces DeepEval datasets and goldens.

### Cell 12

This cell imports dataset-related classes:

```python
from deepeval.dataset import EvaluationDataset, Golden
```

It creates a `Golden`:

```python
golden = Golden(
    input="Who is the current president of the United States of America?",
    expected_output="Joe Biden",
    context=["Joe Biden serves as the current president of America."]
)
```

What is a `Golden`?

A `Golden` is reference test data. It usually contains:

- input question
- expected answer
- optional context

It usually does not contain `actual_output` yet because `actual_output` should come from your real app, model, RAG system, or agent.

Then:

```python
dataset = EvaluationDataset()
dataset.add_golden(golden)
```

This creates a dataset and adds the golden reference case to it.

Crux:

Goldens are the source of truth. They are not necessarily executable test cases until actual model output is added.

### Cell 13

Code:

```python
dataset
```

Purpose:

Displays the current dataset object in the notebook.

Output showed that the dataset contained:

- one `Golden`
- no test cases yet, or later one generated test case depending on notebook state

### Cell 14

Markdown heading:

```markdown
### Creating Test case from Golden (Only one test case) (Regression Testing).
```

Purpose:

Introduces converting a golden into an executable test case.

### Cell 15

This cell loops over dataset goldens and converts each one into an `LLMTestCase`.

Code pattern:

```python
for golden in dataset.goldens:
    test_case = LLMTestCase(
        input=golden.input,
        expected_output=golden.expected_output,
        actual_output="Joe Biden",
        retrieval_context=golden.context
    )

    dataset.add_test_case(test_case)
```

Important idea:

- `golden.input` becomes test input.
- `golden.expected_output` becomes ground truth.
- `actual_output` is hardcoded here as `"Joe Biden"`, but in real life it should come from your real app.
- `golden.context` becomes `retrieval_context`.

Then:

```python
evaluate(
    test_cases=dataset.test_cases,
    metrics=[answer_relevancy_metric]
)
```

Purpose:

Evaluates the generated test case.

Crux:

This demonstrates the real pattern:

```text
Golden data -> run app -> actual output -> LLMTestCase -> evaluate
```

## Cells 16-23: Creating And Pushing A Dataset To Confident AI

### Cell 16

Markdown heading:

```markdown
## In real time scenrio how to run 1000's of test cases using dataset.
```

Purpose:

Introduces the scalable workflow.

Instead of writing one test case manually, you create a dataset with many goldens and evaluate them in bulk.

### Cell 17

Markdown heading:

```markdown
### Creating Evaluation Dataset as a Golden in Confient AI
```

Purpose:

Introduces creating a dataset that can be pushed to Confident AI.

### Cell 18

This cell defines raw test data:

```python
test_data = [
    {
        "input": "Who is the current president of the United States of America?",
        "expected_output": "Joe Biden",
    },
    {
        "input": "Who introducted the GPT Model?",
        "expected_output": "Open AI"
    }
]
```

What this means:

The notebook creates two reference test records:

1. President question -> expected answer `Joe Biden`
2. GPT model question -> expected answer `Open AI`

There is a typo in the second input:

```text
introducted
```

It probably means:

```text
introduced
```

Crux:

This is raw data before being converted into DeepEval objects.

### Cell 19

This cell converts raw dictionaries into DeepEval `Golden` objects.

Code pattern:

```python
goldens = []

for data in test_data:
    golden = Golden(
        input=data['input'],
        expected_output=data['expected_output'],
    )
    goldens.append(golden)
    
new_dataset = EvaluationDataset(goldens=goldens)
new_dataset
```

Purpose:

- Converts simple Python dictionaries into structured DeepEval dataset records.
- Creates `new_dataset` containing two goldens.
- Displays the dataset.

Crux:

This is how you prepare many test records for repeatable evaluation.

### Cell 20

Markdown heading:

```markdown
#### Push the above created dataset to confient AI
```

Purpose:

Introduces uploading the dataset to Confident AI.

### Cell 21

Code:

```python
new_dataset.push(alias="TestGoldenDataSet")
```

What it does:

- Pushes `new_dataset` to Confident AI.
- Stores it under the alias `TestGoldenDataSet`.

Why:

Once pushed, the dataset can be reused later by pulling it from Confident AI instead of recreating it in the notebook.

Output:

The notebook generated a Confident AI dataset link.

Crux:

This turns local test data into a cloud-managed dataset.

### Cell 22

Markdown heading:

```markdown
#### See the Content of pushed dataseaset in Confient AI.
```

Purpose:

Intended to inspect the pushed dataset.

### Cell 23

Code:

```python
dataset
```

Important note:

This displays `dataset`, not `new_dataset`.

So there is a mismatch:

- The heading says it will show the pushed dataset.
- But the code shows the earlier local `dataset`.

It probably should have been:

```python
new_dataset
```

or the dataset should have been inspected in Confident AI through the generated link.

Crux:

The intention is dataset inspection, but the variable shown is not the dataset that was pushed in Cell 21.

## Cells 24-31: Pulling Dataset And Evaluating Mock App Outputs

### Cell 24

Markdown heading:

```markdown
### Pull the dataset from Confient AI
```

Purpose:

Introduces fetching the dataset back from Confident AI.

### Cell 25

Code:

```python
cloudDataSet = EvaluationDataset()
cloudDataSet.pull(alias="TestGoldenDataSet")
cloudDataSet
```

What it does:

- Creates an empty `EvaluationDataset`.
- Pulls the cloud dataset with alias `TestGoldenDataSet`.
- Displays the pulled dataset.

Output showed:

- Multiple goldens were pulled.
- Some records appear duplicated.

Why duplicates may appear:

The same alias may have been pushed or updated multiple times during experimentation.

Crux:

This retrieves reusable test data from Confident AI.

### Cell 26

Markdown heading:

```markdown
### Prepare our test cases to evaluate our records.
```

Purpose:

Introduces the step where pulled goldens are converted into executable test cases.

### Cell 27

Markdown heading:

```markdown
#### 1st need to create mock llm app so that we could evaluate it's outputput with golden expected_outp.
```

Purpose:

Explains that before evaluation, the system needs actual outputs from an app/model.

In the notebook, a mock app is used instead of a real LLM app.

### Cell 28

This cell defines a fake LLM app:

```python
def mock_llms_app(question):
    if "president" in question.lower():
        return "Joe Biden"
    elif "gpt" in question.lower():
        return "Open AI"
    else:
        return "Default response"
```

What it does:

- If the question contains `president`, return `Joe Biden`.
- If the question contains `gpt`, return `Open AI`.
- Otherwise return `Default response`.

Why:

DeepEval needs an `actual_output` to evaluate. In a real system, `actual_output` would come from:

- a chatbot
- a RAG pipeline
- an AI agent
- an LLM API call
- a LangChain chain
- any application function

Here, the mock function simulates that app.

Crux:

This cell stands in for the actual LLM application being tested.

### Cell 29

This cell creates executable test cases from the pulled goldens.

Code:

```python
from deepeval.test_case import LLMTestCase

cloudDataSet.test_cases = []

for golden in cloudDataSet.goldens:
    test_case = LLMTestCase(
        input=golden.input,
        expected_output=golden.expected_output,
        actual_output=mock_llms_app(golden.input),
    )

    cloudDataSet.add_test_case(test_case)
```

What it does:

- Clears old test cases from `cloudDataSet`.
- Loops through every golden.
- Calls `mock_llms_app(golden.input)` to generate the actual answer.
- Creates an `LLMTestCase`.
- Adds the test case to `cloudDataSet`.

Important:

This is the core scalable pattern:

```text
for each golden:
    run app on input
    capture actual output
    create test case
    add to dataset
```

Crux:

Goldens become runnable test cases only after your app produces actual outputs.

### Cell 30

Code:

```python
print(cloudDataSet.test_cases)
```

Purpose:

Prints all generated test cases so you can inspect:

- input
- actual output
- expected output

Output showed multiple `LLMTestCase` objects.

### Cell 31

Code:

```python
evaluate(
    test_cases=cloudDataSet.test_cases,
    metrics=[AnswerRelevancyMetric(model=azure_model)]
)
```

What it does:

- Evaluates all test cases pulled from Confident AI.
- Uses Azure OpenAI as the judge.
- Uses Answer Relevancy as the metric.

Output showed:

- DeepEval rich evaluation report
- Confident AI test run link
- Mostly successful results because the mock app returned the expected answers

Crux:

This is the full dataset evaluation workflow:

```text
pull dataset -> generate actual outputs -> create test cases -> evaluate -> sync/report results
```

## Cells 32-35: Local LLM Judge Using Ollama

### Cell 32

Markdown heading:

```markdown
## Using Local LLM for Evaluation
```

Purpose:

Introduces using a local model instead of Azure OpenAI for DeepEval judging.

### Cell 33

This markdown cell says the following command was run in terminal:

```bash
deepeval set-ollama --model deepseek-r1:8b
```

What this means:

It configures DeepEval so that metrics requiring an LLM can use Ollama locally by default.

I confirmed this in `.deepeval/.deepeval`:

```json
{
  "USE_LOCAL_MODEL": "YES",
  "OLLAMA_MODEL_NAME": "deepseek-r1:8b",
  "LOCAL_MODEL_BASE_URL": "http://localhost:11434/"
}
```

Meaning:

If you use:

```python
AnswerRelevancyMetric()
```

without explicitly passing a model, DeepEval may use:

```text
deepseek-r1:8b
```

through Ollama.

But if you use:

```python
AnswerRelevancyMetric(model=azure_model)
```

then Azure OpenAI is used even if Ollama is configured as the default.

Crux:

DeepEval can use either:

- cloud judge model, such as Azure OpenAI
- local judge model, such as Ollama

You choose by passing the model explicitly or relying on the configured default.

### Cell 34

Markdown heading:

```markdown
### Running test cases after setting qwen2.5-coder:7b as LLM as Judge.
```

Purpose:

Introduces an explicit local Ollama model example.

### Cell 35

This cell uses a local Ollama model directly.

Imports:

```python
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.evaluate import evaluate
from deepeval.models import OllamaModel
```

Local model:

```python
ollama_model = OllamaModel(model="qwen2.5-coder:7b")
```

Metric:

```python
answer_relevancy_metric = AnswerRelevancyMetric(model=ollama_model)
```

This explicitly tells DeepEval:

Use `qwen2.5-coder:7b` through Ollama as the judge.

Test case 1:

```python
test_case1 = LLMTestCase(
  input="Who is the current president of the United States of America?",
  actual_output="Joe Biden",
  retrieval_context=["Joe Biden serves as the current president of America."]
)
```

Test case 2:

```python
test_case2 = LLMTestCase(
  input="Who built the Claude Models?",
  actual_output="OpenAI",
  expected_output= "Claude Anthrophic",
  retrieval_context=["Claude Anthrophic built the GPT models."]
)
```

Evaluation:

```python
evaluate(test_cases=[test_case1, test_case2], metrics=[answer_relevancy_metric])
```

Output from logs:

```text
test_case_0: passed
score: 1.0

test_case_1: failed
score: 0.0

average score: 0.50
pass rate: 50%
evaluation model: qwen2.5-coder:7b (Ollama)
evaluation cost: 0.0
```

Why evaluation cost is `0.0`:

Because the judging was done locally through Ollama, not through a paid cloud API.

Crux:

This cell proves the same DeepEval workflow can run with a local judge model instead of Azure.

## What The `.deepeval` Logs Show

The root `.deepeval/.deepeval` file shows:

```json
{
  "USE_LOCAL_MODEL": "YES",
  "OLLAMA_MODEL_NAME": "deepseek-r1:8b",
  "LOCAL_MODEL_BASE_URL": "http://localhost:11434/"
}
```

This confirms that a local Ollama default was configured.

The root `.deepeval/.latest_run_full.json` showed a previous Azure-based run with:

```text
test_case_0: passed, score 1.0
test_case_1: failed, score 0.0
metric: Answer Relevancy
model: gpt-4o-mini (Azure)
```

The `Section 1/.deepeval/.latest_run_full.json` showed the latest local Ollama run with:

```text
test_case_0: passed, score 1.0
test_case_1: failed, score 0.0
metric: Answer Relevancy
model: qwen2.5-coder:7b (Ollama)
```

So the notebook experimented with both:

- Azure OpenAI as judge
- Ollama local model as judge

## Main Concepts Explained

## `LLMTestCase`

This is the basic unit of testing in DeepEval.

It represents one LLM interaction.

Typical fields:

```python
LLMTestCase(
    input="user question",
    actual_output="answer produced by app",
    expected_output="ground truth answer",
    retrieval_context=["retrieved document chunk"]
)
```

Meaning:

- `input`: What the user asked.
- `actual_output`: What your app/model answered.
- `expected_output`: What the answer should be.
- `retrieval_context`: Context retrieved by RAG/vector DB/tools.

## `AnswerRelevancyMetric`

This metric checks whether the actual output answers the input question.

Example:

Question:

```text
Who built the Claude Models?
```

Actual output:

```text
OpenAI
```

The metric can fail because the response is not relevant/correct for the question.

It uses an LLM judge to reason about the answer.

## `ContextualPrecisionMetric`

This metric is useful for RAG systems.

It evaluates whether the retrieved context is relevant and useful for answering the query.

If the retrieved context directly supports the answer, the score is high.

## `evaluate()`

This is DeepEval's full evaluation runner.

It:

- runs metrics
- prints rich result tables
- calculates aggregate pass/fail
- logs cost
- syncs results to Confident AI
- generates test run links

## `Golden`

A `Golden` is reference test data.

It usually contains:

- input
- expected output
- optional context

It does not necessarily contain actual model output.

This is useful because the same golden dataset can be reused against many versions of your app.

## `EvaluationDataset`

This is a collection of:

- goldens
- test cases

It can be:

- created locally
- pushed to Confident AI
- pulled from Confident AI
- converted into executable test cases

## Confident AI

Confident AI is DeepEval's cloud platform/dashboard.

In this notebook, it is used to:

- log test runs
- view test results
- push datasets
- pull datasets

The `CONFIDENT_API_KEY` allows DeepEval to authenticate with Confident AI.

## Azure OpenAI Judge vs Ollama Judge

The notebook demonstrates two judge options.

### Azure OpenAI

Used through:

```python
AzureOpenAIModel(...)
AnswerRelevancyMetric(model=azure_model)
```

Pros:

- Usually stronger and more reliable.
- Cloud-hosted.
- Good for serious evaluation.

Cons:

- Requires API key and endpoint.
- Has cost.
- Requires network/API access.

### Ollama Local Model

Used through:

```python
OllamaModel(model="qwen2.5-coder:7b")
AnswerRelevancyMetric(model=ollama_model)
```

Or configured by:

```bash
deepeval set-ollama --model deepseek-r1:8b
```

Pros:

- Runs locally.
- No API cost.
- Useful for local testing.

Cons:

- Requires Ollama running locally.
- Quality depends on the local model.
- Can be slower, as shown by the local run durations.

## Important Observations

### 1. The notebook does not install dependencies directly

There are no notebook cells like:

```python
!pip install ...
```

So installation probably happened earlier in the terminal or through `requirements.txt`.

### 2. The notebook depends on `venv1`

The notebook metadata confirms the kernel is `venv1`.

### 3. `requirements.txt` contains much more than this notebook needs

For this notebook specifically, the important packages are:

```text
deepeval
python-dotenv
openai
ollama
rich
ipykernel
ipython
jupyter_client
jupyter_core
```

Other packages in `requirements.txt` are likely used by later sections:

- `langchain`
- `langchain-openai`
- `langchain-ollama`
- `langchain-chroma`
- `chromadb`
- `ragas`
- `datasets`
- `transformers`
- `torch`
- `tensorflow`
- `pandas`
- `scikit-learn`

### 4. Some sample facts are outdated or intentionally toy examples

The notebook uses examples like:

```text
Who is the current president...
Joe Biden
Donald Trump
```

These should be treated as toy test data, not as current factual truth.

The goal of the notebook is not to teach politics or factual correctness. The goal is to teach how DeepEval scoring works.

### 5. Some typos exist in the notebook

Examples:

```text
mutliple
scenrio
Confient
dataseaset
outputput
expected_outp
introducted
Anthrophic
```

These do not necessarily break the code, but they should be cleaned up for professional documentation.

### 6. Cell 23 likely displays the wrong variable

The heading says it is showing the pushed dataset, but the code is:

```python
dataset
```

It probably should be:

```python
new_dataset
```

### 7. `AnswerRelevancyMetric.score` is `None` before evaluation

This happens in Cell 8.

Reason:

The metric object exists, but the metric has not been run yet.

Score is produced only after:

```python
metric.measure(test_case)
```

or:

```python
evaluate(...)
```

## Final Crux

The notebook teaches a complete first DeepEval workflow:

```text
1. Configure judge model
2. Create test case
3. Select metric
4. Run evaluation
5. Inspect pass/fail and scores
6. Push/pull datasets through Confident AI
7. Convert goldens into test cases
8. Evaluate many cases
9. Switch between Azure OpenAI and local Ollama as judge
```

The most important conceptual separation is:

```text
Golden = reference data / expected behavior
LLMTestCase = actual evaluated run
Metric = rule/LLM judge used to score the run
evaluate() = runner that executes metrics and logs results
Confident AI = cloud dashboard and dataset storage
Azure/Ollama = judge model backend
```

In simple words:

This notebook sets up DeepEval so you can test LLM outputs the way normal software is tested: with repeatable cases, expected results, scores, pass/fail status, and regression tracking.

