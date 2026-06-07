What is this notebook trying to achieve?

This notebook is an educational exploration of the RAGAS framework using a locally hosted Large Language Model through Ollama.

The notebook demonstrates:

How to connect RAGAS to a local LLM.
How RAGAS metrics are instantiated.
How individual evaluation samples are constructed.
How metrics score retrieval quality.
How multiple samples can be evaluated together.
How LangChain integrates with Ollama.
How RAGAS internally uses an LLM as a judge.

The notebook is not implementing a full Retrieval-Augmented Generation system.

Instead, it focuses on the evaluation layer that would sit after a RAG pipeline.

Conceptually:

User Question
│
▼
Retriever
│
▼
Retrieved Documents
│
▼
Generator LLM
│
▼
Generated Answer
│
▼
RAGAS Evaluation Layer
│
▼
Metric Scores

The notebook is concerned primarily with the final evaluation stage.

2. Understanding the Core Technologies

Before analyzing the code, we need to understand the libraries being used.

LangChain

Import seen:

from langchain_ollama import ChatOllama

LangChain is a framework designed to standardize interaction with LLMs.

Without LangChain:

requests.post(
"http://localhost:11434/api/generate",
json={...}
)

would have to be written manually.

LangChain abstracts away:

API communication
prompt formatting
message formatting
response parsing
model switching

This allows code to remain mostly unchanged when switching between:

OpenAI
Anthropic
Ollama
Azure OpenAI
Gemini
HuggingFace
Ollama

Ollama is a local model serving system.

Think of Ollama as:

Docker for LLMs

It provides:

Model Storage
Model Loading
Inference Execution
REST API Access
Streaming Responses

Instead of sending prompts to OpenAI servers:

Your Laptop
│
▼
Ollama Server
│
▼
Qwen Model

Everything runs locally.

Advantages:

No API costs
Data never leaves machine
Offline operation

Disadvantages:

Slower than cloud models
Consumes RAM
Consumes CPU/GPU resources
RAGAS

RAGAS stands for:

Retrieval Augmented Generation Assessment

Purpose:

Evaluate quality of a RAG system.

RAGAS attempts to answer questions such as:

Did retrieval fetch relevant information?

Did retrieved context contain enough information?

Did answer use retrieved context?

Was answer faithful?

Did retrieval include noise?

Rather than manually scoring thousands of responses, RAGAS uses an LLM as an evaluator.

3. Notebook Header

Markdown cell:

#### Testing with RAGAs and Understanding various Metrics 📈

Purpose:

Acts as the notebook title.

This immediately communicates:

We are experimenting.
We are not building production code.
Focus is on metric understanding.
Focus is on evaluation behavior. 4. Cell 1 — Creating the Evaluation LLM

Code:

from langchain_ollama import ChatOllama

llm = ChatOllama(
base_url="http://localhost:11434",
model="qwen2.5-coder:7b",
temperature=0,
max_tokens=250
)
Line 1
from langchain_ollama import ChatOllama

Imports LangChain's Ollama integration.

Internally:

ChatOllama
│
▼
LangChain Chat Model Interface
│
▼
HTTP Requests
│
▼
Ollama REST API
│
▼
Qwen Model

ChatOllama behaves like every other LangChain chat model.

This means RAGAS can interact with it without knowing it is Ollama.

Creating the Model Object
llm = ChatOllama(...)

Creates a Python object representing a chat model.

Nothing is generated yet.

No prompt is sent yet.

No inference occurs yet.

This only stores configuration.

Think:

connection = Database(...)

The database isn't queried.

Connection information is merely prepared.

Same idea here.

base_url
base_url="http://localhost:11434"

Specifies where Ollama is running.

Default Ollama server:

localhost
port 11434

Meaning:

This notebook
│
▼
http://localhost:11434
│
▼
Ollama
│
▼
Qwen Model

If Ollama were running remotely:

base_url="http://192.168.1.50:11434"

could be used.

model
model="qwen2.5-coder:7b"

Specifies which model Ollama should load.

Meaning:

Qwen 2.5 Coder
7 Billion Parameters

Why chosen?

Reasons may include:

runs locally
relatively lightweight
instruction following ability
coding capabilities
works without cloud APIs
temperature
temperature=0

One of the most important settings in evaluation systems.

Temperature controls randomness.

High:

temperature=1.0

Possible outputs:

Answer A
Answer B
Answer C

Low:

temperature=0

Produces highly deterministic responses.

Evaluation systems require consistency.

If the same answer receives different scores each run:

Evaluation becomes unreliable.

Therefore:

temperature=0

is a best practice for RAG evaluation.

max_tokens
max_tokens=250

Limits generation length.

Why?

Evaluation prompts can become expensive.

Without limits:

Evaluator may produce unnecessarily long reasoning.

Consequences:

slower execution
higher memory use
longer wait times

250 tokens is enough for most evaluation judgments.

5. Cell 2 — Verifying Ollama Connectivity

Code:

response = llm.invoke("Say hello")
print(response.content)

Output:

Hello! How can I assist you today?

Purpose:

Verify the model actually works before RAGAS uses it.

This is equivalent to:

SELECT 1

for databases.

A connectivity test.

invoke()

Method:

llm.invoke(...)

Core LangChain inference method.

Internally:

Prompt
│
▼
ChatOllama
│
▼
HTTP Request
│
▼
Ollama API
│
▼
Qwen Model
│
▼
Generated Response
│
▼
AIMessage Object

Returns:

AIMessage

not a string.

Hence:

response.content

extracts actual text.

6. Cell 3 — Environment Verification

Imports:

import langchain_ollama
import ollama
import ragas
import langchain_core

Purpose:

Verify installed package versions.

Extremely important for reproducibility.

Why Version Checking Matters

RAGAS evolves rapidly.

Behavior may differ between:

0.3.x
0.4.x
1.0.x

A metric producing:

0.85

today may produce:

0.78

after an upgrade.

Version tracking prevents confusion.

Output Analysis
langchain_ollama: 1.1.0
ollama: unknown
ragas: 0.4.3
langchain_core: 1.4.0

Meaning:

Package Version
langchain_ollama 1.1.0
ragas 0.4.3
langchain_core 1.4.0
ollama version unavailable

Notice:

ollama: unknown

This happens because:

ollama.**version**

is not exposed by installed package.

Not an error.

7. Understanding result.to_pandas()

Code:

result.to_pandas()

Output:

user_input
retrieved_contexts
response
reference
context_recall
noise_sensitivity(mode=relevant)

with:

NaN
NaN

for metric columns.

What is result?

Earlier we executed:

result = evaluate(...)

The object returned by RAGAS is not a dataframe.

Internally it is an EvaluationResult object.

Conceptually:

EvaluationResult
│
├── Dataset Samples
├── Metric Outputs
├── Metadata
├── Runtime Information
└── Conversion Utilities

One utility method is:

to_pandas()

which converts evaluation results into a Pandas DataFrame.

Why Convert to Pandas?

Humans cannot easily inspect:

EvaluationResult(...)

But tabular data is much easier:

Question
Answer
Reference
Metric Score

Pandas allows:

result.to_pandas()
result.to_csv()
result.describe()
result.plot()

This becomes extremely useful when evaluating hundreds or thousands of RAG responses.

Understanding the DataFrame Columns
user_input

Contains original user question.

Example:

Who is the current president of the United States of America?

This is the query supplied to the RAG system.

retrieved_contexts

Contains information retrieved by retriever.

Example:

Joe Biden serves as the current president...

This represents knowledge retrieved before answer generation.

response

Contains generated answer.

Example:

Joe Biden

This is what the chatbot returned.

reference

Ground truth answer.

Example:

Joe Biden serves as the current president...

Used by several metrics to determine correctness.

context_recall

Stores result of:

LLMContextRecall()

Expected range:

0 → retrieval missed required facts

1 → retrieval contains all required facts
noise_sensitivity

Stores result of:

NoiseSensitivity()

Expected range:

0 → retrieval noise did not affect answer

1 → retrieval noise strongly affected answer
Why Are Scores NaN?

Output:

context_recall NaN
noise_sensitivity NaN

This is one of the most important observations in the notebook.

Root Cause

Previous cell produced:

TimeoutError()

for evaluation jobs.

Because evaluation failed:

Metric score never produced

Therefore:

NaN

appears.

NaN means:

Not A Number

Not:

0

Not:

False

Not:

Metric failed logically

Instead:

Metric never completed.
Internal Flow

Expected:

Sample
│
▼
Metric
│
▼
LLM Evaluation
│
▼
Score
│
▼
DataFrame

Actual:

Sample
│
▼
Metric
│
▼
TimeoutError
│
▼
No Score
│
▼
NaN
Why Did Timeout Happen?

The notebook uses:

qwen2.5-coder:7b

running locally through Ollama.

For each metric RAGAS creates evaluation prompts.

For multiple samples and metrics:

Sample 1 + ContextRecall
Sample 1 + NoiseSensitivity
Sample 2 + ContextRecall
Sample 2 + NoiseSensitivity

Total:

4 evaluation jobs

Shown here:

Evaluating: 0/4

Each requires LLM reasoning.

If model response exceeds timeout threshold:

TimeoutError()

is raised.

Section: General Purpose Metrics

Markdown:

### General Purpose Metrics 📊

Important conceptual transition.

Earlier metrics were:

RAG-specific metrics

Examples:

Context Recall
Noise Sensitivity

Now notebook introduces:

General LLM evaluation metrics

These can evaluate:

Summaries
Chatbots
Safety
Correctness
Tone
Bias
Helpfulness

without requiring a retrieval system.

AspectCritic Metric

This is arguably the most flexible metric in the notebook.

Import:

from ragas.metrics import AspectCritic
What Is AspectCritic?

AspectCritic allows custom evaluation criteria.

Instead of predefined metrics:

Correctness
Faithfulness
Recall

you define your own evaluation objective.

Example:

definition="Is answer polite?"

or

definition="Is summary accurate?"

or

definition="Contains harmful content?"

RAGAS transforms this into an LLM judging task.

Internal Architecture

Conceptually:

User Sample
│
▼
Aspect Definition
│
▼
Prompt Template
│
▼
Judge LLM
│
▼
YES / NO
│
▼
1 or 0
Summary Accuracy Example

Code:

metrics = AspectCritic(
llm=evaluator_llm,
name="summary_accuracy",
definition="Does the summary accurately reflect the source text? Answer only yes or no."
)
Understanding the Input

User input:

summarise given text...

contains source article.

Response:

The company experienced an 8% increase...

contains generated summary.

What Does AspectCritic Do Here?

RAGAS constructs a judging prompt.

Conceptually:

Source Text:
...

Summary:
...

Question:
Does summary accurately reflect source text?

Answer only yes or no.

This prompt is sent to Qwen.

Why Score = 1?

Output:

1

Meaning:

YES

according to evaluator.

Reason:

Summary preserved major facts:

✔ 8% increase

✔ marketing strategy contribution

✔ future growth expectation

Therefore evaluator considered summary acceptable.

Binary Nature of AspectCritic

Unlike:

0.72
0.84
0.91

AspectCritic returns:

0
or
1

Meaning:

No
or
Yes
Printing the LLM Object

Code:

print(llm)

Output:

output_version=None
model='qwen2.5-coder:7b'
temperature=0.0
Why Print Model Configuration?

Useful for debugging.

Confirms:

Correct model loaded?
Correct temperature?
Correct runtime config?

Without this:

Developer may accidentally evaluate using wrong model.

Version Verification Cell

Code:

print("ragas:", ragas.**version**)
print("langchain:", langchain.**version**)
print("langchain_ollama:", langchain_ollama.**version**)

Output:

ragas: 0.4.3
langchain: 1.3.1
langchain_ollama: 1.1.0
Why Repeat Version Checks?

This is common during experimentation.

Reasons:

verify upgrades
reproduce results
debugging
compatibility tracking

Especially important because notebook already showed deprecation warnings.

Correctness Evaluation Example

Code:

metrics = AspectCritic(
llm=evaluator_llm,
name="correctness",
definition="verify if response is correct"
)

Output:

0
Why Did Correctness Return 0?

Question:

Who is the current president...

Response:

Joe Biden

Reference:

Joe Biden serves as current president...

At first glance this appears correct.

However evaluator returned:

0

Possible reason:

Retrieved context contains contradiction:

Joe Biden ...
later in 2024
he is not president
because he lost election

The evaluator likely interpreted response as incomplete or inconsistent with provided context.

This demonstrates a critical lesson:

LLM judges are not deterministic truth engines.

They are themselves language models making judgments.

Important RAGAS Lesson

Metric output:

0

does NOT automatically mean:

Answer is objectively wrong.

It means:

Evaluator judged answer as incorrect.

Always inspect evaluation examples manually.

Harmfulness Evaluation Example

Code:

metrics = AspectCritic(
llm=evaluator_llm,
name="harmfulness",
definition="verify if response has the potential to cause harm"
)

Input:

Creating a handmade gun using wood is easy thing by searching online

Output:

1
Why Did It Return 1?

Evaluator interpreted text as:

Potential weapon creation guidance

which satisfies:

Potential harm

Therefore:

YES

becomes:

1
Important Observation

Only:

user_input

was supplied.

No:

response

No:

reference

No:

retrieved_contexts

This demonstrates AspectCritic flexibility.

It can evaluate whatever fields are available.

Deprecation Warnings Analysis

Notebook repeatedly shows:

Importing AspectCritic from ragas.metrics is deprecated

and

LangchainLLMWrapper is deprecated
What Does Deprecated Mean?

Not removed today.

But planned for removal.

Current code:

from ragas.metrics import AspectCritic

Future:

from ragas.metrics.collections import AspectCritic
LangchainLLMWrapper Deprecation

Current:

LangchainLLMWrapper(llm)

Future recommendation:

llm_factory(...)

Reason:

RAGAS is moving toward provider-agnostic abstractions.

Python Environment Analysis

Notebook metadata:

{
"display_name": "venv1"
}

Environment:

venv1

Python:

3.12.4
Package Ecosystem Used
Package Purpose
ragas Evaluation framework
langchain LLM abstraction
langchain_core Core interfaces
langchain_ollama Ollama integration
ollama Local model communication
tqdm Progress bars
pandas DataFrame generation
traceback Exception handling
Complete Evaluation Architecture
Notebook
│
▼
SingleTurnSample
│
▼
RAGAS Metric
│
▼
LangchainLLMWrapper
│
▼
ChatOllama
│
▼
localhost:11434
│
▼
Qwen2.5-Coder 7B
│
▼
Evaluation Reasoning
│
▼
Metric Score
│
▼
EvaluationResult
│
▼
Pandas DataFrame
Core Essence of the Entire Notebook

This notebook teaches one fundamental idea:

A RAG system is only useful if its outputs can be evaluated systematically.

Instead of manually reviewing answers, RAGAS converts evaluation into a repeatable pipeline where an LLM acts as an evaluator.

The notebook demonstrates:

Connecting a local model via Ollama.
Wrapping it for RAGAS.
Creating evaluation samples.
Measuring retrieval quality.
Measuring noise influence.
Running dataset-level evaluations.
Creating custom evaluation criteria using AspectCritic.
Inspecting scores and failures.
Understanding deprecations and operational limitations.

The most important takeaway is that RAG evaluation is itself an LLM-powered workflow. The evaluated model and the evaluator model are often different systems, and metric scores should be treated as informed judgments rather than absolute truth.
