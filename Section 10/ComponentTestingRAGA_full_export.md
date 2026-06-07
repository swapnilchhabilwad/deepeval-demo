# Complete Technical Walkthrough

This Markdown file is intentionally self-contained. It includes a detailed explanation of `Section 10\ComponentTestingRAGA.ipynb`, followed by a full export of every notebook cell and stored output in the exact order they appear.

## High-Level Purpose

Theme: DeepEval component testing and tracing for RAG.

This notebook builds a RAG application and instruments components with DeepEval tracing. It observes LLM and retriever functions, updates retriever spans with input/output context, wraps the RAG application in a custom observed component, and evaluates it with DeepEval metrics and local run artifacts.

## Architecture And Workflow

`	ext
Web article -> chunks -> embeddings -> Chroma retriever -> observed retriever span -> observed local LLM -> observed RAG application -> DeepEval evaluation and trace artifacts
`

The workflow is teaching-oriented: each section introduces a concept, executes a small example, and stores the notebook output so the result can be inspected later without rerunning the notebook.

## Notebook Structure

- Total cells: $cellCount
- Markdown cells: $markdownCount
- Code cells: $codeCount
- Kernel display name: $kernel
- Python version recorded in notebook metadata: $pyver

## Imported Dependencies In This Notebook

- `from deepeval import evaluate`
- `from deepeval.dataset import Golden, EvaluationDataset`
- `from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric`
- `from deepeval.test_case import LLMTestCase`
- `from deepeval.tracing import (`
- `from langchain_chroma import Chroma  # Import Chroma database wrapper for lightweight in-memory vector storage`
- `from langchain_community.document_loaders import WebBaseLoader  # Import WebBaseLoader to scrape text content recursively from URLs`
- `from langchain_core.documents import Document  # Import Document object type to represent retrieved text metadata and contents`
- `from langchain_core.output_parsers import StrOutputParser  # Import StrOutputParser to cleanly convert the model's message object to raw string`
- `from langchain_core.prompts import ChatPromptTemplate  # Import ChatPromptTemplate to format structured instructions for the model`
- `from langchain_core.runnables import RunnablePassthrough  # Import RunnablePassthrough to cleanly pipe context inputs untouched`
- `from langchain_ollama import OllamaEmbeddings, ChatOllama  # Import local embeddings and chat LLM integration wrappers for Ollama`
- `from langchain_openai import OpenAIEmbeddings`
- `from langchain_text_splitters import RecursiveCharacterTextSplitter  # Import splitter to break text down into semantic chunks`
- `from typing import List  # Import List type hinting to specify list elements`
- `import deepeval`
- `import deepeval.tracing as tracing`
- `import inspect`

## Local Evaluation Artifacts

A local `.deepeval` artifact folder exists beside this notebook.

Latest DeepEval run summary:

- Test passed: `0`
- Test failed: `1`
- Run duration: `105.78274369999417`
- Evaluation cost: ``
- Metrics:
  - Contextual Relevancy: scores `[0.0]`, passes `0`, fails `1`
  - Answer Relevancy: scores `[0.0, 0.4]`, passes `0`, fails `2`

## Cell-By-Cell Inventory

| Cell | Type | Execution | Outputs | What It Does |
|---:|---|---:|---:|---|
| 0 | markdown |  | 0 | Markdown narrative/section marker: ### Testing RAG Applications ðŸ“‘ |
| 1 | markdown |  | 0 | Markdown narrative/section marker: #### RAG Application This application reads data about Model Context Protocol (MCP) server from internet, stores in vector stores, chunks the data with embedding and useful to answ... |
| 2 | code | 1 | 1 | Code cell. See full source and stored outputs below. Preview: from langchain_ollama import OllamaEmbeddings, ChatOllama  # Import local embeddings and chat LLM integration wrappers for Ollama from langchain_chroma import Chroma  # Import Chro... |
| 3 | markdown |  | 0 | Markdown narrative/section marker: deepeval set-ollama --model=deepseek-r1:8b |
| 4 | code | 2 | 1 | Code cell. See full source and stored outputs below. Preview: import deepeval.tracing as tracing print(dir(tracing)) |
| 5 | code | 3 | 1 | Code cell. See full source and stored outputs below. Preview: import deepeval.tracing as tracing  print(tracing.update_retriever_span) print(tracing.next_retriever_span) |
| 6 | code | 4 | 0 | Code cell. See full source and stored outputs below. Preview: from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric from deepeval.test_case import LLMTestCase from deepeval.tracing import (     observe,     update_curr... |
| 7 | code | 13 | 1 | Code cell. See full source and stored outputs below. Preview: @observe(type='llm', model='qwen2.5-coder:7b') def local_llms():     return ChatOllama(         base_url="http://localhost:11434",         model = "qwen2.5-coder:7b",         tempe... |
| 8 | code | 14 | 0 | Code cell. See full source and stored outputs below. Preview: # Load data from Web loader = WebBaseLoader("https://www.descope.com/learn/post/mcp") data = loader.load()  # Split text into documents text_splitter = RecursiveCharacterTextSplitt... |
| 9 | code | 16 | 0 | Code cell. See full source and stored outputs below. Preview: @observe(type="retriever", embedder="nomic-embed-text:latest") def retrive_documents(question):     retrived_context = retrieve_and_format(question)          update_current_span(  ... |
| 10 | markdown |  | 0 | Markdown narrative/section marker: ### Output of the LLM Applications. |
| 11 | code | 17 | 0 | Code cell. See full source and stored outputs below. Preview:  @observe(type="custom", name="RAG Application", metrics=[ContextualRelevancyMetric()]) def rag_application(question):     actual_response = chain.invoke(question)     retrived_con... |
| 12 | markdown |  | 0 | Markdown narrative/section marker: ### Evaluation of RAG Application |
| 13 | code | 18 | 1 | Code cell. See full source and stored outputs below. Preview: from deepeval import evaluate import inspect  print(inspect.signature(evaluate)) |
| 14 | code | 19 | 1 | Code cell. See full source and stored outputs below. Preview: import deepeval print(deepeval.__version__) |
| 15 | code | 20 | 6 | Code cell. See full source and stored outputs below. Preview: from deepeval.dataset import Golden, EvaluationDataset from deepeval import evaluate  dataset = EvaluationDataset(goldens=[Golden(input="What is MCP")]) for golden in dataset.evals... |

## Important Implementation Notes

The exact source code, markdown text, warnings, displayed objects, tracebacks, and stored outputs are preserved in the full export below. The inventory above is a guide; the export below is the audit trail.

If a cell uses live services such as Ollama, DuckDuckGo, LangChain Hub, Hugging Face model downloads, RAGAS evaluator calls, or DeepEval/Confident AI, rerunning it can produce different results from the stored output. Live web search and model generation are especially non-deterministic.

Where metrics are used, remember that each metric only measures its own target. A tool-correctness score can pass even when the final answer is weak. A relevancy score can pass even when exact answer completeness is not verified. A RAG metric can fail because retrieved context is noisy even if some useful evidence is present.

## Improvement Opportunities

Use deterministic model settings for reproducible tests, capture all required outputs in structured test cases, prefer stable/mocked external tools for tests, and keep metric choice aligned with the behavior being evaluated. For RAG notebooks, clean source documents before chunking and make retriever settings explicit. For agent notebooks, capture every intermediate tool call instead of only the first one.

## Full Notebook Export

# ComponentTestingRAGA.ipynb - Full Notebook Export

Source notebook: `Section 10/ComponentTestingRAGA.ipynb`

## Cell 0 - markdown

### Testing RAG Applications ðŸ“‘

## Cell 1 - markdown

#### RAG Application
This application reads data about Model Context Protocol (MCP) server from internet, stores in vector stores, chunks the data with embedding and useful to answer the question about MCP while inferenced.

<img src="./img/RAG.png" width="500" height="400" style="display: block; margin: auto;">

## Cell 2 - code

```python
from langchain_ollama import OllamaEmbeddings, ChatOllama  # Import local embeddings and chat LLM integration wrappers for Ollama
from langchain_chroma import Chroma  # Import Chroma database wrapper for lightweight in-memory vector storage
from langchain_community.document_loaders import WebBaseLoader  # Import WebBaseLoader to scrape text content recursively from URLs
from langchain_text_splitters import RecursiveCharacterTextSplitter  # Import splitter to break text down into semantic chunks
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate  # Import ChatPromptTemplate to format structured instructions for the model
from langchain_core.output_parsers import StrOutputParser  # Import StrOutputParser to cleanly convert the model's message object to raw string
from langchain_core.runnables import RunnablePassthrough  # Import RunnablePassthrough to cleanly pipe context inputs untouched
from langchain_core.documents import Document  # Import Document object type to represent retrieved text metadata and contents

from typing import List  # Import List type hinting to specify list elements
```

### Outputs

Output type: stream

Name: stderr

```text
c:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\tqdm\auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
  from .autonotebook import tqdm as notebook_tqdm
USER_AGENT environment variable not set, consider setting it to identify your requests.
```

## Cell 3 - markdown

deepeval set-ollama --model=deepseek-r1:8b

## Cell 4 - code

```python
import deepeval.tracing as tracing
print(dir(tracing))
```

### Outputs

Output type: stream

Name: stdout

```text
['AgentSpanContext', 'BaseSpan', 'LlmSpanContext', 'Trace', '__all__', '__builtins__', '__cached__', '__doc__', '__file__', '__loader__', '__name__', '__package__', '__path__', '__spec__', 'api', 'apply_pending_to_span', 'context', 'current_span_context', 'current_trace_context', 'evaluate_span', 'evaluate_thread', 'evaluate_trace', 'integrations', 'internal', 'next_agent_span', 'next_llm_span', 'next_retriever_span', 'next_span', 'next_tool_span', 'observe', 'offline_evals', 'patchers', 'pop_pending_for', 'trace', 'trace_context', 'trace_manager', 'trace_test_manager', 'tracing', 'types', 'update_agent_span', 'update_current_span', 'update_current_trace', 'update_llm_span', 'update_retriever_span', 'update_tool_span', 'utils']
```

## Cell 5 - code

```python
import deepeval.tracing as tracing

print(tracing.update_retriever_span)
print(tracing.next_retriever_span)
```

### Outputs

Output type: stream

Name: stdout

```text
<function update_retriever_span at 0x000001BDC2FC2DE0>
<function next_retriever_span at 0x000001BDC2FC3560>
```

## Cell 6 - code

```python
from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval.tracing import (
    observe,
    update_current_span,
    update_retriever_span
)
```

## Cell 7 - code

```python
@observe(type='llm', model='qwen2.5-coder:7b')
def local_llms():
    return ChatOllama(
        base_url="http://localhost:11434",
        model = "qwen2.5-coder:7b",
        temperature=0.5,
        num_predict = 250
    )
    # return ChatOpenAI(model="gpt-4.1-2025-04-14", max_completion_tokens=300)
    
llm = local_llms()
```

### Outputs

Output type: stream

Name: stdout

```text
[1;2m[[0m[2mConfident AI Trace Log[0m[1;2m][0m  [32mSuccessfully posted trace [0m[1;32m([0m[1;32m0[0m[32m traces remaining in [0m
[32mqueue, [0m[1;32m1[0m[32m in flight[0m[1;32m)[0m: 
[4;94mhttps://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/observatory/trac[0m
[4;94mes/25396e66-5e7f-4424-b406-8afa944e452b[0m 
To disable dev logging, set [33mCONFIDENT_TRACE_VERBOSE[0m=[1;36m0[0m as an environment 
variable.
```

## Cell 8 - code

```python
# Load data from Web
loader = WebBaseLoader("https://www.descope.com/learn/post/mcp")
data = loader.load()

# Split text into documents
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=0)
splits = text_splitter.split_documents(data)

# Add text to vector db
# embedding = OllamaEmbeddings(model="llama3.2:latest")
embedding = OllamaEmbeddings(model="nomic-embed-text:latest")
vectordb = Chroma.from_documents(documents=splits, embedding=embedding)

# Create a retriever
retriever = vectordb.as_retriever()

def format_docs(docs: List[Document]) -> str:
    return "\n\n".join([d.page_content for d in docs])


template = """Answer the question based only on the following context:

    {context}
    
    Give a summary not the full detail

    Question: {question}
    """
prompt = ChatPromptTemplate.from_template(template)


@observe(metrics=[AnswerRelevancyMetric()])
def retrieve_and_format(question):
    docs = retriever.invoke(question)
    response = format_docs(docs)
    
    update_current_span(
        test_case=LLMTestCase(input=question, actual_output=response)
    )
    
    return response

chain = {"context": retrieve_and_format, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()
```

## Cell 9 - code

```python
@observe(type="retriever", embedder="nomic-embed-text:latest")
def retrive_documents(question):
    retrived_context = retrieve_and_format(question)
    
    update_current_span(
        input=question,
        output=retrived_context,
        retrieval_context=[retrived_context]
)

    
    return retrived_context
```

## Cell 10 - markdown

### Output of the LLM Applications.

## Cell 11 - code

```python

@observe(type="custom", name="RAG Application", metrics=[ContextualRelevancyMetric()])
def rag_application(question):
    actual_response = chain.invoke(question)
    retrived_context = retrive_documents(question)
    
    update_current_span(
        test_case=LLMTestCase(input=question, actual_output=actual_response, retrieval_context=[retrived_context])
    )
    
    return actual_response
```

## Cell 12 - markdown

### Evaluation of RAG Application

## Cell 13 - code

```python
from deepeval import evaluate
import inspect

print(inspect.signature(evaluate))
```

### Outputs

Output type: stream

Name: stdout

```text
(test_cases: Union[List[deepeval.test_case.llm_test_case.LLMTestCase], List[deepeval.test_case.conversational_test_case.ConversationalTestCase]], metrics: Union[List[deepeval.metrics.base_metric.BaseMetric], List[deepeval.metrics.base_metric.BaseConversationalMetric], NoneType] = None, metric_collection: Optional[str] = None, hyperparameters: Optional[Dict[str, Union[str, int, float, deepeval.prompt.prompt.Prompt]]] = None, identifier: Optional[str] = None, _skip_reset: bool = False, async_config: Optional[deepeval.evaluate.configs.AsyncConfig] = AsyncConfig(run_async=True, throttle_value=0, max_concurrent=20), display_config: Optional[deepeval.evaluate.configs.DisplayConfig] = DisplayConfig(show_indicator=True, print_results=True, verbose_mode=None, display_option=<TestRunResultDisplay.ALL: 'all'>, results_folder=None, results_subfolder=None, truncate_passing_cases=True, inspect_after_run=True, file_type=None, file_output_dir=None), cache_config: Optional[deepeval.evaluate.configs.CacheConfig] = CacheConfig(write_cache=True, use_cache=False), error_config: Optional[deepeval.evaluate.configs.ErrorConfig] = ErrorConfig(ignore_errors=False, skip_on_missing_params=False)) -> deepeval.evaluate.types.EvaluationResult
```

## Cell 14 - code

```python
import deepeval
print(deepeval.__version__)
```

### Outputs

Output type: stream

Name: stdout

```text
4.0.3
```

## Cell 15 - code

```python
from deepeval.dataset import Golden, EvaluationDataset
from deepeval import evaluate

dataset = EvaluationDataset(goldens=[Golden(input="What is MCP")])
for golden in dataset.evals_iterator():
    rag_application(golden.input)
```

### Outputs

Output type: display_data

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"></pre>
```

Output type: display_data

```text

```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">
</pre>
```

Output type: display_data

```text
â•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®
â”‚ [1;38;2;106;0;255mðŸš€ DeepEval Evaluation Results[0m                                                                                  â”‚
â•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯
[31mâ•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®[0m
[31mâ”‚[0m                                                                                                                 [31mâ”‚[0m
[31mâ”‚[0m  [1;31mâŒ test_case_0[0m                                                                                                 [31mâ”‚[0m
[31mâ”‚[0m  â”œâ”€â”€ [1;36m  [0m[1;36mInput:        [0m[1;36m  [0m  What is MCP                                                                            [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m  [0m[1;36mActual Output:[0m[1;36m  [0m  MCP stands for Managed Cloud Platform, which refers to cloud services that are         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  managed and operated by a third-party provider on behalf of businesses. This allows    [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  organizations to leverage cloud computing without having to manage the underlying      [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  infrastructure themselves.                                                             [31mâ”‚[0m
[31mâ”‚[0m  â””â”€â”€ [3mMetrics                                                                                                  [0m  [31mâ”‚[0m
[31mâ”‚[0m      [1;38;2;106;0;255m [0m[1;38;2;106;0;255m      Status      [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mMetric            [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mScore          [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mThreshold               [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mReason          [0m[1;38;2;106;0;255m [0m  [31mâ”‚[0m
[31mâ”‚[0m      â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”  [31mâ”‚[0m
[31mâ”‚[0m                                                                                                                 [31mâ”‚[0m
[31mâ•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯[0m
[31mâ•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®[0m
[31mâ”‚[0m                                                                                                                 [31mâ”‚[0m
[31mâ”‚[0m  [1;31mâŒ RAG Application[0m                                                                                             [31mâ”‚[0m
[31mâ”‚[0m  â”œâ”€â”€ [1;36m  [0m[1;36mInput:        [0m[1;36m  [0m  What is MCP                                                                            [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m  [0m[1;36mActual Output:[0m[1;36m  [0m  MCP stands for Managed Cloud Platform, which refers to cloud services that are         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  managed and operated by a third-party provider on behalf of businesses. This allows    [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  organizations to leverage cloud computing without having to manage the underlying      [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  infrastructure themselves.                                                             [31mâ”‚[0m
[31mâ”‚[0m  â””â”€â”€ [3mMetrics                                                                                                  [0m  [31mâ”‚[0m
[31mâ”‚[0m      [1;38;2;106;0;255m [0m[1;38;2;106;0;255mStatus[0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mMetric              [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mScore[0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mThreshold[0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mReason                                             [0m[1;38;2;106;0;255m [0m  [31mâ”‚[0m
[31mâ”‚[0m      â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”  [31mâ”‚[0m
[31mâ”‚[0m        [1;31mFAIL[0m  â”‚ Contextual Relevancy â”‚ 0.00  â”‚ 0.50      â”‚ The score is 0.00 because there are no relevant       [31mâ”‚[0m
[31mâ”‚[0m              â”‚                      â”‚       â”‚           â”‚ statements in the retrieval context that explain      [31mâ”‚[0m
[31mâ”‚[0m              â”‚                      â”‚       â”‚           â”‚ what MCP is, and the provided statements are          [31mâ”‚[0m
[31mâ”‚[0m              â”‚                      â”‚       â”‚           â”‚ completely unrelated, such as 'operationalCopyright   [31mâ”‚[0m
[31mâ”‚[0m              â”‚                      â”‚       â”‚           â”‚ Â© Descope Inc. All rights reserved.' and a list of    [31mâ”‚[0m
[31mâ”‚[0m              â”‚                      â”‚       â”‚           â”‚ comparisons and services.                             [31mâ”‚[0m
[31mâ”‚[0m                                                                                                                 [31mâ”‚[0m
[31mâ•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯[0m
[31mâ•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®[0m
[31mâ”‚[0m                                                                                                                 [31mâ”‚[0m
[31mâ”‚[0m  [1;31mâŒ retrieve_and_format[0m                                                                                         [31mâ”‚[0m
[31mâ”‚[0m  â”œâ”€â”€ [1;36m  [0m[1;36mInput:        [0m[1;36m  [0m  What is MCP                                                                            [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m  [0m[1;36mActual Output:[0m[1;36m  [0m  operationalCopyright Â© Descope Inc. All rights reserved.                               [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m                                                                                         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  operationalCopyright Â© Descope Inc. All rights reserved.                               [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m                                                                                         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  vs Auth0Descope vs Ping IdentityDescope vs Okta CISDescope vs Amazon CognitoDescope    [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  vs StytchDescope vs WorkOSDescope vs FronteggApp Use CasesPasswordlessIdentity         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  FederationATO PreventionIdentity OrchestrationAuthentication MethodsSocial             [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  LoginsPasskeysMFABiometrics / WebAuthnMagic LinksSSOOpenID ConnectnOTPOne-Time         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  PasswordsAuthenticator AppsPasswordsDevelopersDocsTutorialsCommunityOpen               [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  SourceResourcesLearning CenterBlogCompanyOur StoryCareersPartnersNewsroomSecurity &    [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  ComplianceContact                                                                      [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m                                                                                         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  vs Auth0Descope vs Ping IdentityDescope vs Okta CISDescope vs Amazon CognitoDescope    [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  vs StytchDescope vs WorkOSDescope vs FronteggApp Use CasesPasswordlessIdentity         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  FederationATO PreventionIdentity OrchestrationAuthentication MethodsSocial             [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  LoginsPasskeysMFABiometrics / WebAuthnMagic LinksSSOOpenID ConnectnOTPOne-Time         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  PasswordsAuthenticator AppsPasswordsDevelopersDocsTutorialsCommunityOpen               [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  SourceResourcesLearning CenterBlogCompanyOur StoryCareersPartnersNewsroomSecurity &    [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  ComplianceContact                                                                      [31mâ”‚[0m
[31mâ”‚[0m  â””â”€â”€ [3mMetrics                                                                                                  [0m  [31mâ”‚[0m
[31mâ”‚[0m      [1;38;2;106;0;255m [0m[1;38;2;106;0;255mStatus[0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mMetric          [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mScore[0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mThreshold[0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mReason                                                 [0m[1;38;2;106;0;255m [0m  [31mâ”‚[0m
[31mâ”‚[0m      â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”  [31mâ”‚[0m
[31mâ”‚[0m        [1;31mFAIL[0m  â”‚ Answer Relevancy â”‚ 0.00  â”‚ 0.50      â”‚ The score is 0.00 because the output contains numerous    [31mâ”‚[0m
[31mâ”‚[0m              â”‚                  â”‚       â”‚           â”‚ irrelevant statements that do not define or explain       [31mâ”‚[0m
[31mâ”‚[0m              â”‚                  â”‚       â”‚           â”‚ what MCP is. Each irrelevant statement fails to address   [31mâ”‚[0m
[31mâ”‚[0m              â”‚                  â”‚       â”‚           â”‚ the core question, leading to a complete lack of          [31mâ”‚[0m
[31mâ”‚[0m              â”‚                  â”‚       â”‚           â”‚ relevant content.                                         [31mâ”‚[0m
[31mâ”‚[0m                                                                                                                 [31mâ”‚[0m
[31mâ•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯[0m
[31mâ•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®[0m
[31mâ”‚[0m                                                                                                                 [31mâ”‚[0m
[31mâ”‚[0m  [1;31mâŒ retrieve_and_format[0m                                                                                         [31mâ”‚[0m
[31mâ”‚[0m  â”œâ”€â”€ [1;36m  [0m[1;36mInput:        [0m[1;36m  [0m  What is MCP                                                                            [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m  [0m[1;36mActual Output:[0m[1;36m  [0m  operationalCopyright Â© Descope Inc. All rights reserved.                               [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m                                                                                         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  operationalCopyright Â© Descope Inc. All rights reserved.                               [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m                                                                                         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  vs Auth0Descope vs Ping IdentityDescope vs Okta CISDescope vs Amazon CognitoDescope    [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  vs StytchDescope vs WorkOSDescope vs FronteggApp Use CasesPasswordlessIdentity         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  FederationATO PreventionIdentity OrchestrationAuthentication MethodsSocial             [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  LoginsPasskeysMFABiometrics / WebAuthnMagic LinksSSOOpenID ConnectnOTPOne-Time         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  PasswordsAuthenticator AppsPasswordsDevelopersDocsTutorialsCommunityOpen               [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  SourceResourcesLearning CenterBlogCompanyOur StoryCareersPartnersNewsroomSecurity &    [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  ComplianceContact                                                                      [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m                                                                                         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  vs Auth0Descope vs Ping IdentityDescope vs Okta CISDescope vs Amazon CognitoDescope    [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  vs StytchDescope vs WorkOSDescope vs FronteggApp Use CasesPasswordlessIdentity         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  FederationATO PreventionIdentity OrchestrationAuthentication MethodsSocial             [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  LoginsPasskeysMFABiometrics / WebAuthnMagic LinksSSOOpenID ConnectnOTPOne-Time         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  PasswordsAuthenticator AppsPasswordsDevelopersDocsTutorialsCommunityOpen               [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  SourceResourcesLearning CenterBlogCompanyOur StoryCareersPartnersNewsroomSecurity &    [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                  [0m  ComplianceContact                                                                      [31mâ”‚[0m
[31mâ”‚[0m  â””â”€â”€ [3mMetrics                                                                                                  [0m  [31mâ”‚[0m
[31mâ”‚[0m      [1;38;2;106;0;255m [0m[1;38;2;106;0;255mStatus[0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mMetric          [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mScore[0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mThreshold[0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mReason                                                 [0m[1;38;2;106;0;255m [0m  [31mâ”‚[0m
[31mâ”‚[0m      â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”  [31mâ”‚[0m
[31mâ”‚[0m        [1;31mFAIL[0m  â”‚ Answer Relevancy â”‚ 0.40  â”‚ 0.50      â”‚ The score is 0.40 because there are numerous irrelevant   [31mâ”‚[0m
[31mâ”‚[0m              â”‚                  â”‚       â”‚           â”‚ statements that do not address the question about MCP,    [31mâ”‚[0m
[31mâ”‚[0m              â”‚                  â”‚       â”‚           â”‚ such as comparisons with other services and unrelated     [31mâ”‚[0m
[31mâ”‚[0m              â”‚                  â”‚       â”‚           â”‚ topics. These irrelevant statements significantly         [31mâ”‚[0m
[31mâ”‚[0m              â”‚                  â”‚       â”‚           â”‚ detract from the overall relevance of the response,       [31mâ”‚[0m
[31mâ”‚[0m              â”‚                  â”‚       â”‚           â”‚ preventing a higher score. However, some parts of the     [31mâ”‚[0m
[31mâ”‚[0m              â”‚                  â”‚       â”‚           â”‚ output may still touch on the topic, which is why the     [31mâ”‚[0m
[31mâ”‚[0m              â”‚                  â”‚       â”‚           â”‚ score is not lower.                                       [31mâ”‚[0m
[31mâ”‚[0m                                                                                                                 [31mâ”‚[0m
[31mâ•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯[0m
[38;2;106;0;255mâ•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®[0m
[38;2;106;0;255mâ”‚[0m [1;3mAggregate Metrics[0m[3m                                                                                              [0m [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ”‚[0m [3m                                                                                                               [0m [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ”‚[0m [1;38;2;106;0;255m [0m[1;38;2;106;0;255mMetric                                    [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mAverage Score               [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mPass Rate          [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mTotal      [0m[1;38;2;106;0;255m [0m [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ”‚[0m â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â” [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ”‚[0m  Contextual Relevancy                       â”‚ 0.00                         â”‚ 0.00%               â”‚ 1            [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ”‚[0m  Answer Relevancy                           â”‚ 0.20                         â”‚ 0.00%               â”‚ 2            [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯[0m
```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">â•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®
â”‚ <span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold">ðŸš€ DeepEval Evaluation Results</span>                                                                                  â”‚
â•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯
<span style="color: #800000; text-decoration-color: #800000">â•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>                                                                                                                 <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  <span style="color: #800000; text-decoration-color: #800000; font-weight: bold">âŒ test_case_0</span>                                                                                                 <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”œâ”€â”€ <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">  Input:          </span>  What is MCP                                                                            <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">  Actual Output:  </span>  MCP stands for Managed Cloud Platform, which refers to cloud services that are         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  managed and operated by a third-party provider on behalf of businesses. This allows    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  organizations to leverage cloud computing without having to manage the underlying      <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  infrastructure themselves.                                                             <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â””â”€â”€ <span style="font-style: italic">Metrics                                                                                                  </span>  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>      <span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold">       Status       </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Metric             </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Score           </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Threshold                </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Reason           </span>  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>      â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>                                                                                                                 <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯</span>
<span style="color: #800000; text-decoration-color: #800000">â•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>                                                                                                                 <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  <span style="color: #800000; text-decoration-color: #800000; font-weight: bold">âŒ RAG Application</span>                                                                                             <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”œâ”€â”€ <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">  Input:          </span>  What is MCP                                                                            <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">  Actual Output:  </span>  MCP stands for Managed Cloud Platform, which refers to cloud services that are         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  managed and operated by a third-party provider on behalf of businesses. This allows    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  organizations to leverage cloud computing without having to manage the underlying      <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  infrastructure themselves.                                                             <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â””â”€â”€ <span style="font-style: italic">Metrics                                                                                                  </span>  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>      <span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Status </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Metric               </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Score </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Threshold </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Reason                                              </span>  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>      â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>        <span style="color: #800000; text-decoration-color: #800000; font-weight: bold">FAIL</span>  â”‚ Contextual Relevancy â”‚ 0.00  â”‚ 0.50      â”‚ The score is 0.00 because there are no relevant       <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                      â”‚       â”‚           â”‚ statements in the retrieval context that explain      <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                      â”‚       â”‚           â”‚ what MCP is, and the provided statements are          <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                      â”‚       â”‚           â”‚ completely unrelated, such as 'operationalCopyright   <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                      â”‚       â”‚           â”‚ Â© Descope Inc. All rights reserved.' and a list of    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                      â”‚       â”‚           â”‚ comparisons and services.                             <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>                                                                                                                 <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯</span>
<span style="color: #800000; text-decoration-color: #800000">â•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>                                                                                                                 <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  <span style="color: #800000; text-decoration-color: #800000; font-weight: bold">âŒ retrieve_and_format</span>                                                                                         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”œâ”€â”€ <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">  Input:          </span>  What is MCP                                                                            <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">  Actual Output:  </span>  operationalCopyright Â© Descope Inc. All rights reserved.                               <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>                                                                                         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  operationalCopyright Â© Descope Inc. All rights reserved.                               <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>                                                                                         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  vs Auth0Descope vs Ping IdentityDescope vs Okta CISDescope vs Amazon CognitoDescope    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  vs StytchDescope vs WorkOSDescope vs FronteggApp Use CasesPasswordlessIdentity         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  FederationATO PreventionIdentity OrchestrationAuthentication MethodsSocial             <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  LoginsPasskeysMFABiometrics / WebAuthnMagic LinksSSOOpenID ConnectnOTPOne-Time         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  PasswordsAuthenticator AppsPasswordsDevelopersDocsTutorialsCommunityOpen               <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  SourceResourcesLearning CenterBlogCompanyOur StoryCareersPartnersNewsroomSecurity &amp;    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  ComplianceContact                                                                      <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>                                                                                         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  vs Auth0Descope vs Ping IdentityDescope vs Okta CISDescope vs Amazon CognitoDescope    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  vs StytchDescope vs WorkOSDescope vs FronteggApp Use CasesPasswordlessIdentity         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  FederationATO PreventionIdentity OrchestrationAuthentication MethodsSocial             <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  LoginsPasskeysMFABiometrics / WebAuthnMagic LinksSSOOpenID ConnectnOTPOne-Time         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  PasswordsAuthenticator AppsPasswordsDevelopersDocsTutorialsCommunityOpen               <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  SourceResourcesLearning CenterBlogCompanyOur StoryCareersPartnersNewsroomSecurity &amp;    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  ComplianceContact                                                                      <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â””â”€â”€ <span style="font-style: italic">Metrics                                                                                                  </span>  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>      <span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Status </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Metric           </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Score </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Threshold </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Reason                                                  </span>  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>      â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>        <span style="color: #800000; text-decoration-color: #800000; font-weight: bold">FAIL</span>  â”‚ Answer Relevancy â”‚ 0.00  â”‚ 0.50      â”‚ The score is 0.00 because the output contains numerous    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                  â”‚       â”‚           â”‚ irrelevant statements that do not define or explain       <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                  â”‚       â”‚           â”‚ what MCP is. Each irrelevant statement fails to address   <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                  â”‚       â”‚           â”‚ the core question, leading to a complete lack of          <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                  â”‚       â”‚           â”‚ relevant content.                                         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>                                                                                                                 <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯</span>
<span style="color: #800000; text-decoration-color: #800000">â•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>                                                                                                                 <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  <span style="color: #800000; text-decoration-color: #800000; font-weight: bold">âŒ retrieve_and_format</span>                                                                                         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”œâ”€â”€ <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">  Input:          </span>  What is MCP                                                                            <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">  Actual Output:  </span>  operationalCopyright Â© Descope Inc. All rights reserved.                               <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>                                                                                         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  operationalCopyright Â© Descope Inc. All rights reserved.                               <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>                                                                                         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  vs Auth0Descope vs Ping IdentityDescope vs Okta CISDescope vs Amazon CognitoDescope    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  vs StytchDescope vs WorkOSDescope vs FronteggApp Use CasesPasswordlessIdentity         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  FederationATO PreventionIdentity OrchestrationAuthentication MethodsSocial             <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  LoginsPasskeysMFABiometrics / WebAuthnMagic LinksSSOOpenID ConnectnOTPOne-Time         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  PasswordsAuthenticator AppsPasswordsDevelopersDocsTutorialsCommunityOpen               <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  SourceResourcesLearning CenterBlogCompanyOur StoryCareersPartnersNewsroomSecurity &amp;    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  ComplianceContact                                                                      <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>                                                                                         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  vs Auth0Descope vs Ping IdentityDescope vs Okta CISDescope vs Amazon CognitoDescope    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  vs StytchDescope vs WorkOSDescope vs FronteggApp Use CasesPasswordlessIdentity         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  FederationATO PreventionIdentity OrchestrationAuthentication MethodsSocial             <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  LoginsPasskeysMFABiometrics / WebAuthnMagic LinksSSOOpenID ConnectnOTPOne-Time         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  PasswordsAuthenticator AppsPasswordsDevelopersDocsTutorialsCommunityOpen               <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  SourceResourcesLearning CenterBlogCompanyOur StoryCareersPartnersNewsroomSecurity &amp;    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                  </span>  ComplianceContact                                                                      <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â””â”€â”€ <span style="font-style: italic">Metrics                                                                                                  </span>  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>      <span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Status </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Metric           </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Score </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Threshold </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Reason                                                  </span>  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>      â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>        <span style="color: #800000; text-decoration-color: #800000; font-weight: bold">FAIL</span>  â”‚ Answer Relevancy â”‚ 0.40  â”‚ 0.50      â”‚ The score is 0.40 because there are numerous irrelevant   <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                  â”‚       â”‚           â”‚ statements that do not address the question about MCP,    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                  â”‚       â”‚           â”‚ such as comparisons with other services and unrelated     <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                  â”‚       â”‚           â”‚ topics. These irrelevant statements significantly         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                  â”‚       â”‚           â”‚ detract from the overall relevance of the response,       <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                  â”‚       â”‚           â”‚ preventing a higher score. However, some parts of the     <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                  â”‚       â”‚           â”‚ output may still touch on the topic, which is why the     <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                  â”‚       â”‚           â”‚ score is not lower.                                       <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>                                                                                                                 <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span> <span style="font-weight: bold; font-style: italic">Aggregate Metrics</span><span style="font-style: italic">                                                                                              </span> <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span> <span style="font-style: italic">                                                                                                               </span> <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span> <span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Metric                                     </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Average Score                </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Pass Rate           </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Total       </span> <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span> â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â” <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>  Contextual Relevancy                       â”‚ 0.00                         â”‚ 0.00%               â”‚ 1            <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>  Answer Relevancy                           â”‚ 0.20                         â”‚ 0.00%               â”‚ 2            <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯</span>
</pre>
```

Output type: display_data

```text

```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">
</pre>
```

Output type: display_data

```text

[1;33mâš  WARNING:[0m No hyperparameters logged.
Â» ]8;id=16008054;https://deepeval.com/docs/evaluation-prompts\[1;34mLog hyperparameters[0m]8;;\ to attribute prompts and models to your test runs.

================================================================================
```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">
<span style="color: #808000; text-decoration-color: #808000; font-weight: bold">âš  WARNING:</span> No hyperparameters logged.
Â» <a href="https://deepeval.com/docs/evaluation-prompts" target="_blank"><span style="color: #000080; text-decoration-color: #000080; font-weight: bold">Log hyperparameters</span></a> to attribute prompts and models to your test runs.

================================================================================
</pre>
```

Output type: display_data

```text
[38;2;5;245;141mâœ“[0m Done ðŸŽ‰! View results on 
]8;id=16008057;https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpi7re2c001ipl13ou5mw1hm/test-cases\[4;94mhttps://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpi7re2c001ipl13ou5mw1hm/test-cases[0m]8;;\
```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="color: #05f58d; text-decoration-color: #05f58d">âœ“</span> Done ðŸŽ‰! View results on 
<a href="https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpi7re2c001ipl13ou5mw1hm/test-cases" target="_blank"><span style="color: #0000ff; text-decoration-color: #0000ff; text-decoration: underline">https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpi7re2c001ipl13ou5mw1hm/test-cases</span></a>
</pre>
```

