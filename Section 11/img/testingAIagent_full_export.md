# Complete Technical Walkthrough

This Markdown file is intentionally self-contained. It includes a detailed explanation of `Section 11\img\testingAIagent.ipynb`, followed by a full export of every notebook cell and stored output in the exact order they appear.

## High-Level Purpose

Theme: DeepEval component testing for AI agents.

This notebook demonstrates an AI agent with tools and DeepEval tracing/component testing. It defines observed LLM/tool/agent functions, invokes DuckDuckGo search through a LangChain agent, and evaluates tool-calling behavior with DeepEval ToolCorrectnessMetric.

## Architecture And Workflow

`	ext
User input -> observed AI agent -> LangChain tool-enabled agent -> DuckDuckGo/custom tools -> intermediate tool calls -> DeepEval LLMTestCase -> ToolCorrectnessMetric and trace artifacts
`

The workflow is teaching-oriented: each section introduces a concept, executes a small example, and stores the notebook output so the result can be inspected later without rerunning the notebook.

## Notebook Structure

- Total cells: $cellCount
- Markdown cells: $markdownCount
- Code cells: $codeCount
- Kernel display name: $kernel
- Python version recorded in notebook metadata: $pyver

## Imported Dependencies In This Notebook

- `from deepeval.dataset import Golden, EvaluationDataset`
- `from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric`
- `from deepeval.metrics import ToolCorrectnessMetric`
- `from deepeval.test_case import LLMTestCase`
- `from deepeval.test_case import ToolCall`
- `from deepeval.tracing import (`
- `from langchain.tools import tool`
- `from langchain_classic.agents import initialize_agent, AgentType`
- `from langchain_classic.tools import tool`
- `from langchain_community.tools import DuckDuckGoSearchRun`
- `from langchain_ollama import OllamaEmbeddings, ChatOllama  `

## Local Evaluation Artifacts

A local `.deepeval` artifact folder exists beside this notebook.

Latest DeepEval run summary:

- Test passed: `1`
- Test failed: `0`
- Run duration: `39.52262050000718`
- Evaluation cost: ``
- Metrics:
  - Tool Correctness: scores `[1.0]`, passes `1`, fails `0`

## Cell-By-Cell Inventory

| Cell | Type | Execution | Outputs | What It Does |
|---:|---|---:|---:|---|
| 0 | markdown |  | 0 | Markdown narrative/section marker: ### Test AI Agent ðŸ¤– Tool Calling with DeepEval ðŸ§ª  Testing AI Agent involves testing of the Tools being invoked by an AI Agent. Here, AI Agent will invoke the necessary tools ... |
| 1 | code | 1 | 1 | Code cell. See full source and stored outputs below. Preview: from langchain_ollama import OllamaEmbeddings, ChatOllama   from langchain_classic.tools import tool from langchain_classic.agents import initialize_agent, AgentType from langchain... |
| 2 | code | 2 | 0 | Code cell. See full source and stored outputs below. Preview: from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric from deepeval.test_case import LLMTestCase from deepeval.tracing import (     observe,     update_curr... |
| 3 | code | 3 | 1 | Code cell. See full source and stored outputs below. Preview: @observe(type='llm', model='qwen2.5-coder:7b') def local_llms():     return ChatOllama(         base_url="http://localhost:11434",         model = "qwen2.5-coder:7b",         tempe... |
| 4 | markdown |  | 0 | Markdown narrative/section marker: ### AI Agent with Tools |
| 5 | code | 4 | 0 | Code cell. See full source and stored outputs below. Preview: from langchain.tools import tool   s_tool = DuckDuckGoSearchRun()  @tool @observe(type='tool') def add_numbers(a: int, b: int) -> int:     "Add two numbers and return results."    ... |
| 6 | code | 5 | 4 | Code cell. See full source and stored outputs below. Preview: search_response = main_ai_agent("Who is the current president of USA in 2025, just give the name") add_response = main_ai_agent("What is the sum of 20 and 90") sub_response = main_... |
| 7 | markdown |  | 0 | Markdown narrative/section marker: ### Evaluating AI Agent with DeepEval for Component Testing |
| 8 | code | 6 | 0 | Code cell. See full source and stored outputs below. Preview:  @observe(type="custom", name="RAG Application", metrics=[ContextualRelevancyMetric()]) def rag_application(question):     actual_response = chain.invoke(question)     retrived_con... |
| 9 | code | 7 | 7 | Code cell. See full source and stored outputs below. Preview: from deepeval.dataset import Golden, EvaluationDataset  dataset = EvaluationDataset(goldens=[Golden(input="What is the sum of 20 and 90")])  for golden in dataset.evals_iterator():... |

## Important Implementation Notes

The exact source code, markdown text, warnings, displayed objects, tracebacks, and stored outputs are preserved in the full export below. The inventory above is a guide; the export below is the audit trail.

If a cell uses live services such as Ollama, DuckDuckGo, LangChain Hub, Hugging Face model downloads, RAGAS evaluator calls, or DeepEval/Confident AI, rerunning it can produce different results from the stored output. Live web search and model generation are especially non-deterministic.

Where metrics are used, remember that each metric only measures its own target. A tool-correctness score can pass even when the final answer is weak. A relevancy score can pass even when exact answer completeness is not verified. A RAG metric can fail because retrieved context is noisy even if some useful evidence is present.

## Improvement Opportunities

Use deterministic model settings for reproducible tests, capture all required outputs in structured test cases, prefer stable/mocked external tools for tests, and keep metric choice aligned with the behavior being evaluated. For RAG notebooks, clean source documents before chunking and make retriever settings explicit. For agent notebooks, capture every intermediate tool call instead of only the first one.

## Full Notebook Export

# testingAIagent.ipynb - Full Notebook Export

Source notebook: `Section 11/img/testingAIagent.ipynb`

## Cell 0 - markdown

### Test AI Agent ðŸ¤– Tool Calling with DeepEval ðŸ§ª

Testing AI Agent involves testing of the Tools being invoked by an AI Agent. Here, AI Agent will invoke the necessary tools based on the given input and respond with the help of the tools being bounded with the AI Agent


![AI Agent](AIAGent.png)

## Cell 1 - code

```python
from langchain_ollama import OllamaEmbeddings, ChatOllama  
from langchain_classic.tools import tool
from langchain_classic.agents import initialize_agent, AgentType
from langchain_community.tools import DuckDuckGoSearchRun
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import ToolCall
```

### Outputs

Output type: stream

Name: stderr

```text
c:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\tqdm\auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
  from .autonotebook import tqdm as notebook_tqdm
```

## Cell 2 - code

```python
from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval.tracing import (
    observe,
    update_current_span,
    update_retriever_span
)
```

## Cell 3 - code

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
[4;94mes/9aa7442a-3f00-43d1-8cce-4668c0aeb8da[0m 
To disable dev logging, set [33mCONFIDENT_TRACE_VERBOSE[0m=[1;36m0[0m as an environment 
variable.
```

## Cell 4 - markdown

### AI Agent with Tools

## Cell 5 - code

```python
from langchain.tools import tool


s_tool = DuckDuckGoSearchRun()

@tool
@observe(type='tool')
def add_numbers(a: int, b: int) -> int:
    "Add two numbers and return results."
    result = int(a) + int(b)
    return f"The sum of {a} and {b} is {result}"

@tool
@observe(type='tool')
def subtract_numbers(a: int, b: int) -> int:
    "Subtract two numbers and return results."
    result = int(a) - int(b)
    return f"The difference of {a} and {b} is {result}"

@tool
@observe(type='tool')
def search_tool(query):
    "Tool to search online for the given query and return results"
    return s_tool.run(query)

tools = [add_numbers, subtract_numbers, search_tool]


@observe(type='agent', available_tools=["add_numbers", "subtract_numbers", "search_tool"], metrics=[ToolCorrectnessMetric()])
def main_ai_agent(query):
    agent = initialize_agent(
        tools= tools,
        llm=llm,
        agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
        verbose=False,
        return_intermediate_steps=True
    )
    
    response = agent.invoke(query)
    
    update_current_span(
        test_case=LLMTestCase(
            input=query,
            tools_called=[ToolCall(name="add_numbers")],
            expected_tools=[ToolCall(name="add_numbers")],
            actual_output=response['output']
        )
    )
    
    return response
```

## Cell 6 - code

```python
search_response = main_ai_agent("Who is the current president of USA in 2025, just give the name")
add_response = main_ai_agent("What is the sum of 20 and 90")
sub_response = main_ai_agent("What is the subtract of 100 with 50")
```

### Outputs

Output type: stream

Name: stderr

```text
C:\Users\SwapnilRChhabilwad\AppData\Local\Temp\ipykernel_35668\2710290335.py:31: LangChainDeprecationWarning: Use `langchain.agents.create_agent` for new applications. It provides a more flexible agent factory with middleware support, structured output, and integration with LangGraph for persistence, streaming, and human-in-the-loop workflows. Migration guide: https://docs.langchain.com/oss/python/migrate/langchain-v1
  agent = initialize_agent(
```

Output type: display_data

```text
[1;2m[[0m[2mConfident AI Trace Log[0m[1;2m][0m  [32mSuccessfully posted trace [0m[1;32m([0m[1;32m0[0m[32m traces remaining in queue, [0m[1;32m1[0m[32m in flight[0m[1;32m)[0m: 
[4;94mhttps://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/observatory/traces/50e4151c-3718-458f-a744-969b533f5[0m
[4;94m46d[0m 
To disable dev logging, set [33mCONFIDENT_TRACE_VERBOSE[0m=[1;36m0[0m as an environment variable.
```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="color: #7f7f7f; text-decoration-color: #7f7f7f; font-weight: bold">[</span><span style="color: #7f7f7f; text-decoration-color: #7f7f7f">Confident AI Trace Log</span><span style="color: #7f7f7f; text-decoration-color: #7f7f7f; font-weight: bold">]</span>  <span style="color: #008000; text-decoration-color: #008000">Successfully posted trace </span><span style="color: #008000; text-decoration-color: #008000; font-weight: bold">(</span><span style="color: #008000; text-decoration-color: #008000; font-weight: bold">0</span><span style="color: #008000; text-decoration-color: #008000"> traces remaining in queue, </span><span style="color: #008000; text-decoration-color: #008000; font-weight: bold">1</span><span style="color: #008000; text-decoration-color: #008000"> in flight</span><span style="color: #008000; text-decoration-color: #008000; font-weight: bold">)</span>: 
<span style="color: #0000ff; text-decoration-color: #0000ff; text-decoration: underline">https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/observatory/traces/50e4151c-3718-458f-a744-969b533f5</span>
<span style="color: #0000ff; text-decoration-color: #0000ff; text-decoration: underline">46d</span> 
To disable dev logging, set <span style="color: #808000; text-decoration-color: #808000">CONFIDENT_TRACE_VERBOSE</span>=<span style="color: #008080; text-decoration-color: #008080; font-weight: bold">0</span> as an environment variable.
</pre>
```

Output type: display_data

```text
[1;2m[[0m[2mConfident AI Trace Log[0m[1;2m][0m  [32mSuccessfully posted trace [0m[1;32m([0m[1;32m0[0m[32m traces remaining in queue, [0m[1;32m1[0m[32m in flight[0m[1;32m)[0m: 
[4;94mhttps://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/observatory/traces/304faf4e-1859-4cfc-b099-6b4207ebd[0m
[4;94ma41[0m 
To disable dev logging, set [33mCONFIDENT_TRACE_VERBOSE[0m=[1;36m0[0m as an environment variable.
```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="color: #7f7f7f; text-decoration-color: #7f7f7f; font-weight: bold">[</span><span style="color: #7f7f7f; text-decoration-color: #7f7f7f">Confident AI Trace Log</span><span style="color: #7f7f7f; text-decoration-color: #7f7f7f; font-weight: bold">]</span>  <span style="color: #008000; text-decoration-color: #008000">Successfully posted trace </span><span style="color: #008000; text-decoration-color: #008000; font-weight: bold">(</span><span style="color: #008000; text-decoration-color: #008000; font-weight: bold">0</span><span style="color: #008000; text-decoration-color: #008000"> traces remaining in queue, </span><span style="color: #008000; text-decoration-color: #008000; font-weight: bold">1</span><span style="color: #008000; text-decoration-color: #008000"> in flight</span><span style="color: #008000; text-decoration-color: #008000; font-weight: bold">)</span>: 
<span style="color: #0000ff; text-decoration-color: #0000ff; text-decoration: underline">https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/observatory/traces/304faf4e-1859-4cfc-b099-6b4207ebd</span>
<span style="color: #0000ff; text-decoration-color: #0000ff; text-decoration: underline">a41</span> 
To disable dev logging, set <span style="color: #808000; text-decoration-color: #808000">CONFIDENT_TRACE_VERBOSE</span>=<span style="color: #008080; text-decoration-color: #008080; font-weight: bold">0</span> as an environment variable.
</pre>
```

Output type: stream

Name: stdout

```text
[1;2m[[0m[2mConfident AI Trace Log[0m[1;2m][0m  [32mSuccessfully posted trace [0m[1;32m([0m[1;32m0[0m[32m traces remaining in [0m
[32mqueue, [0m[1;32m1[0m[32m in flight[0m[1;32m)[0m: 
[4;94mhttps://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/observatory/trac[0m
[4;94mes/3ab1440a-9772-4dcb-8426-9230dae7fc5b[0m 
To disable dev logging, set [33mCONFIDENT_TRACE_VERBOSE[0m=[1;36m0[0m as an environment 
variable.
```

## Cell 7 - markdown

### Evaluating AI Agent with DeepEval for Component Testing

## Cell 8 - code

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

## Cell 9 - code

```python
from deepeval.dataset import Golden, EvaluationDataset

dataset = EvaluationDataset(goldens=[Golden(input="What is the sum of 20 and 90")])

for golden in dataset.evals_iterator():
    main_ai_agent(golden.input)
```

### Outputs

Output type: display_data

```text
c:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\rich\live.py:260: UserWarning: install 
"ipywidgets" for Jupyter support
  warnings.warn('install "ipywidgets" for Jupyter support')
```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">c:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\rich\live.py:260: UserWarning: install 
"ipywidgets" for Jupyter support
  warnings.warn('install "ipywidgets" for Jupyter support')
</pre>
```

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
[38;2;25;227;160mâ•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®[0m
[38;2;25;227;160mâ”‚[0m [1;38;2;25;227;160mâœ… test_case_0 (Passed 0 metrics)[0m                                                                               [38;2;25;227;160mâ”‚[0m
[38;2;25;227;160mâ•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯[0m
[31mâ•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®[0m
[31mâ”‚[0m                                                                                                                 [31mâ”‚[0m
[31mâ”‚[0m  [1;31mâŒ main_ai_agent[0m                                                                                               [31mâ”‚[0m
[31mâ”‚[0m  â”œâ”€â”€ [1;36m  [0m[1;36mInput:        [0m[1;36m  [0m  What is the sum of 20 and 90                                                           [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m  [0m[1;36mActual Output:[0m[1;36m  [0m  The sum of 20 and 90 is 110.                                                           [31mâ”‚[0m
[31mâ”‚[0m  â””â”€â”€ [3mMetrics                                                                                                  [0m  [31mâ”‚[0m
[31mâ”‚[0m      [1;38;2;106;0;255m [0m[1;38;2;106;0;255mStatus [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mMetric            [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mScore [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mThreshold [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mReason                                            [0m[1;38;2;106;0;255m [0m  [31mâ”‚[0m
[31mâ”‚[0m      â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”  [31mâ”‚[0m
[31mâ”‚[0m        [1;32mPASS[0m   â”‚ Tool Correctness   â”‚ 1.00   â”‚ 0.50       â”‚ [                                                    [31mâ”‚[0m
[31mâ”‚[0m               â”‚                    â”‚        â”‚            â”‚          Tool Calling Reason: All expected tools     [31mâ”‚[0m
[31mâ”‚[0m               â”‚                    â”‚        â”‚            â”‚ ['a...                                               [31mâ”‚[0m
[31mâ”‚[0m                                                                                                                 [31mâ”‚[0m
[31mâ•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯[0m
[38;2;106;0;255mâ•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®[0m
[38;2;106;0;255mâ”‚[0m [1;3mAggregate Metrics[0m[3m                                                                                              [0m [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ”‚[0m [3m                                                                                                               [0m [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ”‚[0m [1;38;2;106;0;255m [0m[1;38;2;106;0;255mMetric                               [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mAverage Score                 [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mPass Rate            [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mTotal       [0m[1;38;2;106;0;255m [0m [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ”‚[0m â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â” [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ”‚[0m  Tool Correctness                      â”‚ 1.00                           â”‚ 100.00%               â”‚ 1             [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯[0m
```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">â•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®
â”‚ <span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold">ðŸš€ DeepEval Evaluation Results</span>                                                                                  â”‚
â•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯
<span style="color: #19e3a0; text-decoration-color: #19e3a0">â•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®</span>
<span style="color: #19e3a0; text-decoration-color: #19e3a0">â”‚</span> <span style="color: #19e3a0; text-decoration-color: #19e3a0; font-weight: bold">âœ… test_case_0 (Passed 0 metrics)</span>                                                                               <span style="color: #19e3a0; text-decoration-color: #19e3a0">â”‚</span>
<span style="color: #19e3a0; text-decoration-color: #19e3a0">â•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯</span>
<span style="color: #800000; text-decoration-color: #800000">â•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>                                                                                                                 <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  <span style="color: #800000; text-decoration-color: #800000; font-weight: bold">âŒ main_ai_agent</span>                                                                                               <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”œâ”€â”€ <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">  Input:          </span>  What is the sum of 20 and 90                                                           <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">  Actual Output:  </span>  The sum of 20 and 90 is 110.                                                           <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â””â”€â”€ <span style="font-style: italic">Metrics                                                                                                  </span>  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>      <span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Status  </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Metric             </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Score  </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Threshold  </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Reason                                             </span>  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>      â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>        <span style="color: #008000; text-decoration-color: #008000; font-weight: bold">PASS</span>   â”‚ Tool Correctness   â”‚ 1.00   â”‚ 0.50       â”‚ [                                                    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>               â”‚                    â”‚        â”‚            â”‚          Tool Calling Reason: All expected tools     <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>               â”‚                    â”‚        â”‚            â”‚ ['a...                                               <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>                                                                                                                 <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span> <span style="font-weight: bold; font-style: italic">Aggregate Metrics</span><span style="font-style: italic">                                                                                              </span> <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span> <span style="font-style: italic">                                                                                                               </span> <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span> <span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Metric                                </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Average Score                  </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Pass Rate             </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Total        </span> <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span> â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â” <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>  Tool Correctness                      â”‚ 1.00                           â”‚ 100.00%               â”‚ 1             <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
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
Â» ]8;id=12221348;https://deepeval.com/docs/evaluation-prompts\[1;34mLog hyperparameters[0m]8;;\ to attribute prompts and models to your test runs.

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
]8;id=12221351;https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpic6vwa0025p21399c857b3/test-cases\[4;94mhttps://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpic6vwa0025p21399c857b3/test-cases[0m]8;;\
```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="color: #05f58d; text-decoration-color: #05f58d">âœ“</span> Done ðŸŽ‰! View results on 
<a href="https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpic6vwa0025p21399c857b3/test-cases" target="_blank"><span style="color: #0000ff; text-decoration-color: #0000ff; text-decoration: underline">https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpic6vwa0025p21399c857b3/test-cases</span></a>
</pre>
```

