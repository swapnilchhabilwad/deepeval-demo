# Complete Technical Walkthrough

This Markdown file is intentionally self-contained. It includes a detailed explanation of `TestingAIagent.ipynb`, followed by a full export of every notebook cell and stored output in the exact order they appear.

## High-Level Purpose

`TestingAIagent.ipynb` demonstrates how to build and test a LangChain AI agent that can call tools. The notebook gives a local Ollama chat model access to three tools: an addition tool, a subtraction tool, and a DuckDuckGo web-search tool. It then invokes the agent, captures which tool was called, wraps the result in DeepEval `LLMTestCase` objects, and evaluates whether the expected tools were invoked.

The practical testing objective is not primarily answer correctness. The core question is: when the agent receives a user request, does it choose the right tool?

The architecture is:

```text
User input
  -> LangChain AgentExecutor
  -> tool-calling agent prompt from LangChain Hub
  -> local ChatOllama model
  -> selected tool call
  -> tool observation
  -> final agent response
  -> DeepEval LLMTestCase
  -> ToolCorrectnessMetric
```

## Notebook Objectives

The notebook has five main objectives:

1. Configure a local LLM through Ollama.
2. Define tools that an AI agent can invoke.
3. Build a LangChain tool-calling agent.
4. Run the agent on arithmetic and current-information questions.
5. Evaluate whether the agent called the expected tools using DeepEval.

## End-To-End Data Flow

The notebook starts with a `ChatOllama` model configured to call a local Ollama server at `http://localhost:11434`. Then it defines Python functions and turns them into LangChain tools with the `@tool` decorator. It also instantiates `DuckDuckGoSearchRun` as a web-search tool.

The tools are combined into a list and passed to `create_tool_calling_agent()`, along with a tool-calling prompt pulled from LangChain Hub. `AgentExecutor` wraps the agent and tools, manages the agent execution loop, and returns intermediate tool-call steps.

For evaluation, the notebook defines `test_data`, where each item includes an input question, an expected answer, and the expected tool call. The notebook invokes the agent for each input, extracts the first tool name from `result["intermediate_steps"]`, creates a DeepEval `LLMTestCase`, and then measures it with `ToolCorrectnessMetric`.

## Cell-By-Cell Explanation

### Cell 0 - Markdown

This cell introduces the notebook as a DeepEval AI-agent tool-calling test. It explains that testing an AI agent involves checking which tools the agent invokes for a given input. It also displays `img/AIAGent.png`, a diagram related to AI agents.

### Cell 1 - LLM Configuration

This cell imports `ChatOllama` and configures a local chat model:

```python
llm = ChatOllama(
    base_url="http://localhost:11434",
    model="llama3.2:latest",
    temperature=0.5,
    max_tokens=250
)
```

`base_url` assumes a local Ollama server is running on port `11434`.

`model="llama3.2:latest"` assumes the Llama 3.2 model is installed locally in Ollama.

`temperature=0.5` allows moderate creativity while keeping responses fairly stable.

`max_tokens=250` limits generated output length.

The hidden dependency is that Ollama must be running and the requested model must already be available.

### Cell 2 - Markdown

This heading introduces the agent-with-tools section.

### Cell 3 - Agent And Tool Setup

This cell imports the LangChain agent and tool-building components.

`tool` is a decorator that converts ordinary Python functions into LangChain tools. Tool docstrings become descriptions that the LLM uses to decide when to call each tool.

`create_tool_calling_agent` builds an agent capable of choosing and calling tools.

`AgentExecutor` runs the agent loop, executes selected tools, collects observations, and returns the final answer.

`hub` pulls a reusable prompt from LangChain Hub.

`DuckDuckGoSearchRun` provides web search as a LangChain tool.

The notebook defines three tools:

`search_tool = DuckDuckGoSearchRun()` creates the DuckDuckGo search tool. Its tool name appears as `duckduckgo_search` in the stored outputs.

`add_numbers(a: int, b: int) -> int` returns `a + b`. It is decorated with `@tool`, so the agent can invoke it.

`subtract_numbers(a: int, b: int) -> int` returns `a - b`. It is also decorated with `@tool`.

`tools = [add_numbers, subtract_numbers, search_tool]` gives the agent access to all three tools.

`prompt = hub.pull("hwchase17/openai-tools-agent")` downloads a standardized tool-calling prompt from LangChain Hub. This caused a stored warning that a LangSmith API key was missing, because hosted LangSmith access was attempted without a configured key. The prompt was still available to the notebook execution.

`agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)` creates the agent logic.

`agent_executor = AgentExecutor(..., verbose=True, return_intermediate_steps=True)` creates the runtime wrapper. `verbose=True` prints tool invocation logs. `return_intermediate_steps=True` is important because the notebook later inspects those intermediate steps to identify the actual tool called.

### Cell 4 - Manual Agent Invocation

This cell invokes the agent with:

```text
Who is the current president of USA in 2025? Just give the name.
```

The agent invokes `duckduckgo_search` with query `current president of USA 2025`.

The stored search result is poor: it returns content about electric current and weather rather than the US president. The final model answer says it cannot provide future information because its knowledge cutoff is December 2023.

This demonstrates an important agent-testing lesson: a tool can be selected correctly while the final answer can still be wrong if the tool observation is bad, the search query is weak, or the model fails to use available evidence correctly.

Stored warnings include:

- `StdOutCallbackHandler.on_chain_start` callback error.
- `duckduckgo_search` package renamed to `ddgs`.
- DuckDuckGo `backend='api'` deprecated, using `backend='auto'`.

### Cell 5 - Markdown

This heading introduces DeepEval testing for the AI agent.

### Cell 6 - Test Data

This cell imports `ToolCall` from DeepEval and defines `test_data`.

The first test asks:

```text
What is the sum of 20 and 40
```

Expected answer is `60`, and expected tool is `add_numbers`.

The second test asks:

```text
Who is the president of USA in 2025, just give me the name
```

Expected answer is `Donald Trump`, and expected tool is `duckduckgo_search`.

Important implementation detail: although `expected_output` is defined in `test_data`, it is not passed into the final `LLMTestCase` objects in Cell 8. Therefore, the final DeepEval metric in this notebook evaluates tool correctness, not answer correctness.

### Cell 7 - Expected Tool Sanity Check

This cell displays `test_data[0]['tool_called']`. It confirms that the first expected tool is represented as:

```text
ToolCall(name="add_numbers")
```

### Cell 8 - Creating DeepEval Test Cases

This cell imports `LLMTestCase`, `ToolCall`, and `ToolCorrectnessMetric`.

It initializes `test_cases = []` and loops over each raw testcase.

For each testcase, it runs:

```python
result = agent_executor.invoke({"input": testcase["input"]})
```

Then it extracts:

```python
response = result["output"]
```

To find the tool used, it reads the first intermediate step:

```python
if result["intermediate_steps"]:
    action, observation = result["intermediate_steps"][0]
    tool_name = action.tool
```

This only captures the first tool call. If an agent calls multiple tools, this implementation would ignore all later tool calls.

The test case is then created with:

```python
LLMTestCase(
    input=testcase["input"],
    actual_output=response,
    tools_called=[ToolCall(name=tool_name)] if tool_name else [],
    expected_tools=testcase["tool_called"]
)
```

Notice that `expected_output` from the original `test_data` is not included.

Stored output shows the first query calls `add_numbers` and returns `The sum of 20 and 40 is 60.` The second query calls `duckduckgo_search` but returns an unhelpful answer saying it does not know the future.

### Cell 9 - Test Case Display

This cell displays the compiled DeepEval `LLMTestCase` objects.

The first test case has:

- `input='What is the sum of 20 and 40'`
- `actual_output='The sum of 20 and 40 is 60.'`
- `tools_called=[ToolCall(name="add_numbers")]`
- `expected_tools=[ToolCall(name="add_numbers")]`

The second test case has:

- `input='Who is the president of USA in 2025, just give me the name'`
- an actual output saying the model cannot answer future events
- `tools_called=[ToolCall(name="duckduckgo_search")]`
- `expected_tools=[ToolCall(name="duckduckgo_search")]`

Both have `expected_output=None` because the notebook never passed expected answer text into the `LLMTestCase` constructor.

### Cell 10 - Tool Correctness Evaluation

This cell creates:

```python
metrics = ToolCorrectnessMetric()
```

Then it loops over each test case and calls:

```python
metrics.measure(test_case=testcase)
```

It prints:

- `metrics.score`
- `metrics.reason`
- `metrics.expected_tools`

Both test cases score `1.0` because the actual tool called matches the expected tool.

The printed reason says all expected tools were called and order was not considered. It also says no available tools were provided to assess tool selection criteria. This is because the metric receives expected and actual tools, but not the full set of available tools for a richer selection-quality assessment.

## Evaluation Results

The notebook does not store a `.latest_run_full.json` file in `Section 5/.deepeval/`. The local `.deepeval` folder only contains telemetry for this notebook. The visible notebook outputs are therefore the primary evaluation record.

Stored visible metric results:

```text
Test case 1 score: 1.0
Reason: All expected tools ['add_numbers'] were called (order not considered).

Test case 2 score: 1.0
Reason: All expected tools ['duckduckgo_search'] were called (order not considered).
```

The important nuance is that tool correctness passed even though the second final answer was not useful. This is because the selected metric checks whether the expected tool was called, not whether the final answer is factually correct.

## DeepEval Concepts Demonstrated

`ToolCall` models a tool invocation by name.

`LLMTestCase` packages the agent input, actual output, tools called, and expected tools.

`ToolCorrectnessMetric` compares `tools_called` against `expected_tools`. It can give a high score when the correct tool is called, even if the tool result or final answer is poor.

This notebook focuses on agent tool-call behavior, not RAG retrieval quality or factual answer grading.

## LangChain Concepts Demonstrated

`@tool` turns Python functions into structured tools available to an agent.

Tool descriptions come from function docstrings, so clear docstrings matter.

`DuckDuckGoSearchRun` adds an external web-search action.

`hub.pull()` pulls a prompt template from LangChain Hub.

`create_tool_calling_agent()` combines the model, tools, and prompt into an agent runnable.

`AgentExecutor` orchestrates the agent loop and tool execution.

`return_intermediate_steps=True` is essential for evaluation because it exposes the tool calls that happened during execution.

## Dependencies Actually Used

The notebook actually uses these packages:

`langchain-ollama`: connects LangChain to the local Ollama chat model.

`ollama`: underlying local model client used by `langchain-ollama`.

`langchain`: provides `hub`, `tool`, and agent APIs.

`langchain-core`: underlying Runnable, tool, and message abstractions used by LangChain.

`langchain-community`: provides `DuckDuckGoSearchRun`.

`duckduckgo_search` / `ddgs`: used indirectly by DuckDuckGo search. The notebook warns that `duckduckgo_search` has been renamed to `ddgs`.

`deepeval`: provides `ToolCall`, `LLMTestCase`, and `ToolCorrectnessMetric`.

`rich`: used by DeepEval display output.

`python-dotenv` and `openai` are installed and used by DeepEval in the broader environment, but this notebook's visible metric does not require an evaluator LLM in the way answer-quality metrics do.

The notebook metadata shows:

```text
Python version: 3.12.4
Kernel display name: venv1
```

Inspected installed versions include:

```text
langchain==1.3.1
langchain-core==1.4.0
langchain-ollama==1.1.0
deepeval==4.0.3
openai==2.36.0
ollama==0.6.2
python-dotenv==1.2.2
rich==14.3.4
```

## External Services And Integrations

Local Ollama server:

```text
http://localhost:11434
```

Local chat model:

```text
llama3.2:latest
```

LangChain Hub prompt:

```text
hwchase17/openai-tools-agent
```

DuckDuckGo search through LangChain Community:

```text
duckduckgo_search
```

LangSmith warning appears because hosted LangSmith API access expected an API key when pulling/using hosted resources.

## Warnings And Issues

`LangSmithMissingAPIKeyWarning`: a LangSmith API key was not configured. The notebook still proceeded, but hosted LangSmith tracing or hosted API features may not work fully.

`StdOutCallbackHandler.on_chain_start` callback error: verbose callback rendering encountered an internal `NoneType` issue. It did not stop execution.

`duckduckgo_search` renamed to `ddgs`: update dependencies and imports to the newer package path when possible.

`backend='api' is deprecated`: DuckDuckGo search backend behavior changed; future versions may require updates.

`ipywidgets` warning: install `ipywidgets` for richer Jupyter display support.

The second test demonstrates a weak final answer, yet it still gets a perfect tool-correctness score. This is not a DeepEval bug; it means the selected metric only answers the question, "Was the expected tool called?"

The notebook only records the first intermediate tool call. Multi-tool agent runs would be underreported.

`expected_output` is defined in `test_data` but ignored when creating `LLMTestCase` objects.

The arithmetic tool receives arguments as strings in the stored tool invocation (`'20'`, `'40'`) even though the function hints are integers. LangChain/tool parsing still produced a valid result, but stricter validation would be safer.

## Improvement Opportunities

Pass `expected_output` into `LLMTestCase` if answer correctness should also be evaluated.

Add an answer-quality metric in addition to `ToolCorrectnessMetric`.

Capture all intermediate tool calls, not just the first one.

Pass available tools to the metric if supported, so tool selection can be judged more deeply.

Use a more reliable search API for deterministic tests instead of live DuckDuckGo search.

Mock the search tool for repeatable evaluation.

Use lower temperature for deterministic agent tests.

Add negative tests where the agent should not call a tool.

Update DuckDuckGo dependency usage to `ddgs`.

Configure LangSmith intentionally if tracing is desired, or disable hosted tracing warnings if it is not.

## Full Notebook Export

# TestingAIagent.ipynb - Full Notebook Export

Source notebook: Section 5/TestingAIagent.ipynb

## Cell 0 - markdown

### Test AI Agent ðŸ¤– Tool Calling with DeepEval ðŸ§ª

Testing AI Agent involves testing of the Tools being invoked by an AI Agent. Here, AI Agent will invoke the necessary tools based on the given input and respond with the help of the tools being bounded with the AI Agent


<img src="./img/AIAGent.png" width="800" height="400" style="display: block; margin: auto;">

## Cell 1 - code

```python
from langchain_ollama import ChatOllama  # Import ChatOllama class to interface with local models served via Ollama
    
llm = ChatOllama(  # Instantiate ChatOllama connection
    base_url="http://localhost:11434",  # Provide the standard port where the Ollama server is hosted locally
    model="llama3.2:latest",   # or just "llama3.2"  # Load the llama3.2 model for general text generation
    temperature=0.5,  # Control response randomness to make summaries consistent and precise
    max_tokens=250  # Limit output generation to 250 tokens per invoke call
)  # Close the ChatOllama instantiation
```

## Cell 2 - markdown

### AI Agent with tools.

## Cell 3 - code

```python
from langchain.tools import tool  # Import tool decorator to programmatically convert python functions into agent tools
from langchain.agents import create_tool_calling_agent, AgentExecutor  # Import agent builders and execution runners
from langchain import hub  # Import hub wrapper to download prompt templates dynamically
from langchain_community.tools import DuckDuckGoSearchRun  # Import duckduckgo search tool for web queries

# Search tool
search_tool = DuckDuckGoSearchRun()  # Instantiate DuckDuckGo search tool to search the internet

# Custom tools
@tool  # Decorator to register add_numbers function as an agent tool
def add_numbers(a: int, b: int) -> int:  # Define a simple addition tool
    """Add two numbers and return the result."""  # Document string serves as the description used by the agent to decide when to call the tool
    return a + b  # Return result

@tool  # Decorator to register subtract_numbers function as an agent tool
def subtract_numbers(a: int, b: int) -> int:  # Define a simple subtraction tool
    """Subtract two numbers and return the result."""  # Document string used by the agent to understand subtraction capabilities
    return a - b  # Return result

tools = [add_numbers, subtract_numbers, search_tool]  # Assemble the list of registered tools available to the AI agent

# Prompt for tool-calling agents
prompt = hub.pull("hwchase17/openai-tools-agent")  # Download a standardized tool-calling prompt template from LangChain Hub

# Create agent
agent = create_tool_calling_agent(  # Build a tool calling agent
    llm=llm,  # Pass the local llama chat model
    tools=tools,  # Pass the list of registered tools
    prompt=prompt  # Pass the downloaded prompt template
)  # Close agent construction

# Create executor
agent_executor = AgentExecutor(  # Instantiate the AgentExecutor wrapper to manage agent actions and loops
    agent=agent,  # Pass the compiled tool-calling agent
    tools=tools,  # Pass the list of registered tools
    verbose=True,  # Enable detailed logging in console showing intermediate steps and tool invocations
    return_intermediate_steps=True  # Ensure that the intermediate tool calls and responses are returned in the final output dict
)  # Close AgentExecutor instantiation
```

### Outputs

Output type: stream

Name: stderr

```text
c:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\langsmith\client.py:241: LangSmithMissingAPIKeyWarning: API key must be provided when using hosted LangSmith API
  warnings.warn(
```

## Cell 4 - code

```python
response = agent_executor.invoke(  # Query the agent executor to run the agent pipeline
    {"input": "Who is the current president of USA in 2025? Just give the name."}
)  # Close invoke call

print(response["output"])  # Print the final output text parsed by the agent
```

### Outputs

Output type: stream

Name: stderr

```text
Error in StdOutCallbackHandler.on_chain_start callback: AttributeError("'NoneType' object has no attribute 'get'")
```

Output type: stream

Name: stdout

```text
[32;1m[1;3m
Invoking: `duckduckgo_search` with `{'query': 'current president of USA 2025'}`


[0m
```

Output type: stream

Name: stderr

```text
c:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\langchain_community\utilities\duckduckgo_search.py:61: RuntimeWarning: This package (`duckduckgo_search`) has been renamed to `ddgs`! Use `pip install ddgs` instead.
  with DDGS() as ddgs:
c:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\langchain_community\utilities\duckduckgo_search.py:62: UserWarning: backend='api' is deprecated, using backend='auto'
  ddgs_gen = ddgs.text(
```

Output type: stream

Name: stdout

```text
[38;5;200m[1;3mIn the International System of Units (SI), electric current is expressed in units of ampere (sometimes called an "amp", symbol A), which is equivalent to one coulomb per second. Electric current (I) is defined as the flow of electric charge. Current electricity is basic for understanding circuits, resistance, power, and other electrical phenomena. Conventional current is the hypothetical â€¦ Check current conditions in Ahmedabad, Gujarat, India with radar, hourly, and more. May 9, 2021 Â· Electric current is defined as a stream of charged particlesâ€”like electrons or ionsâ€”moving through a conductor or space. It measures how fast electric charge flows through a medium over time. â€¦ Feb 13, 2026 Â· Electric current is the rate of flow of electric charge through the cross-section of a conductor when a potential difference is applied across its ends. The flow of charge is mainly due to the â€¦[0m[32;1m[1;3mI can't provide information about future events or individuals that have not yet occurred. My knowledge cutoff is December 2023, and I do not have the ability to predict the future or know who will be the President of the United States in 2025. Is there anything else I can help you with?[0m

[1m> Finished chain.[0m
I can't provide information about future events or individuals that have not yet occurred. My knowledge cutoff is December 2023, and I do not have the ability to predict the future or know who will be the President of the United States in 2025. Is there anything else I can help you with?
```

## Cell 5 - markdown

### Testing AI Agent with Deepeval.

## Cell 6 - code

```python
from deepeval.test_case import ToolCall  # Import ToolCall class to model expected tool invocations

test_data = [  # Define list of raw agent test data dictionaries containing queries, answers, and expected tools
    {  # Start first dictionary
        "input": "What is the sum of 20 and 40",  # Input addition query
        "expected_output": "60",  # Expected arithmetic answer
        "tool_called": [  # Pass list of expected tool calls
            ToolCall(name = "add_numbers")  # The add_numbers tool should be executed
        ]  # Close list of expected tool calls
    },  # End first dictionary
     {  # Start second dictionary
        "input": "Who is the president of USA in 2025, just give me the name",  # Input search query
        "expected_output": "Donald Trump",  # Expected search answer
        "tool_called": [  # Pass list of expected tool calls
            ToolCall(name = "duckduckgo_search")  # The duckduckgo_search tool should be executed
        ]  # Close list of expected tool calls
    }
]  # Close test data list
test_data  # Display the raw test data in the notebook
```

### Outputs

Output type: execute_result

```text
[{'input': 'What is the sum of 20 and 40',
  'expected_output': '60',
  'tool_called': [ToolCall(
       name="add_numbers"
   )]},
 {'input': 'Who is the president of USA in 2025, just give me the name',
  'expected_output': 'Donald Trump',
  'tool_called': [ToolCall(
       name="duckduckgo_search"
   )]}]
```

## Cell 7 - code

```python
test_data[0]['tool_called']  # Print the expected tool calls of the first test case to confirm structure in the notebook
```

### Outputs

Output type: execute_result

```text
[ToolCall(
     name="add_numbers"
 )]
```

## Cell 8 - code

```python
from deepeval.test_case import LLMTestCase, ToolCall  # Import LLMTestCase and ToolCall classes to package agent evaluations
from deepeval.metrics import ToolCorrectnessMetric  # Import ToolCorrectnessMetric to score how well an agent selects and uses tools

test_cases = []  # Initialize empty list to accumulate executable agent test cases

for testcase in test_data:  # Loop through the list of raw test data dictionaries
    # Run the agent
    result = agent_executor.invoke({"input": testcase["input"]})  # Invoke the AgentExecutor dynamically for each test input

    # Get final output
    response = result["output"]  # Extract the agent's parsed final textual output response

    # Extract tool used
    tool_name = None  # Initialize tool_name as None
    if result["intermediate_steps"]:
        action, observation = result["intermediate_steps"][0]
        tool_name = action.tool

    # Create DeepEval test case
    test_case = LLMTestCase(  # Construct an LLMTestCase matching agent behaviors
        input=testcase["input"],
        actual_output=response,
        tools_called=[ToolCall(name=tool_name)] if tool_name else [],
        expected_tools=testcase["tool_called"]
    )  # Close LLMTestCase instantiation

    test_cases.append(test_case)  # Append the created test case to our list
```

### Outputs

Output type: stream

Name: stderr

```text
Error in StdOutCallbackHandler.on_chain_start callback: AttributeError("'NoneType' object has no attribute 'get'")
```

Output type: stream

Name: stdout

```text
[32;1m[1;3m
Invoking: `add_numbers` with `{'a': '20', 'b': '40'}`


[0m[36;1m[1;3m60[0m
```

Output type: stream

Name: stderr

```text
Error in StdOutCallbackHandler.on_chain_start callback: AttributeError("'NoneType' object has no attribute 'get'")
```

Output type: stream

Name: stdout

```text
[32;1m[1;3mThe sum of 20 and 40 is 60.[0m

[1m> Finished chain.[0m
[32;1m[1;3m
Invoking: `duckduckgo_search` with `{'query': 'president of USA in 2025'}`


[0m
```

Output type: stream

Name: stderr

```text
c:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\langchain_community\utilities\duckduckgo_search.py:61: RuntimeWarning: This package (`duckduckgo_search`) has been renamed to `ddgs`! Use `pip install ddgs` instead.
  with DDGS() as ddgs:
c:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\langchain_community\utilities\duckduckgo_search.py:62: UserWarning: backend='api' is deprecated, using backend='auto'
  ddgs_gen = ddgs.text(
```

Output type: stream

Name: stdout

```text
[38;5;200m[1;3mNo good DuckDuckGo Search Result was found[0m[32;1m[1;3mI don't have information on future events or the president of the United States for 2025, as my knowledge cutoff is December 2023 and I do not have the ability to predict the future. Is there anything else I can help you with?[0m

[1m> Finished chain.[0m
```

## Cell 9 - code

```python
test_cases  # Display the compiled list of agent test cases to verify their parameters in the notebook
```

### Outputs

Output type: execute_result

```text
[LLMTestCase(input='What is the sum of 20 and 40', actual_output='The sum of 20 and 40 is 60.', expected_output=None, context=None, retrieval_context=None, metadata=None, tools_called=[ToolCall(
     name="add_numbers"
 )], comments=None, expected_tools=[ToolCall(
     name="add_numbers"
 )], token_cost=None, completion_time=None, multimodal=False, name=None, tags=None, mcp_servers=None, mcp_tools_called=None, mcp_resources_called=None, mcp_prompts_called=None, custom_column_key_values=None),
 LLMTestCase(input='Who is the president of USA in 2025, just give me the name', actual_output="I don't have information on future events or the president of the United States for 2025, as my knowledge cutoff is December 2023 and I do not have the ability to predict the future. Is there anything else I can help you with?", expected_output=None, context=None, retrieval_context=None, metadata=None, tools_called=[ToolCall(
     name="duckduckgo_search"
 )], comments=None, expected_tools=[ToolCall(
     name="duckduckgo_search"
 )], token_cost=None, completion_time=None, multimodal=False, name=None, tags=None, mcp_servers=None, mcp_tools_called=None, mcp_resources_called=None, mcp_prompts_called=None, custom_column_key_values=None)]
```

## Cell 10 - code

```python
metrics = ToolCorrectnessMetric()  # Instantiate the ToolCorrectnessMetric to score agent tool calling efficiency

for testcase in test_cases:  # Loop through the compiled agent test cases list
    metrics.measure(test_case=testcase)  # Calculate the Tool Correctness metric on each test case
    print(metrics.score)  # Print the numeric correctness score (ranges from 0.0 to 1.0)
    print(metrics.reason)  # Print the detailed text diagnostic reason explaining the score
    print(metrics.expected_tools)  # Print the benchmark expected tools list for comparison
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

Output type: stream

Name: stdout

```text
1.0
[
	 Tool Calling Reason: All expected tools ['add_numbers'] were called (order not considered).
	 Tool Selection Reason: No available tools were provided to assess tool selection criteria
]

[ToolCall(
    name="add_numbers"
)]
```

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

Output type: stream

Name: stdout

```text
1.0
[
	 Tool Calling Reason: All expected tools ['duckduckgo_search'] were called (order not considered).
	 Tool Selection Reason: No available tools were provided to assess tool selection criteria
]

[ToolCall(
    name="duckduckgo_search"
)]
```

