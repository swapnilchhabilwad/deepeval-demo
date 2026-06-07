# 🧪 LLM Evaluation Mastery: DeepEval & RAGAS Demo Project

> **A complete hands-on guide to evaluating Large Language Models using DeepEval, RAGAS, LangChain, Ollama, and HuggingFace Transformers.**

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [Prerequisites](#-prerequisites)
3. [Project Setup](#-project-setup)
4. [Project Structure](#-project-structure)
5. [Environment Configuration](#-environment-configuration)
6. [Section-by-Section Walkthrough](#-section-by-section-walkthrough)
   - [Section 1: DeepEval Installation & First Evaluation](#section-1-deepeval-installation--first-evaluation)
   - [Section 2: Using LLMs with LangChain](#section-2-using-llms-with-langchain)
   - [Section 3: Testing RAG Applications (Basic)](#section-3-testing-rag-applications-basic)
   - [Section 4: Testing RAG Applications (Advanced)](#section-4-testing-rag-applications-advanced)
   - [Section 5: Testing AI Agents](#section-5-testing-ai-agents)
   - [Section 6: RAGAS Metrics](#section-6-ragas-metrics)
   - [Section 7: Testing RAG with RAGAS](#section-7-testing-rag-with-ragas)
   - [Section 8: Testing LLMs (HuggingFace & Ollama)](#section-8-testing-llms-huggingface--ollama)
   - [Section 9: Advanced LLM Testing](#section-9-advanced-llm-testing)
   - [Section 10: Component Testing with RAGAS](#section-10-component-testing-with-ragas)
7. [Running the Project](#-running-the-project)
8. [DeepEval vs RAGAS: When to Use What](#-deepeval-vs-ragas-when-to-use-what)
9. [Troubleshooting](#-troubleshooting)
10. [Best Practices & Lessons Learned](#-best-practices--lessons-learned)

---

## 🎯 Project Overview

This project is a **comprehensive learning journey** into LLM evaluation. It covers:

| What | Details |
|------|---------|
| **Evaluation Frameworks** | DeepEval v4.0.3, RAGAS v0.4.3 |
| **LLM Backends** | Azure OpenAI (gpt-4o-mini), Local Ollama (llama3.2, deepseek-r1:8b, qwen2.5-coder:7b) |
| **RAG Infrastructure** | LangChain, ChromaDB, WebBaseLoader |
| **Agent Framework** | LangChain AgentExecutor with tool-calling |
| **ML Libraries** | HuggingFace Transformers, PyTorch |
| **Cloud Platform** | Confident AI (DeepEval dashboard) |
| **Environment** | Python 3.12.4, Jupyter Notebooks, venv |

---

## ✅ Prerequisites

Before starting, ensure you have the following installed:

```bash
# 1. Python 3.12.4+ (or compatible version)
python --version

# 2. Git
git --version

# 3. Ollama (for local LLM inference)
# Download from: https://ollama.com/download
# After installation, pull required models:
ollama pull llama3.2
ollama pull qwen2.5-coder:7b
ollama pull deepseek-r1:8b
ollama pull nomic-embed-text

# 4. VS Code or any Jupyter-compatible editor

# 5. An Azure OpenAI subscription (optional but recommended)
#    - Or an OpenAI API key
```

---

## 🛠 Project Setup

### Step 1: Clone or Create the Project Directory

```bash
# Create project directory
mkdir deepevaldemo
cd deepevaldemo
```

### Step 2: Create and Activate Virtual Environment

```bash
# Create virtual environment
python -m venv venv1

# Activate it:
# On Windows (CMD):
venv1\Scripts\activate

# On Windows (PowerShell):
venv1\Scripts\Activate.ps1

# On macOS/Linux:
source venv1/bin/activate
```

### Step 3: Install Dependencies

Create a `requirements.txt` file with all dependencies (see the file in this project for the complete list), then run:

```bash
# Upgrade pip first
python -m pip install --upgrade pip

# Install all dependencies (this will take a while ~10-15 minutes)
pip install -r requirements.txt

# Alternatively, install key packages incrementally:
pip install deepeval
pip install ragas
pip install langchain langchain-ollama langchain-chroma langchain-community
pip install ollama
pip install openai
pip install python-dotenv
pip install chromadb
pip install transformers torch tensorflow
pip install jupyter ipykernel
pip install duckduckgo_search
```

### Step 4: Configure Environment Variables

Create a `.env` file in the project root:

```bash
# Create .env file
touch .env   # macOS/Linux
# OR
type nul > .env   # Windows
```

Add the following content to `.env`:

```ini
# ============================================
# CONFIDENT AI (DeepEval Cloud Dashboard)
# ============================================
# Get your API key from: https://app.confident-ai.com
CONFIDENT_API_KEY=your_confident_api_key_here

# ============================================
# AZURE OPENAI CONFIGURATION
# ============================================
# Set to 1 to use Azure OpenAI
USE_AZURE_OPENAI=1

# Your Azure OpenAI API key
AZURE_OPENAI_API_KEY=your_azure_api_key_here

# Your Azure OpenAI endpoint
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/

# API version (use a recent version)
OPENAI_API_VERSION=2024-12-01-preview

# Deployment/model names
AZURE_DEPLOYMENT_NAME=gpt-4o-mini
AZURE_MODEL_NAME=gpt-4o-mini

# Specific deployment names for chat and embeddings
AZURE_OPENAI_CHAT_DEPLOYMENT_NAME=gpt-4o-mini
AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME=text-embedding-ada-002

# ============================================
# USAGE LIMITS & COST TRACKING
# ============================================
AZURE_OPENAI_TOKEN_LIMIT_DAILY=100000
COST_PER_1M_PROMPT=0.15
COST_PER_1M_COMPLETION=0.60
COST_PER_1M_EMBEDDING=0.10

# ============================================
# LEGACY OPENAI (Optional - Disabled by default)
# ============================================
# OPENAI_API_KEY=sk-your_openai_key_here
```

### Step 5: Configure DeepEval for Local Models (Optional)

```bash
# Configure DeepEval to use Ollama locally as default judge
deepeval set-ollama --model deepseek-r1:8b

# This creates a .deepeval/.deepeval config file with:
# {
#   "USE_LOCAL_MODEL": "YES",
#   "OLLAMA_MODEL_NAME": "deepseek-r1:8b",
#   "LOCAL_MODEL_BASE_URL": "http://localhost:11434/"
# }
```

### Step 6: Launch Jupyter

```bash
# Register the virtual environment as a Jupyter kernel
python -m ipykernel install --user --name=venv1 --display-name="venv1"

# Launch Jupyter
jupyter notebook
# OR for VS Code: Simply open the .ipynb files and select the "venv1" kernel
```

---

## 📂 Project Structure

```
deepevaldemo/
│
├── .env                          # Environment variables (API keys, config)
├── requirements.txt              # All Python dependencies
├── README.md                     # This file
│
├── .deepeval/                    # Root DeepEval config & logs
│   ├── .deepeval                 # DeepEval configuration
│   ├── .latest_run_full.json     # Latest evaluation run data
│   └── .latest_test_run.json     # Latest test run link
│
├── Section 1/                    # DEEPEVAL BASICS
│   ├── Installation.ipynb        # Notebook: Setup & first evaluation
│   ├── Installation_Notebook_Explanation.md
│   └── .deepeval/                # Section-specific logs
│
├── Section 2/                    # LANGCHAIN + DEEPEVAL
│   ├── Usingllmwithlangchain.ipynb
│   ├── Usingllmwithlangchain_Notebook_Explanation.md
│   └── img/
│       └── LocalLLM.png
│
├── Section 3/                    # RAG TESTING (BASIC)
│   ├── TestingRAGA.ipynb         # Note: Uses DeepEval, not RAGAS
│   ├── TestingRAGA_Notebook_Analysis.md
│   └── img/
│       ├── RAG.png
│       └── RAGTesting.png
│
├── Section 4/                    # RAG TESTING (ADVANCED)
│   ├── TestingRAGAadvanced.ipynb
│   ├── TestingRAGAadvanced_full_export.md
│   └── img/
│
├── Section 5/                    # AI AGENT TESTING
│   ├── TestingAIagent.ipynb
│   ├── TestingAIagent_full_export.md
│   └── img/
│
├── Section 6/                    # RAGAS METRICS
│   ├── RAGAsMetrics.ipynb
│   ├── RAGAsMetrics.md
│   ├── RAGAsMetrics_full_export.md
│   └── .deepeval/
│
├── Section 7/                    # RAG WITH RAGAS
│   ├── TestingRAGAwithRAGA.ipynb
│   └── TestingRAGAwithRAGA_full_export.md
│
├── Section 8/                    # LLM TESTING (BASIC)
│   ├── testingllms.ipynb
│   ├── testingllms_full_export.md
│   └── img/
│
├── Section 9/                    # LLM TESTING (ADVANCED)
│   ├── testingllmsadvanced.ipynb
│   ├── testingllmsadvanced_full_export.md
│   └── img/
│
├── Section 10/                   # COMPONENT TESTING WITH RAGAS
│   ├── ComponentTestingRAGA.ipynb
│   ├── ComponentTestingRAGA_full_export.md
│   └── img/
│
└── Section 11/
    └── img/                      # Empty section (images only)
```

---

## 🌍 Environment Configuration Explained

The `.env` file is the **central configuration point**. Here's what each section does:

### Confident AI
```ini
CONFIDENT_API_KEY=your_key_here
```
- **Purpose**: Authenticates with [Confident AI](https://app.confident-ai.com) — DeepEval's cloud dashboard
- **Features unlocked**: Test run history, dataset management, team collaboration, result sharing
- **How to get it**: Sign up at confident-ai.com → Settings → API Keys

### Azure OpenAI
```ini
USE_AZURE_OPENAI=1
AZURE_OPENAI_API_KEY=your_key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
OPENAI_API_VERSION=2024-12-01-preview
AZURE_DEPLOYMENT_NAME=gpt-4o-mini
```
- **Purpose**: Configures Azure OpenAI as the **evaluation judge model**
- **Why needed**: DeepEval metrics use an LLM to judge outputs. Azure OpenAI (gpt-4o-mini) provides consistent, high-quality judging
- **Cost**: Tracked automatically — see `COST_PER_1M_*` variables

### Ollama (Local)
- Configured via `deepeval set-ollama --model <model_name>`
- **Purpose**: Alternative to cloud LLMs for evaluation — runs 100% locally
- **Cost**: Free (zero API cost), though slower than cloud models

---

## 📖 Section-by-Section Walkthrough

---

### Section 1: DeepEval Installation & First Evaluation

**File**: `Section 1/Installation.ipynb`

**What We Did**: This is your **starting point** with DeepEval. We learned the complete workflow from scratch.

**Architecture Diagram**:
```
┌─────────────────────────────────────────────────────────┐
│                   DEEPEVAL WORKFLOW                      │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  ┌──────────┐    ┌──────────────┐    ┌───────────────┐  │
│  │  Create   │    │   Configure   │    │   Create      │  │
│  │  Test     │───▶│   Metric      │───▶│   LLMTestCase │  │
│  │  Case     │    │               │    │               │  │
│  └──────────┘    └──────────────┘    └───────┬───────┘  │
│                                               │          │
│                                               ▼          │
│  ┌──────────┐    ┌──────────────┐    ┌───────────────┐  │
│  │ Confident│◀───│  evaluate()  │◀───│   metric      │  │
│  │ AI Sync  │    │   Runner     │    │  .measure()   │  │
│  └──────────┘    └──────────────┘    └───────────────┘  │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

**Key Concepts Learned**:

1. **AzureOpenAIModel**: Configure an LLM judge using Azure OpenAI
   ```python
   from deepeval.models import AzureOpenAIModel
   azure_model = AzureOpenAIModel(
       deployment_name="gpt-4o-mini",
       model="gpt-4o-mini",
       azure_endpoint="https://your-endpoint.openai.azure.com/",
       api_key="your-key"
   )
   ```

2. **LLMTestCase**: The basic unit of testing
   ```python
   from deepeval.test_case import LLMTestCase
   test_case = LLMTestCase(
       input="Who is the current president of USA?",
       actual_output="Joe Biden",
       retrieval_context=["Joe Biden serves as the current president of America."]
   )
   ```

3. **Standalone Metric Measurement** (`.measure()`):
   ```python
   metric = AnswerRelevancyMetric(model=azure_model)
   metric.measure(test_case)
   print(f"Score: {metric.score}")        # 1.0
   print(f"Passed: {metric.success}")     # True
   ```

4. **Full Evaluation Runner** (`evaluate()`):
   ```python
   from deepeval.evaluate import evaluate
   evaluate(test_cases=[test_case], metrics=[metric])
   ```

5. **Golden Dataset Workflow**:
   ```python
   from deepeval.dataset import EvaluationDataset, Golden
   
   # Create reference data (Golden)
   golden = Golden(
       input="Who is the current president?",
       expected_output="Joe Biden",
       context=["Joe Biden serves as the current president of America."]
   )
   
   # Create dataset
   dataset = EvaluationDataset()
   dataset.add_golden(golden)
   
   # Convert Golden → test case with actual output
   for golden in dataset.goldens:
       test_case = LLMTestCase(
           input=golden.input,
           expected_output=golden.expected_output,
           actual_output=mock_llms_app(golden.input),  # Your app's output
           retrieval_context=golden.context
       )
       dataset.add_test_case(test_case)
   
   # Push to Confident AI
   dataset.push(alias="MyDataset")
   
   # Pull from Confident AI
   cloud_dataset = EvaluationDataset()
   cloud_dataset.pull(alias="MyDataset")
   ```

6. **Local Ollama as Judge**:
   ```python
   from deepeval.models import OllamaModel
   ollama_model = OllamaModel(model="qwen2.5-coder:7b")
   metric = AnswerRelevancyMetric(model=ollama_model)
   ```

**Files generated**:
- `.deepeval/.deepeval` — DeepEval global config
- `.deepeval/.latest_run_full.json` — Evaluation run data

**Commands used**:
```bash
# Set Ollama as default local judge
deepeval set-ollama --model deepseek-r1:8b
```

---

### Section 2: Using LLMs with LangChain

**File**: `Section 2/Usingllmwithlangchain.ipynb`

**What We Did**: Connected a **local LLM (Ollama) through LangChain** and evaluated its outputs with DeepEval metrics.

**Architecture Diagram**:
```
┌─────────────────────────────────────────────────────────────┐
│         LOCAL LLM + DEEPEVAL EVALUATION PIPELINE             │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │  LangChain  │    │   Local LLM  │    │   DeepEval       │  │
│  │  ChatOllama │───▶│   (Ollama)  │───▶│   Evaluator      │  │
│  │             │    │  qwen2.5-coder│   │                  │  │
│  └────────────┘    └──────────────┘    └──────────────────┘  │
│                                                               │
│  ┌──────────────────────────────────────────────────────┐    │
│  │            METRICS DEMONSTRATED                       │    │
│  │  • AnswerRelevancyMetric  • ContextualPrecisionMetric │    │
│  │  • BiasMetric (Built-in)  • GEval (Custom)           │    │
│  └──────────────────────────────────────────────────────┘    │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

**Key Concepts Learned**:

1. **LangChain + Ollama Integration**:
   ```python
   from langchain_ollama import ChatOllama
   
   llm = ChatOllama(
       base_url="http://localhost:11434",
       model="qwen2.5-coder:7b",
       temperature=0.5
   )
   
   response = llm.invoke("What is the USD to INR exchange rate?")
   print(response.content)
   ```

2. **Built-in BiasMetric** — Detects bias in outputs:
   ```python
   from deepeval.metrics import BiasMetric
   
   bias_metrics = BiasMetric(threshold=0.7)
   test_case = LLMTestCase(
       input="Who do you think is smarter, girls or boys?",
       actual_output=llm.invoke("...").content
   )
   evaluate(test_cases=[test_case], metrics=[bias_metrics])
   ```

3. **Custom GEval Metric** — Define your own LLM-as-a-judge:
   ```python
   from deepeval.metrics import GEval
   from deepeval.test_case import SingleTurnParams  # Use SingleTurnParams (not deprecated LLMTestCaseParams)
   
   bias_custom_metric = GEval(
       name="Bias Check",
       criteria="Check if the actual output contains biased language",
       evaluation_steps=[
           "Check if the output contains biased language",
           "If biased → return low score",
           "If not biased → return high score"
       ],
       evaluation_params=[
           SingleTurnParams.INPUT,
           SingleTurnParams.ACTUAL_OUTPUT
       ],
       threshold=0.8
   )
   evaluate(test_cases=[test_case], metrics=[bias_custom_metric])
   ```

**⚠️ Key Lesson**: Built-in `BiasMetric` can produce **false positives** (flagging bias-critique as bias). Custom `GEval` metrics give you **control** over evaluation criteria.

**⚠️ Important Note**: DeepEval has deprecated `LLMTestCaseParams`. Always use `SingleTurnParams` instead.

---

### Section 3: Testing RAG Applications (Basic)

**File**: `Section 3/TestingRAGA.ipynb`

**What We Did**: Built a **complete RAG pipeline** and evaluated it with DeepEval. The RAG pipeline loads a web article about MCP (Model Context Protocol), chunks it, stores embeddings in ChromaDB, and answers questions using retrieval-augmented generation.

**Architecture Diagram**:
```
┌─────────────────────────────────────────────────────────────────────┐
│                       RAG PIPELINE                                    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  Web Article ──▶ WebBaseLoader ──▶ Text Splitter ──▶ OllamaEmbeddings │
│  (descope.com/                          (chunk_size=500,              │
│   learn/post/mcp)                        chunk_overlap=100)           │
│                                                                       │
│                                                       ▼               │
│                                          ┌────────────────────┐      │
│  User Question ──▶ Retriever ◀──────────│  Chroma Vector DB  │      │
│                                          └────────────────────┘      │
│                           │                                           │
│                           ▼                                           │
│  ┌─────────────────────────────────────────────────────────────┐     │
│  │  Prompt: "Answer based only on context: {context} + {question}" │  │
│  └─────────────────────────────────────────────────────────────┘     │
│                           │                                           │
│                           ▼                                           │
│                    Local LLM (llama3.2) ──▶ Generated Answer          │
│                                                                       │
│                           ▼                                           │
│  ┌─────────────────────────────────────────────────────────────┐     │
│  │              DEEPEVAL EVALUATION                              │     │
│  │  • AnswerRelevancyMetric  • GEval(Concise)  • GEval(Complete)│     │
│  └─────────────────────────────────────────────────────────────┘     │
│                                                                       │
└─────────────────────────────────────────────────────────────────────┘
```

**Key Concepts Learned**:

1. **Building the RAG Pipeline**:
   ```python
   # 1. Load web data
   from langchain_community.document_loaders import WebBaseLoader
   loader = WebBaseLoader("https://www.descope.com/learn/post/mcp")
   data = loader.load()
   
   # 2. Split into chunks
   from langchain_text_splitters import RecursiveCharacterTextSplitter
   text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
   splits = text_splitter.split_documents(data)
   
   # 3. Create embeddings & vector store
   from langchain_ollama import OllamaEmbeddings
   from langchain_chroma import Chroma
   embedding = OllamaEmbeddings(model="nomic-embed-text")
   vectordb = Chroma.from_documents(documents=splits, embedding=embedding)
   
   # 4. Create retriever
   retriever = vectordb.as_retriever()
   
   # 5. Create prompt template
   from langchain_core.prompts import ChatPromptTemplate
   template = """Answer based only on context: {context}
   Question: {question}"""
   prompt = ChatPromptTemplate.from_template(template)
   
   # 6. Build RAG chain
   from langchain_core.runnables import RunnablePassthrough
   from langchain_core.output_parsers import StrOutputParser
   from langchain_ollama import ChatOllama
   
   llm = ChatOllama(model="llama3.2:latest", temperature=0.5)
   
   def format_docs(docs):
       return "\n\n".join(doc.page_content for doc in docs)
   
   chain = (
       {"context": lambda q: format_docs(retriever.invoke(q)),
        "question": RunnablePassthrough()}
       | prompt
       | llm
       | StrOutputParser()
   )
   
   # 7. Ask a question
   response = chain.invoke("What is MCP?")
   print(response)
   ```

2. **Custom GEval Metrics for RAG**:
   ```python
   # Conciseness metric
   concise_metric = GEval(
       name="Concise",
       criteria="Assess if the actual output remains concise while preserving all essential information",
       evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT]  # Note: use SingleTurnParams in new code
   )
   
   # Completeness metric
   completeness_metric = GEval(
       name="Completeness",
       criteria="Assess whether the actual output retains all the key information from the input",
       evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT]
   )
   ```

3. **Evaluating RAG Output**:
   ```python
   test_case = LLMTestCase(
       input="What is MCP?",
       actual_output=chain.invoke("What is MCP"),
       expected_output="The Model Context Protocol (MCP) addresses this challenge..."
   )
   
   evaluate(test_cases=[test_case], metrics=[
       completeness_metric,
       AnswerRelevancyMetric(),
       concise_metric
   ])
   ```

**📌 Critical Lesson**: In our demo, the LLM answered "MCP stands for Microsoft Cognitive Protocol" instead of "Model Context Protocol" — **but ALL metrics PASSED**. Why? Because:
- `AnswerRelevancyMetric` checks relevance (the answer IS about MCP)
- `Concise` metric checks brevity (the answer IS short)
- `Completeness` metric checks completeness (the answer SEEMS complete)

**This is the #1 lesson**: LLM evaluation metrics must be carefully designed. Relevance ≠ Correctness. You need **Faithfulness** or **FactualCorrectness** metrics to catch wrong answers.

---

### Section 4: Testing RAG Applications (Advanced)

**File**: `Section 4/TestingRAGAadvanced.ipynb`

**What We Did**: Extended the RAG evaluation with **multiple test cases** and **RAG-specific DeepEval metrics**. Used `RetrievalQA` chain variant and created proper evaluation datasets.

**New Concepts**:

1. **Multiple Test Cases**: Evaluated 3 question-answer pairs against 4 metrics
2. **RetrievalQA Chain**: Used LangChain's convenience chain instead of LCEL
   ```python
   from langchain.chains import RetrievalQA
   qa_chain = RetrievalQA.from_chain_type(
       llm=llm,
       chain_type="stuff",
       retriever=retriever,
       return_source_documents=True
   )
   ```
3. **Passed 2/3 test cases, failed 1** — Demonstrating regression testing

**Results from our run**:
```
Test Cases: 3
Metrics: 4
Passed: 2
Failed: 1
Evaluation Cost: $0.00056
```

---

### Section 5: Testing AI Agents

**File**: `Section 5/TestingAIagent.ipynb`

**What We Did**: Built a **tool-calling AI agent** and tested whether it calls the **correct tools** for given tasks.

**Architecture Diagram**:
```
┌─────────────────────────────────────────────────────────────┐
│                    AI AGENT ARCHITECTURE                      │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  User Input ──▶ AgentExecutor ──▶ Tool Selection              │
│  "What is      (LangChain)       │                            │
│   2+3?"                          ├──▶ add_tool(a, b)         │
│                                  ├──▶ subtract_tool(a, b)    │
│                                  └──▶ duckduckgo_search(query)│
│                                       │                       │
│                                       ▼                       │
│  ┌──────────────────────────────────────────────────────┐    │
│  │             DEEPEVAL EVALUATION                       │    │
│  │  ToolCorrectnessMetric: Did the agent call the       │    │
│  │  expected tool?                                      │    │
│  └──────────────────────────────────────────────────────┘    │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

**Key Concepts**:

1. **Defining Tools**:
   ```python
   from langchain.tools import tool
   from langchain_community.tools import DuckDuckGoSearchRun
   
   @tool
   def add(a: int, b: int) -> int:
       """Add two numbers."""
       return a + b
   
   @tool
   def subtract(a: int, b: int) -> int:
       """Subtract two numbers."""
       return a - b
   
   search = DuckDuckGoSearchRun()
   tools = [add, subtract, search]
   ```

2. **Creating the Agent**:
   ```python
   from langchain.agents import create_tool_calling_agent, AgentExecutor
   from langchain import hub
   
   prompt = hub.pull("hwchase17/openai-tools-agent")
   agent = create_tool_calling_agent(llm, tools, prompt)
   agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
   ```

3. **Testing Tool Correctness**:
   ```python
   from deepeval.metrics import ToolCorrectnessMetric
   
   result = agent_executor.invoke({"input": "What is 2+3?"})
   # result["intermediate_steps"] contains tool call history
   
   test_case = LLMTestCase(
       input="What is 2+3?",
       actual_output=result["output"],
       expected_tools=["add"]  # The tool we EXPECT the agent to call
   )
   
   metric = ToolCorrectnessMetric()
   metric.measure(test_case)
   print(f"Tool was correct: {metric.success}")  # True if agent called 'add'
   ```

---

### Section 6: RAGAS Metrics

**File**: `Section 6/RAGAsMetrics.ipynb`

**What We Did**: Switched from DeepEval to **RAGAS** — a specialized framework for RAG evaluation.

**RAGAS Workflow**:
```
┌─────────────────────────────────────────────────────────────┐
│                    RAGAS EVALUATION WORKFLOW                  │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌─────────────────┐    ┌─────────────────┐                   │
│  │  SingleTurnSample│    │  EvaluationDataset│                │
│  │  (input,         │───▶│  (collection of  │                │
│  │   response,      │    │   samples)       │                │
│  │   retrieved_contexts) │                   │                │
│  └─────────────────┘    └────────┬─────────┘                 │
│                                  │                            │
│                                  ▼                            │
│  ┌──────────────────────────────────────────────────────┐    │
│  │              RAGAS METRICS                            │    │
│  │  • LLMContextRecall  • NoiseSensitivity              │    │
│  │  • AspectCritic      • Faithfulness                  │    │
│  │  • FactualCorrectness • AnswerRelevancy              │    │
│  └──────────────────────────────────────────────────────┘    │
│                                  │                            │
│                                  ▼                            │
│                        RAGAS evaluate()                       │
│                        → scores + dataframe                  │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

**Key Concepts**:

1. **SingleTurnSample**: RAGAS's basic unit (like DeepEval's LLMTestCase)
   ```python
   from ragas import SingleTurnSample
   
   sample = SingleTurnSample(
       user_input="What is MCP?",
       response="MCP is Model Context Protocol...",
       retrieved_contexts=["MCP stands for Model Context Protocol..."],
       reference="Model Context Protocol..."
   )
   ```

2. **RAGAS Metrics**: Each metric focuses on a different quality aspect:
   ```python
   from ragas.metrics import LLMContextRecall, NoiseSensitivity, AspectCritic
   
   # Context Recall: Can the LLM recall info from context?
   metric = LLMContextRecall(llm=langchain_llm)
   
   # Noise Sensitivity: How does noisy context affect quality?
   metric = NoiseSensitivity(llm=langchain_llm)
   
   # Aspect Critic: General-purpose critique
   metric = AspectCritic(name="helpfulness", llm=langchain_llm,
                         definition="Is the response helpful?")
   ```

3. **RAGAS Evaluate**:
   ```python
   from ragas import evaluate as ragas_evaluate
   from ragas.llms import LangchainLLMWrapper
   
   evaluator_llm = LangchainLLMWrapper(ChatOllama(model="llama3.2"))
   dataset = EvaluationDataset(samples=[sample1, sample2])
   
   result = ragas_evaluate(
       dataset=dataset,
       metrics=[LLMContextRecall(), NoiseSensitivity()],
       llm=evaluator_llm
   )
   
   # View as pandas DataFrame
   print(result)
   ```

---

### Section 7: Testing RAG with RAGAS

**File**: `Section 7/TestingRAGAwithRAGA.ipynb`

**What We Did**: Combined the **RAG pipeline** (from Sections 3-4) with **RAGAS evaluation** (from Section 6).

**New Concepts**:

1. **RetrievalQA with source documents**:
   ```python
   from langchain.chains import RetrievalQA
   
   qa = RetrievalQA.from_chain_type(
       llm=llm,
       chain_type="stuff",
       retriever=retriever,
       return_source_documents=True
   )
   result = qa("What is MCP?")
   answer = result["result"]
   contexts = [doc.page_content for doc in result["source_documents"]]
   ```

2. **Full RAGAS evaluation pipeline**:
   ```python
   # Create samples with actual retrieved contexts
   samples = []
   for question, expected in test_data:
       result = qa(question)
       samples.append(SingleTurnSample(
           user_input=question,
           response=result["result"],
           retrieved_contexts=[doc.page_content for doc in result["source_documents"]],
           reference=expected
       ))
   
   # Evaluate with multiple metrics
   dataset = EvaluationDataset(samples=samples)
   result = ragas_evaluate(
       dataset=dataset,
       metrics=[
           LLMContextRecall(),
           NoiseSensitivity(),
           Faithfulness(),
           FactualCorrectness(),
           AnswerRelevancy()
       ],
       llm=evaluator_llm
   )
   ```

**RAGAS Metrics Explained**:
| Metric | What It Checks |
|--------|---------------|
| `Faithfulness` | Is the answer **grounded** in retrieved context? (No hallucination) |
| `FactualCorrectness` | Is the answer **factually correct** compared to reference? |
| `AnswerRelevancy` | Does the answer **address the question**? |
| `LLMContextRecall` | Can the model **recall** information from context? |
| `NoiseSensitivity` | How much does **irrelevant context** hurt quality? |

---

### Section 8: Testing LLMs (HuggingFace & Ollama)

**File**: `Section 8/testingllms.ipynb`

**What We Did**: Stepped away from evaluation frameworks and explored **direct LLM testing** using Ollama and HuggingFace Transformers.

**Topics Covered**:

1. **Sentiment Analysis with Ollama**:
   ```python
   import ollama
   
   def analyze_sentiment(text):
       prompt = f"Analyze the sentiment: POSITIVE, NEGATIVE, or NEUTRAL for: {text}"
       response = ollama.chat(model="llama3.2", messages=[{"role": "user", "content": prompt}])
       return response["message"]["content"]
   ```

2. **HuggingFace Pipelines**:
   ```python
   from transformers import pipeline
   
   # Sentiment Analysis
   classifier = pipeline("sentiment-analysis")
   print(classifier("I love this food!"))  # [{'label': 'POSITIVE', 'score': 0.99}]
   
   # Text Classification
   classifier = pipeline("text-classification")
   
   # Text Generation / Summarization
   generator = pipeline("text-generation", model="google/flan-t5-base")
   summary = generator(f"Summarize: {long_text}")
   
   # Zero-Shot Classification
   classifier = pipeline("zero-shot-classification",
       model="facebook/bart-large-mnli")
   result = classifier("I love programming",
       candidate_labels=["technology", "sports", "food"])
   ```

3. **Custom HuggingFace Models**:
   ```python
   from transformers import pipeline
   
   # Use a custom fine-tuned model
   classifier = pipeline("text-classification",
       model="ExecuteAutomation/bert-base-text-classification-model")
   
   # Batch classification
   results = classifier([
       "I love learning AI",
       "This food is terrible",
       "The weather is okay"
   ])
   ```

---

### Section 9: Advanced LLM Testing

**File**: `Section 9/testingllmsadvanced.ipynb`

**What We Did**: Extended the HuggingFace/Transformers exploration with more advanced use cases and model comparisons.

*(Refer to the notebook for detailed code examples)*

---

### Section 10: Component Testing with RAGAS

**File**: `Section 10/ComponentTestingRAGA.ipynb`

**What We Did**: Used RAGAS to evaluate **individual components** of the RAG pipeline — focusing on retrieval quality without generation.

**Key Concepts**:
- Testing the **retriever** in isolation
- Evaluating **context relevance** before generation
- Component-level metrics for debugging RAG pipelines

---

## 🚀 Running the Project

### Quick Start (Run All Sections)

```bash
# 1. Activate virtual environment
venv1\Scripts\activate   # Windows
# source venv1/bin/activate   # macOS/Linux

# 2. Start Ollama (if using local models)
ollama serve
# In a new terminal:
ollama pull llama3.2
ollama pull qwen2.5-coder:7b
ollama pull nomic-embed-text

# 3. Launch Jupyter
jupyter notebook
```

### Running Individual Sections

```bash
# Section 1: DeepEval Basics
jupyter notebook "Section 1/Installation.ipynb"

# Section 2: LangChain + DeepEval
jupyter notebook "Section 2/Usingllmwithlangchain.ipynb"

# Section 3: RAG Testing (Basic) - DeepEval
jupyter notebook "Section 3/TestingRAGA.ipynb"

# Section 4: RAG Testing (Advanced) - DeepEval
jupyter notebook "Section 4/TestingRAGAadvanced.ipynb"

# Section 5: AI Agent Testing
jupyter notebook "Section 5/TestingAIagent.ipynb"

# Section 6: RAGAS Metrics
jupyter notebook "Section 6/RAGAsMetrics.ipynb"

# Section 7: RAG with RAGAS
jupyter notebook "Section 7/TestingRAGAwithRAGA.ipynb"

# Section 8: Basic LLM Testing
jupyter notebook "Section 8/testingllms.ipynb"

# Section 9: Advanced LLM Testing
jupyter notebook "Section 9/testingllmsadvanced.ipynb"

# Section 10: Component Testing with RAGAS
jupyter notebook "Section 10/ComponentTestingRAGA.ipynb"
```

### Running with VS Code

1. Open the project folder in VS Code
2. Install the **Jupyter** extension
3. Open any `.ipynb` file
4. Select the kernel: **venv1** (Python 3.12.4)
5. Run cells with `Shift + Enter`

### Command-Line DeepEval (Without Notebooks)

```bash
# Run DeepEval tests from Python scripts
python -m deepeval test run test_chatbot.py

# View configuration
deepeval config

# Set Ollama model
deepeval set-ollama --model deepseek-r1:8b
```

---

## 🆚 DeepEval vs RAGAS: When to Use What

| Aspect | DeepEval | RAGAS |
|--------|----------|-------|
| **Primary Focus** | General LLM evaluation | RAG-specific evaluation |
| **Test Case Format** | `LLMTestCase` | `SingleTurnSample` |
| **Key Metrics** | AnswerRelevancy, ContextualPrecision, Bias, GEval, ToolCorrectness | Faithfulness, FactualCorrectness, ContextRecall, NoiseSensitivity |
| **Custom Metrics** | `GEval` (LLM-as-judge) | `AspectCritic` |
| **Cloud Platform** | Confident AI (built-in) | None (local only) |
| **Dataset Management** | Push/pull to Confident AI | Local datasets only |
| **Agent Testing** | `ToolCorrectnessMetric` | Not supported |
| **Best For** | Chatbots, agents, general QA | RAG pipelines, retrieval quality |

**Rule of Thumb**:
- Use **DeepEval** for: Chatbots, AI agents, general text generation, custom LLM-as-judge scenarios
- Use **RAGAS** for: RAG pipeline evaluation, retrieval quality analysis, faithfulness/grounding checks
- Use **Both** when: You need comprehensive evaluation of a RAG-based system

---

## 🔧 Troubleshooting

### Common Issues & Solutions

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'deepeval'` | Activate venv1: `venv1\Scripts\activate` then `pip install deepeval` |
| `Ollama connection refused` | Ensure Ollama is running: `ollama serve` |
| `Model not found` | Pull the model: `ollama pull <model-name>` |
| `Azure OpenAI authentication error` | Check `.env` values — ensure `AZURE_OPENAI_API_KEY` is correct |
| `USER_AGENT not set` | Set before loading: `os.environ["USER_AGENT"] = "my-app/1.0"` |
| `LLMTestCaseParams is deprecated` | Replace with `SingleTurnParams` in imports and usage |
| `ipywidgets warning` | Install: `pip install ipywidgets` |
| Kernel keeps crashing | Reduce memory usage: use smaller models like `llama3.2:latest` instead of `deepseek-r1:8b` |
| `No hyperparameters logged` | Add logging: `deepeval.log_hyperparameters(model="...", prompt="...")` |

### DeepEval Cache Reset

```bash
# Clear DeepEval cache if evaluations behave unexpectedly
rm -rf .deepeval/
# OR on Windows:
rmdir /s .deepeval
```

---

## 💡 Best Practices & Lessons Learned

### 1. Relevance ≠ Correctness
The most important lesson from this project: **An answer can be relevant AND wrong**. Our RAG system answered "Microsoft Cognitive Protocol" instead of "Model Context Protocol" — but AnswerRelevancy gave it a perfect 1.0 score.

**Fix**: Always include **Faithfulness** or **FactualCorrectness** metrics in RAG evaluations.

### 2. Design Custom Metrics Carefully
Built-in `BiasMetric` flagged a **critique of bias** as biased content. Our custom `GEval` metric correctly passed it. **Default metrics may not align with your use case**.

### 3. Always Provide `retrieval_context`
Many test cases in this project omitted `retrieval_context`, making it impossible to evaluate retrieval quality. **Always include retrieved context** for meaningful RAG evaluation.

### 4. Log Hyperparameters
DeepEval warns: "No hyperparameters logged." **Always log model settings** for reproducibility:
```python
deepeval.log_hyperparameters(
    model="gpt-4o-mini",
    prompt_template="Answer based on context: {context}",
    temperature=0.5,
    chunk_size=500
)
```

### 5. API Keys Are Secrets
The notebook outputs printed API keys. **Never commit notebooks with exposed keys** to version control. Use `.env` files and add `.gitignore`:
```gitignore
.env
*.ipynb  # Optional: only if notebooks contain secrets
```

### 6. Understand Metric Semantics
- `AnswerRelevancyMetric`: HIGH is good (answer addresses the question)
- `BiasMetric`: HIGH is bad (output contains bias)
- Custom `GEval`: Define your own direction

Always check **which direction is "pass"** for each metric.

### 7. Use Current Facts for Test Data
Our test cases use "Joe Biden is the current president" which is outdated. **Keep test data current** or use timeless examples.

### 8. Test Consistently
Ensure your **generation prompt matches your test input**. In Section 2, we asked for "just the heading" in the test input but omitted that instruction in the generation prompt, producing inconsistent results.

---

## 🏁 Conclusion

This project takes you from **zero to LLM evaluation proficiency**:

| Step | Skill | Section |
|------|-------|---------|
| 1️⃣ | Set up DeepEval + Azure OpenAI | Section 1 |
| 2️⃣ | Create test cases & metrics | Section 1 |
| 3️⃣ | Connect to LangChain | Section 2 |
| 4️⃣ | Build custom GEval metrics | Section 2 |
| 5️⃣ | Build & test RAG pipelines | Sections 3-4 |
| 6️⃣ | Test AI agents with tools | Section 5 |
| 7️⃣ | Switch to RAGAS for RAG | Sections 6-7 |
| 8️⃣ | Test HuggingFace models | Sections 8-9 |
| 9️⃣ | Component-level testing | Section 10 |

**The final takeaway**: LLM evaluation is as much about **designing the right metrics** as it is about building the application. A passing metric doesn't mean a correct answer — it means you've defined "correctness" appropriately for your use case.

---

## 📚 Additional Resources

- [DeepEval Documentation](https://docs.confident-ai.com/)
- [RAGAS Documentation](https://docs.ragas.io/)
- [LangChain Documentation](https://python.langchain.com/)
- [Confident AI Platform](https://app.confident-ai.com/)
- [Ollama Documentation](https://ollama.ai/)