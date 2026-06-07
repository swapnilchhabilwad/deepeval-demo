# Complete Technical Walkthrough

This Markdown file is intentionally self-contained. It includes a detailed explanation of the notebook, followed by a full export of every notebook cell and stored output in the exact order they appear.

## High-Level Purpose

`TestingRAGAadvanced.ipynb` demonstrates a Retrieval-Augmented Generation evaluation workflow. The notebook builds a LangChain RAG application over a web article about Model Context Protocol (MCP), stores chunked webpage content in a Chroma vector database, answers questions with a local Ollama model, creates DeepEval goldens, converts those goldens into executable DeepEval test cases, and evaluates the RAG system with DeepEval metrics.

Despite the file name and the surrounding project including `ragas`, this notebook does not import or execute RAGAS. The evaluation framework used in this notebook is DeepEval, with Confident AI as the hosted dataset/test-run platform and Azure OpenAI as the evaluator model provider.

The core architecture is:

```text
Descope MCP web article
  -> WebBaseLoader
  -> LangChain Document objects
  -> RecursiveCharacterTextSplitter
  -> OllamaEmbeddings using nomic-embed-text
  -> Chroma vector database
  -> LangChain retriever
  -> context formatting
  -> ChatOllama llama3.2 answer generation
  -> DeepEval Golden / EvaluationDataset
  -> DeepEval LLMTestCase
  -> DeepEval RAG metrics
  -> Confident AI artifacts and local .deepeval reports
```

## Notebook Objectives

The notebook has four main objectives:

1. Build a working RAG pipeline from an external web source.
2. Use the pipeline to answer MCP-related questions.
3. Create a small evaluation dataset of expected answers.
4. Evaluate the generated answers and retrieved context with DeepEval metrics.

The practical problem being solved is that a RAG system can appear to answer correctly, but still have hidden retrieval, grounding, or answer-quality issues. The evaluation stage tries to expose those issues by measuring answer relevancy, faithfulness, contextual precision, and contextual relevancy.

## End-To-End Data Flow

The data begins as a URL:

```text
https://www.descope.com/learn/post/mcp
```

`WebBaseLoader` downloads the page and extracts text into LangChain `Document` objects. `RecursiveCharacterTextSplitter` then splits the raw page content into chunks of 500 characters with 100 characters of overlap. This overlap helps preserve context near chunk boundaries.

`OllamaEmbeddings(model="nomic-embed-text")` converts each chunk into a vector embedding. `Chroma.from_documents()` stores the chunks and embeddings in an in-memory vector database. `vectordb.as_retriever()` exposes that database through the standard LangChain retriever interface.

When a question is asked, the retriever embeds the query, compares it with stored chunk embeddings, returns the most similar chunks, and `format_docs()` joins those chunks into a context string. That context is passed to an LLM prompt or to LangChain's `RetrievalQA` chain. The local Ollama chat model generates an answer.

For evaluation, manually written `test_data` entries become DeepEval `Golden` objects. Each Golden contains an input question and an expected output. The notebook then runs the RAG pipeline for each Golden input and creates a DeepEval `LLMTestCase` containing:

- `input`: the user question
- `actual_output`: the RAG-generated answer
- `expected_output`: the human-written reference answer
- `retrieval_context`: the context retrieved from Chroma

DeepEval evaluates those test cases with LLM-based metrics. The stored run artifacts show 3 test cases, 4 metrics, 2 passed test cases, and 1 failed test case.

## Cell-By-Cell Explanation

### Cell 0 - Markdown

This is the notebook title: "Testing RAG Applications - Advanced". It establishes the theme: testing a RAG application beyond simply producing answers.

### Cell 1 - Markdown

This section describes the RAG application. It says the app reads MCP content from the internet, stores it in a vector store, chunks it with embeddings, and uses it to answer MCP questions at inference time. It also displays `img/RAG.png`, a conceptual diagram of RAG.

### Cell 2 - Imports

This cell imports the major LangChain, Ollama, Chroma, and typing components.

`OllamaEmbeddings` is used to generate local embeddings through Ollama. Embeddings are numerical representations of text used for semantic search.

`ChatOllama` is used to call a local chat LLM running through Ollama.

`Chroma` is the LangChain integration for Chroma, the vector database used to store chunk embeddings and source text.

`WebBaseLoader` loads the webpage content. It depends on web scraping utilities and emits the stored warning about `USER_AGENT` not being set.

`RecursiveCharacterTextSplitter` splits long documents into smaller chunks. This matters because embedding and retrieval work better on reasonably sized text segments than on huge documents.

`ChatPromptTemplate` formats the RAG prompt.

`StrOutputParser` converts the LLM message object into a plain string.

`RunnablePassthrough` passes the original question through the LangChain Expression Language pipeline unchanged.

`Document` is imported but not actually used directly in the code.

`List` is imported for Python type hints.

The output warning is:

```text
USER_AGENT environment variable not set, consider setting it to identify your requests.
```

This is not fatal. It is a best-practice warning for responsible web scraping.

### Cell 3 - LLM Configuration

This cell creates a local Ollama chat model:

```python
llm = ChatOllama(
    base_url="http://localhost:11434",
    model="llama3.2:latest",
    temperature=0.5,
    max_tokens=250
)
```

`base_url` assumes Ollama is running locally on port `11434`.

`model="llama3.2:latest"` assumes that model has already been pulled into Ollama.

`temperature=0.5` allows some variation while keeping responses reasonably stable.

`max_tokens=250` limits response length.

The hidden assumption is that the local Ollama server and model are available before the notebook runs.

### Cell 4 - RAG Pipeline Construction

This is the main RAG construction cell.

`WebBaseLoader("https://www.descope.com/learn/post/mcp")` configures a loader for a Descope article about MCP.

`data = loader.load()` fetches and extracts webpage text as LangChain documents.

`RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)` creates a chunking strategy. The `chunk_size` is small enough for focused retrieval. The `chunk_overlap` preserves context between neighboring chunks.

`splits = text_splitter.split_documents(data)` converts the loaded web document into many smaller documents.

`embedding = OllamaEmbeddings(model="nomic-embed-text")` configures local embedding generation. This assumes the Ollama embedding model exists locally.

`vectordb = Chroma.from_documents(documents=splits, embedding=embedding)` embeds every split and stores it in Chroma. Because no persistence directory is supplied, the vector database is in-memory and session-local.

`retriever = vectordb.as_retriever()` converts the vector store into a retriever.

`format_docs(docs)` joins retrieved chunks into one context block using double newlines.

The prompt instructs the LLM:

```text
Answer the question based only on the following context:

{context}

Give a summary, not the full details.

Question: {question}
```

This prompt is designed to reduce hallucination by telling the model to answer only from context.

`retrieve_and_format(question)` wraps retrieval and formatting.

The final `chain` is a LangChain Expression Language pipeline:

```text
question -> retrieve context
question -> passthrough
context + question -> prompt
prompt -> llm
llm message -> string output
```

### Cell 5 - Markdown

This heading introduces the output of the LLM application.

### Cell 6 - First RAG Query

This cell invokes the custom LCEL chain with `What is MCP?`.

The stored output says MCP is Model Context Protocol and describes it as a standardized way to provide context to LLMs using function calls and communication with host applications.

This output confirms the basic RAG app works.

### Cell 7 - Markdown

This section introduces DeepEval testing and displays `img/RAGTesting.png`, a diagram for testing a RAG application.

### Cell 8 - Test Data

This cell defines three raw test examples in `test_data`. Each dictionary contains:

- `input`: the question to ask the RAG system
- `expected_output`: a human-written reference answer

The three test questions cover:

1. What MCP is.
2. The relationship between function calling and MCP.
3. The core components of MCP.

The expected outputs act as ground truth for evaluation, though they are manually written and therefore limited by the author's correctness and wording.

### Cell 9 - Markdown

This heading introduces Golden creation.

### Cell 10 - Creating Goldens

This cell imports `Golden` and `EvaluationDataset` from DeepEval.

`Golden` represents a reusable reference example. It contains the input question and expected answer, but not yet an actual model output.

The loop converts each item in `test_data` into a `Golden`:

```python
golden = Golden(
    input=data['input'],
    expected_output=data['expected_output']
)
```

All Goldens are collected into a list and then wrapped in:

```python
dataset = EvaluationDataset(goldens=goldens)
```

At this point, the dataset contains Goldens but no executable test cases.

### Cell 11 - Pushing Dataset

This cell calls:

```python
dataset.push("test01")
```

This uploads the dataset to Confident AI under the alias `test01`. It requires a valid `CONFIDENT_API_KEY`.

The notebook output confirms the push succeeded and provides a Confident AI dataset URL.

### Cell 12 - Dataset Display

This cell displays the `EvaluationDataset` object.

The output shows:

```text
test_cases=[]
goldens=[...]
```

That means the dataset has reference examples, but test cases with actual RAG outputs have not been created yet.

### Cell 13 - RetrievalQA Chain

This cell imports `RetrievalQA` from `langchain_classic.chains` and creates:

```python
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
```

This is a legacy LangChain chain that combines retrieval and answer generation.

Important implementation detail: this `qa_chain` does not reuse the custom prompt from Cell 4. The notebook therefore has two RAG execution paths:

1. The custom LCEL chain from Cell 4.
2. The legacy `RetrievalQA` chain from Cell 13.

The demo answer in Cell 6 uses path 1. The DeepEval test cases use path 2 through `query_with_context()`.

### Cell 14 - RetrievalQA Query

This cell calls:

```python
response = qa_chain("What is MCP?")
```

The notebook records a LangChain deprecation warning:

```text
Chain.__call__ was deprecated ... Use invoke instead.
```

The output is a dictionary:

```python
{
  'query': 'What is MCP?',
  'result': "MCP stands for Model Context Protocol..."
}
```

The warning is important: modern LangChain code should use `qa_chain.invoke(...)`.

### Cell 15 - Retrieved Context Inspection

This cell runs:

```python
retrieved_document = retrieve_and_format("What is MCP")
print(retrieved_document)
```

It prints the text retrieved from Chroma. This is a useful debugging step because RAG quality depends heavily on retrieval quality.

The stored retrieved context contains useful MCP information, but also noisy webpage content such as navigation text, promotional banners, IDE names, and page chrome. This noise later causes a low `Contextual Relevancy` score.

### Cell 16 - Query With Context Helper

This cell defines:

```python
def query_with_context(question):
    retrieved_document = retrieve_and_format(question)
    response = qa_chain.run(question)
    return retrieved_document, response
```

It returns both the retrieved context and generated answer.

Important issue: `qa_chain.run()` is also deprecated. It should be replaced with `qa_chain.invoke()`.

### Cell 17 - Manual Helper Test

This cell runs:

```python
actual, context = query_with_context("What is MCP")
```

The variable names are misleading. `actual` receives the retrieved context, and `context` receives the generated answer. The helper itself returns `(retrieved_document, response)`.

This does not break the final evaluation because Cell 19 correctly assigns the tuple as `context, rag_response`, but it is confusing for a beginner.

The output also records the deprecation warning for `Chain.run`.

### Cell 18 - Markdown

This heading introduces conversion from Goldens to DeepEval `LLMTestCase` objects.

### Cell 19 - Creating LLMTestCase Objects

This cell imports:

- `Golden`
- `LLMTestCase`
- `List`

`convert_goldens_to_test_cases(goldens)` loops through each Golden, runs the RAG system for the Golden input, and creates an executable DeepEval test case:

```python
test_case = LLMTestCase(
    input=golden.input,
    actual_output=rag_response,
    expected_output=golden.expected_output,
    retrieval_context=[context],
)
```

This is the most important evaluation bridge in the notebook. It packages the RAG application output and retrieval context in the format required by DeepEval metrics.

### Cell 20 - Test Case Display

This cell displays the `data` list of `LLMTestCase` objects.

The output reveals the actual generated answers and retrieval contexts.

For the first test case, the answer says the model does not know exactly what MCP refers to. That is weak because the expected answer clearly defines MCP. This becomes the failed test case.

For the second test case, the answer explains that MCP builds on function calling and standardizes it with additional context.

For the third test case, the answer is only `Model Context Protocol (MCP) Core Components`, while the expected answer asks for specific headings. This passes some metrics because the selected metrics measure relevance and faithfulness more than exact completeness.

### Cell 21 - DeepEval Evaluation

This cell runs DeepEval:

```python
deepeval.evaluate(
    data,
    metrics=[
        deepeval.metrics.AnswerRelevancyMetric(),
        deepeval.metrics.FaithfulnessMetric(),
        deepeval.metrics.ContextualPrecisionMetric(),
        deepeval.metrics.ContextualRelevancyMetric()
    ]
)
```

The metrics are:

`AnswerRelevancyMetric`: checks whether the answer is relevant to the input question.

`FaithfulnessMetric`: checks whether answer claims are grounded in the retrieved context and do not contradict it.

`ContextualPrecisionMetric`: checks whether relevant retrieved nodes are ranked higher than irrelevant ones.

`ContextualRelevancyMetric`: checks whether the retrieved context itself contains information relevant to the query.

The stored output shows DeepEval using `gpt-4o-mini (Azure)` as the evaluator model, with `strict=False` and `async_mode=True`.

The notebook also records this warning:

```text
install "ipywidgets" for Jupyter support
```

That warning affects display quality only, not evaluation correctness.

## Evaluation Results From Local DeepEval Artifacts

The local DeepEval files are in:

```text
Section 4/.deepeval/
```

The main artifact inspected is:

```text
Section 4/.deepeval/.latest_run_full.json
```

Overall result:

```text
testPassed: 2
testFailed: 1
runDuration: 50.452736899998854 seconds
evaluationCost: 0.005361899999999999
```

Metric summary:

```text
Answer Relevancy: [0.75, 0.75, 1.0], passes=3, fails=0
Faithfulness: [0.75, 1.0, 1.0], passes=3, fails=0
Contextual Precision: [1.0, 1.0, 1.0], passes=3, fails=0
Contextual Relevancy: [0.7692307692307693, 0.2727272727272727, 0.5], passes=2, fails=1
```

The failed test case is `What is MCP`. It failed because the retrieved context contained too much unrelated material, especially IDE support and page navigation text. The answer itself was also hesitant and incomplete.

## DeepEval Metric Interpretation

### Answer Relevancy

This metric evaluates whether the generated answer addresses the user's question. It does not require exact textual equality with the expected answer. It uses an evaluator LLM to extract statements from the answer and judge whether they are relevant to the input.

In this notebook, all three test cases pass Answer Relevancy. The third test passes despite being incomplete compared with the expected bullet list because the answer is still relevant to the user request.

### Faithfulness

This metric evaluates whether the generated answer is supported by the retrieved context. It is mainly a hallucination detector. A faithful answer can still be incomplete or unhelpful; it only needs to avoid unsupported claims.

The first test case scores 1.0 on faithfulness even though the answer is poor. This is possible because saying "I do not know" or giving a cautious answer may not contradict the retrieved context.

### Contextual Precision

This metric evaluates ranking quality. It asks whether useful retrieved chunks appear before less useful chunks. The notebook receives 1.0 for all cases, meaning DeepEval judged the relevant retrieved material to be ranked well enough.

### Contextual Relevancy

This metric evaluates whether the retrieved context is actually relevant to the query. It penalizes noisy or off-topic context.

This is the metric that exposes the main retrieval weakness. The web page extraction includes navigation text, promotional content, IDE listings, and unrelated sections. That noise lowers the score.

## RAGAS Clarification

RAGAS is an evaluation framework for RAG applications. It can evaluate metrics such as faithfulness, answer relevancy, context precision, context recall, and answer correctness. It typically expects structured datasets containing questions, answers, contexts, and optionally ground truths.

However, this notebook does not use RAGAS. There are no imports from `ragas`, no RAGAS dataset construction, and no RAGAS `evaluate()` call. The package is present in `requirements.txt`, but unused here.

## LangChain Components

The notebook uses the following LangChain components:

`WebBaseLoader`: converts a webpage into LangChain document objects.

`RecursiveCharacterTextSplitter`: splits documents into overlapping chunks.

`OllamaEmbeddings`: converts text chunks and queries into vectors.

`Chroma`: stores vectors and source text for semantic retrieval.

`retriever`: standard interface for retrieving relevant documents.

`ChatPromptTemplate`: formats context and question into an LLM prompt.

`RunnablePassthrough`: passes the original question through the chain.

`StrOutputParser`: converts model output into a plain string.

`RetrievalQA`: legacy chain that combines retrieval and answer generation.

The execution chain for the custom LCEL path is:

```text
User question
  -> retrieve_and_format
  -> retriever.invoke
  -> format_docs
  -> ChatPromptTemplate
  -> ChatOllama
  -> StrOutputParser
  -> final answer
```

The execution chain for the evaluated path is:

```text
Golden input
  -> query_with_context
  -> retrieve_and_format
  -> qa_chain.run
  -> LLMTestCase
  -> DeepEval metrics
```

## Dependencies Actually Used

The project `requirements.txt` is broad, but this notebook actually uses a smaller subset:

`langchain-ollama`: LangChain integration for Ollama chat and embedding models.

`ollama`: underlying Ollama client dependency.

`langchain-chroma`: LangChain integration for Chroma.

`chromadb`: vector database engine.

`langchain-community`: provides `WebBaseLoader`.

`beautifulsoup4`: used indirectly for webpage parsing.

`requests` and related HTTP packages: used indirectly for webpage and service calls.

`langchain-text-splitters`: provides `RecursiveCharacterTextSplitter`.

`langchain-core`: provides prompt templates, runnables, output parser, and document types.

`langchain-classic`: provides legacy `RetrievalQA`.

`deepeval`: provides datasets, goldens, test cases, metrics, evaluation runner, Confident AI integration, and local artifacts.

`openai`: used indirectly by DeepEval for Azure OpenAI evaluator calls.

`python-dotenv`: used indirectly by DeepEval/config loading.

`rich`: used by DeepEval for formatted progress and result display.

`ragas` is installed but not used in this notebook.

The notebook metadata shows:

```text
Python version: 3.12.4
Kernel display name: venv1
```

The local environment inspection showed:

```text
langchain==1.3.1
langchain-core==1.4.0
langchain-classic==1.0.7
langchain-ollama==1.1.0
langchain-chroma==1.1.0
langchain-community==0.4.1
langchain-text-splitters==1.1.2
chromadb==1.5.9
deepeval==4.0.3
ragas==0.4.3
openai==2.36.0
ollama==0.6.2
python-dotenv==1.2.2
beautifulsoup4==4.14.3
```

## External Services And Environment Variables

The notebook uses or depends on:

`https://www.descope.com/learn/post/mcp`: external source article.

`http://localhost:11434`: local Ollama server.

`llama3.2:latest`: local Ollama chat model.

`nomic-embed-text`: local Ollama embedding model.

Confident AI: hosted DeepEval dataset and test-run tracking.

Azure OpenAI: DeepEval evaluator model provider.

The local `.env` file contains masked keys/configuration for:

```text
CONFIDENT_API_KEY
USE_AZURE_OPENAI
AZURE_OPENAI_API_KEY
AZURE_OPENAI_ENDPOINT
OPENAI_API_VERSION
AZURE_DEPLOYMENT_NAME
AZURE_MODEL_NAME
AZURE_OPENAI_CHAT_DEPLOYMENT_NAME
AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME
AZURE_OPENAI_TOKEN_LIMIT_DAILY
COST_PER_1M_PROMPT
COST_PER_1M_COMPLETION
COST_PER_1M_EMBEDDING
OPENAI_API_KEY
```

## Tracing And Observability

The notebook does not explicitly implement LangSmith tracing, OpenTelemetry spans, or custom trace logging.

However, DeepEval creates local and hosted evaluation artifacts. The files under `Section 4/.deepeval/` include:

```text
.latest_run_full.json
.latest_test_run.json
.deepeval-cache.json
.deepeval_telemetry.txt
```

These artifacts capture test inputs, actual outputs, expected outputs, retrieval contexts, metric scores, metric reasons, evaluator model, costs, and Confident AI links. This gives evaluation observability even though there is no full runtime trace of every LangChain step.

## Hidden Assumptions

Ollama must be installed and running locally.

The `llama3.2:latest` model must already be available.

The `nomic-embed-text` embedding model must already be available.

The Descope webpage must be reachable and its content must not have changed in a way that breaks expected answers.

The Confident AI API key must be valid for `dataset.push()`.

The Azure OpenAI evaluator configuration must be valid for DeepEval.

The notebook assumes web-scraped text is good enough without heavy cleaning. The evaluation results show this assumption is only partly true.

## Warnings, Deprecations, And Issues

`USER_AGENT environment variable not set`: set a user agent before web scraping.

`Chain.__call__` deprecated: replace `qa_chain("...")` with `qa_chain.invoke(...)`.

`Chain.run` deprecated: replace `qa_chain.run(...)` with `qa_chain.invoke(...)` and extract the result field.

`ipywidgets` warning: install `ipywidgets` for better Jupyter display of Rich output.

The custom LCEL chain and the evaluated `RetrievalQA` chain are different execution paths.

The web content is noisy, which hurts contextual relevancy.

`Document` import is unused.

`ChatOllama` and `List` are imported more than once.

The vector store is not persisted.

The test set has only three examples.

The metrics used do not fully enforce exact answer correctness or completeness.

The third test case expected a bullet list, but the actual output was only a heading. It still passed because the chosen metrics are not strict exact-match metrics.

## Improvement Opportunities

Use one RAG chain consistently for both demonstration and evaluation.

Replace deprecated LangChain calls with `.invoke()`.

Clean webpage text before chunking, removing navigation, ads, and unrelated page sections.

Configure retriever parameters explicitly, such as `k`, MMR, or score thresholds.

Persist Chroma with a `persist_directory`.

Add metadata to chunks, such as section title and source URL.

Add more test cases, including negative cases, edge cases, and expected failure cases.

Use correctness/completeness metrics when the exact expected answer matters.

Use deterministic settings where possible for evaluation reproducibility.

Set `USER_AGENT`.

Consider LangSmith or OpenTelemetry tracing for detailed RAG-step observability.

Consider RAGAS separately if the goal is specifically to compare DeepEval and RAGAS evaluation approaches.

## Full Notebook Export

# TestingRAGAadvanced.ipynb - Full Notebook Export

Source notebook: Section 4/TestingRAGAadvanced.ipynb

## Cell 0 - markdown

### Testing RAG Applications - (Advanced âš¡ï¸) ðŸ“‘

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
USER_AGENT environment variable not set, consider setting it to identify your requests.
```

## Cell 3 - code

```python
from langchain_ollama import ChatOllama  # Import ChatOllama to configure local models
    
llm = ChatOllama(  # Instantiate ChatOllama connection
    base_url="http://localhost:11434",  # Provide the standard port where the Ollama server is hosted locally
    model="llama3.2:latest",   # or just "llama3.2"  # Load the llama3.2 model for general text generation
    temperature=0.5,  # Control response randomness to make summaries consistent and precise
    max_tokens=250  # Limit output generation to 250 tokens per invoke call
)  # Close the ChatOllama instantiation
```

## Cell 4 - code

```python
# Load data from Web
loader = WebBaseLoader("https://www.descope.com/learn/post/mcp")  # Instantiate web scraper loading a specific article on Model Context Protocol
data = loader.load()  # Scrape and extract text structures from the target webpage into a documents list

# Split text into documents
text_splitter = RecursiveCharacterTextSplitter(  # Instantiate recursive splitter for optimal retrieval chunking
    chunk_size=500,  # Split text into chunks of at most 500 characters
    chunk_overlap=100  # Maintain an overlap of 100 characters between adjacent chunks to preserve context
)  # Close text_splitter instantiation
splits = text_splitter.split_documents(data)  # Execute splitting on the loaded web document list

# Add text to vector DB
embedding = OllamaEmbeddings(model="nomic-embed-text")  # Load nomic-embed-text embedding model locally via Ollama
vectordb = Chroma.from_documents(  # Build a local in-memory Chroma vector database
    documents=splits,  # Pass the chunked web splits
    embedding=embedding  # Pass the configured Nomix embedding model
)  # Close vectordb construction

# Create retriever
retriever = vectordb.as_retriever()  # Expose database query interface as a standard LangChain retriever

# Format documents
def format_docs(docs):  # Define helper function to cleanly merge page contents of multiple retrieved chunks
    return "\n\n".join(doc.page_content for doc in docs)  # Join the content of retrieved document chunks with double newlines

# Prompt template
template = """
Answer the question based only on the following context:

{context}

Give a summary, not the full details.

Question: {question}
"""  # Define instruction prompt template for context-based QA summarizing
prompt = ChatPromptTemplate.from_template(template)  # Build ChatPromptTemplate object using the defined template

# Retrieve and format context
def retrieve_and_format(question):  # Define search wrapper function to run context extraction
    docs = retriever.invoke(question)  # Fetch related text chunks from the vector database using the query
    return format_docs(docs)  # Format and combine the retrieved document chunks

# Build chain
chain = (
    {
        "context": retrieve_and_format,
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
    | StrOutputParser()
)  # Close chain pipe expression
```

## Cell 5 - markdown

### Output of the LLM Applications.

## Cell 6 - code

```python
response = chain.invoke("What is MCP?")  # Trigger the complete RAG pipeline for the question "What is MCP?"
print(response)  # Output the generated summarized answer to the console
```

### Outputs

Output type: stream

Name: stdout

```text
MCP stands for Model Context Protocol, which is a standardized way of providing context to Large Language Models (LLMs) when using function calls. It enables quick and seamless communication between LLMs and host applications, making development simpler and more consistent.
```

## Cell 7 - markdown

### Testing RAG Application with DeepEval
<img src="./img/RAGTesting.png" width="800" height="400" style="display: block; margin: auto;">

## Cell 8 - code

```python
test_data = [  # Define a list of raw test data dictionaries containing inputs and reference expected outputs
    {  # Start of first dictionary
        "input": "What is MCP",  # Define the test prompt query
        "expected_output": "The Model Context Protocol (MCP) addresses this challenge by providing a standardized way for LLMs to connect with external data sources and toolsâ€”essentially a â€œuniversal remoteâ€ for AI apps. Released by Anthropic as an open-source protocol, MCP builds on existing function calling by eliminating the need for custom integration between LLMs and other apps."
    },  # End of first dictionary
    {  # Start of second dictionary
        "input": "What is Relationship between function calling & Model Context Protocol",  # Define the second prompt query
        "expected_output": "The Model Context Protocol (MCP) builds on top of function calling, a well-established feature that allows large language models (LLMs) to invoke predetermined functions based on user requests. MCP simplifies and standardizes the development process by connecting AI applications to context while leveraging function calling to make API interactions more consistent across different applications and model vendors."
    },  # End of second dictionary
    {  # Start of third dictionary
        "input": "What are the core components of MCP, just give the heading",  # Define the third prompt query requesting headings
        "expected_output":""" 
                    - MCP Client
                    - MCP Servers
                    - Protocol Handshake
                    - Capability Discovery
                """
    }
]  # Close test data list
```

## Cell 9 - markdown

### Creating Goldens

## Cell 10 - code

```python
from deepeval.dataset import Golden, EvaluationDataset  # Import Golden and EvaluationDataset to construct test packages programmatically

goldens = []  # Initialize empty list to accumulate Golden objects

for data in test_data:  # Loop through each dictionary in our test_data list
    golden = Golden(  # Instantiate a Golden reference case from the raw dictionary data
        input=data['input'],  # Pass the query input
        expected_output=data['expected_output']  # Pass the reference ground truth output
    )  # Close Golden instantiation
    
    goldens.append(golden)  # Append the created Golden object to our goldens list
    

dataset = EvaluationDataset(goldens=goldens)  # Instantiate a new EvaluationDataset pre-populated with our goldens list
```

## Cell 11 - code

```python
dataset.push("test01")  # Push the local dataset to Confident AI cloud platform under the alias name 'test01'
```

### Outputs

Output type: display_data

```text
âœ… Dataset successfully pushed to Confident AI! View at 
]8;id=14810508;https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/datasets/cmpcfw3hv0010s713b5i1pa8g\[4;94mhttps://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/datasets/cmpcfw3hv0010s713b5i1pa8g[0m]8;;\
```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">âœ… Dataset successfully pushed to Confident AI! View at 
<a href="https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/datasets/cmpcfw3hv0010s713b5i1pa8g" target="_blank"><span style="color: #0000ff; text-decoration-color: #0000ff; text-decoration: underline">https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/datasets/cmpcfw3hv0010s713b5i1pa8g</span></a>
</pre>
```

## Cell 12 - code

```python
dataset  # Display the dataset object to verify its state in the notebook
```

### Outputs

Output type: execute_result

```text
EvaluationDataset(test_cases=[], goldens=[Golden(input='What is MCP', actual_output=None, expected_output='The Model Context Protocol (MCP) addresses this challenge by providing a standardized way for LLMs to connect with external data sources and toolsâ€”essentially a â€œuniversal remoteâ€ for AI apps. Released by Anthropic as an open-source protocol, MCP builds on existing function calling by eliminating the need for custom integration between LLMs and other apps.', context=None, retrieval_context=None, additional_metadata=None, comments=None, tools_called=None, expected_tools=None, source_file=None, name=None, custom_column_key_values=None, multimodal=False, images_mapping=None), Golden(input='What is Relationship between function calling & Model Context Protocol', actual_output=None, expected_output='The Model Context Protocol (MCP) builds on top of function calling, a well-established feature that allows large language models (LLMs) to invoke predetermined functions based on user requests. MCP simplifies and standardizes the development process by connecting AI applications to context while leveraging function calling to make API interactions more consistent across different applications and model vendors.', context=None, retrieval_context=None, additional_metadata=None, comments=None, tools_called=None, expected_tools=None, source_file=None, name=None, custom_column_key_values=None, multimodal=False, images_mapping=None), Golden(input='What are the core components of MCP, just give the heading', actual_output=None, expected_output=' \n                    - MCP Client\n                    - MCP Servers\n                    - Protocol Handshake\n                    - Capability Discovery\n                ', context=None, retrieval_context=None, additional_metadata=None, comments=None, tools_called=None, expected_tools=None, source_file=None, name=None, custom_column_key_values=None, multimodal=False, images_mapping=None)], _alias=None, _id=None, _multi_turn=False)
```

## Cell 13 - code

```python
from langchain_classic.chains import RetrievalQA # changed this line from from langchain.chains import RetrievalQA  # Import legacy RetrievalQA class to quickly bundle retriever and LLM

# It is going to use the LLM and Vector database stored information (RAG)
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)  # Instantiate qa_chain using the configured llama model and Chroma retriever
```

## Cell 14 - code

```python
response = qa_chain("What is MCP?")  # Query the legacy QA chain to retrieve context and generate response for "What is MCP?"
response  # Display the complete output dictionary (contains 'query' and 'result') in the notebook
```

### Outputs

Output type: stream

Name: stderr

```text
C:\Users\SwapnilRChhabilwad\AppData\Local\Temp\ipykernel_17224\3662975142.py:1: LangChainDeprecationWarning: The method `Chain.__call__` was deprecated in langchain-classic 0.1.0 and will be removed in 2.0.0. Use `invoke` instead.
  response = qa_chain("What is MCP?")
```

Output type: execute_result

```text
{'query': 'What is MCP?',
 'result': "MCP stands for Model Context Protocol. It's a standardized protocol that enables quick and seamless communication between AI models (LLMs) and host applications, allowing for more efficient and consistent development of AI-powered applications."}
```

## Cell 15 - code

```python
# Is the data which is stored in Vector DB
retrieved_document = retrieve_and_format("What is MCP")  # Retrieve related document chunks from vector DB using the helper function
print(retrieved_document)  # Output the formatted retrieved context chunks to verify quality
```

### Outputs

Output type: stream

Name: stdout

```text
## Why this matters

not mutually exclusive with MCP; the new protocol simply standardizes how this API feature works, adding context for the LLM. This is achieved by streaming tool definitions (including their capabilities, data stores, and possible prompts) to LLMs from the MCP server.Â Without MCP, when you use a function call directly with an LLM API, you need to:Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.Implement handlers (the

What Is the Model Context Protocol (MCP) and How It WorksSkip to main contentArrow RightGet your complimentary copy of the Gartner Report: IAM Adapts to Secure and Enable AI Agents. Let's go >Log InUser CircleProductUse CasesDevelopersCustomersResourcesCompanyPricingSign upArrow RightBook a demoArrow Right# Contents

## Summary
Explains the Model Context Protocol (MCP), how it standardizes LLM integration with external systems, and its client-server architecture.

known as Codeium, an IDE with MCP support through the Cascade clientContinue: Open-source AI coding companion for JetBrains and VS CodeVisual Studio Code: Microsoftâ€™s IDE, which added MCP support in June 2025JetBrains IDEs: Full coding suite that added AI Assistant MCP integration in August 2025Xcode: Appleâ€™s IDE, which received MCP support through GitHub Copilot in August 2025Eclipse: Open-source IDE with MCP support through GitHub Copilot as of August 2025Zed: Performance-focused code editor
```

## Cell 16 - code

```python
def query_with_context(question):  # Define a helper function to retrieve context and generate answer simultaneously
    retrieved_document = retrieve_and_format(question)  # Fetch and format the retrieved knowledge chunks from Chroma
    response = qa_chain.run(question)  # Trigger the RAG chain run to fetch the core string response
    return retrieved_document, response  # Return the tuple of retrieved document context and actual generated output
```

## Cell 17 - code

```python
actual, context = query_with_context("What is MCP")  # Execute the query_with_context helper function for "What is MCP"

actual, context  # Output the actual generated response and retrieved context to confirm successful extraction
```

### Outputs

Output type: stream

Name: stderr

```text
C:\Users\SwapnilRChhabilwad\AppData\Local\Temp\ipykernel_17224\2296904857.py:3: LangChainDeprecationWarning: The method `Chain.run` was deprecated in langchain-classic 0.1.0 and will be removed in 2.0.0. Use `invoke` instead.
  response = qa_chain.run(question)
```

Output type: execute_result

```text
("## Why this matters\n\nnot mutually exclusive with MCP; the new protocol simply standardizes how this API feature works, adding context for the LLM. This is achieved by streaming tool definitions (including their capabilities, data stores, and possible prompts) to LLMs from the MCP server.\xa0Without MCP, when you use a function call directly with an LLM API, you need to:Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.Implement handlers (the\n\nWhat Is the Model Context Protocol (MCP) and How It WorksSkip to main contentArrow RightGet your complimentary copy of the Gartner Report: IAM Adapts to Secure and Enable AI Agents. Let's go >Log InUser CircleProductUse CasesDevelopersCustomersResourcesCompanyPricingSign upArrow RightBook a demoArrow Right# Contents\n\n## Summary\nExplains the Model Context Protocol (MCP), how it standardizes LLM integration with external systems, and its client-server architecture.\n\nknown as Codeium, an IDE with MCP support through the Cascade clientContinue: Open-source AI coding companion for JetBrains and VS CodeVisual Studio Code: Microsoftâ€™s IDE, which added MCP support in June 2025JetBrains IDEs: Full coding suite that added AI Assistant MCP integration in August 2025Xcode: Appleâ€™s IDE, which received MCP support through GitHub Copilot in August 2025Eclipse: Open-source IDE with MCP support through GitHub Copilot as of August 2025Zed: Performance-focused code editor",
 "I don't know what the Model Context Protocol (MCP) specifically refers to, but based on the context provided in the text, it appears to be a protocol or standard that standardizes how Large Language Models (LLMs) interact with external systems and tools. It seems to involve streaming tool definitions and capabilities to LLMs from a server, which can improve integration and context for the model.")
```

## Cell 18 - markdown

### Creating LLMTestCase with Goldens

## Cell 19 - code

```python
from deepeval.dataset import Golden  # Import Golden to manage inputs and ground-truth references
from deepeval.test_case import LLMTestCase  # Import LLMTestCase to bundle RAG outputs for DeepEval metrics
from typing import List  # Import List type hint for clean signatures


def convert_goldens_to_test_cases(goldens: List[Golden]) -> List[LLMTestCase]:  # Define helper function to dynamically generate test cases
    test_cases = []  # Initialize empty list to accumulate executable test cases
    for golden in goldens:  # Loop through the list of pulled Golden reference cases
        context, rag_response = query_with_context(golden.input)  # Run the RAG pipeline dynamically for each Golden's input prompt
        test_case = LLMTestCase(  # Construct an LLMTestCase with all RAG attributes
            input=golden.input,  # Pass the user query prompt
            actual_output=rag_response,  # Pass the dynamic response generated by the qa_chain
            expected_output=golden.expected_output,  # Pass the benchmark reference expected answer
            retrieval_context=[context],  # Pass the retrieved document chunks as a list
        )  # Close LLMTestCase instantiation
        test_cases.append(test_case)  # Append the created test case to our list
    return test_cases  # Return the complete list of compiled test cases

data = convert_goldens_to_test_cases(dataset.goldens)  # Convert the dataset goldens into executable test cases using our RAG pipeline
```

## Cell 20 - code

```python
data  # Display the compiled list of executable test cases to verify their parameters in the notebook
```

### Outputs

Output type: execute_result

```text
[LLMTestCase(input='What is MCP', actual_output="I don't know what MCP specifically refers to in this context. The text mentions the Model Context Protocol (MCP) but doesn't provide a clear definition or explanation of what it is. It appears to be related to integrating Large Language Models (LLMs) with external systems, but more information would be needed to provide a definitive answer.", expected_output='The Model Context Protocol (MCP) addresses this challenge by providing a standardized way for LLMs to connect with external data sources and toolsâ€”essentially a â€œuniversal remoteâ€ for AI apps. Released by Anthropic as an open-source protocol, MCP builds on existing function calling by eliminating the need for custom integration between LLMs and other apps.', context=None, retrieval_context=["## Why this matters\n\nnot mutually exclusive with MCP; the new protocol simply standardizes how this API feature works, adding context for the LLM. This is achieved by streaming tool definitions (including their capabilities, data stores, and possible prompts) to LLMs from the MCP server.\xa0Without MCP, when you use a function call directly with an LLM API, you need to:Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.Implement handlers (the\n\nWhat Is the Model Context Protocol (MCP) and How It WorksSkip to main contentArrow RightGet your complimentary copy of the Gartner Report: IAM Adapts to Secure and Enable AI Agents. Let's go >Log InUser CircleProductUse CasesDevelopersCustomersResourcesCompanyPricingSign upArrow RightBook a demoArrow Right# Contents\n\n## Summary\nExplains the Model Context Protocol (MCP), how it standardizes LLM integration with external systems, and its client-server architecture.\n\nknown as Codeium, an IDE with MCP support through the Cascade clientContinue: Open-source AI coding companion for JetBrains and VS CodeVisual Studio Code: Microsoftâ€™s IDE, which added MCP support in June 2025JetBrains IDEs: Full coding suite that added AI Assistant MCP integration in August 2025Xcode: Appleâ€™s IDE, which received MCP support through GitHub Copilot in August 2025Eclipse: Open-source IDE with MCP support through GitHub Copilot as of August 2025Zed: Performance-focused code editor"], metadata=None, tools_called=None, comments=None, expected_tools=None, token_cost=None, completion_time=None, multimodal=False, name=None, tags=None, mcp_servers=None, mcp_tools_called=None, mcp_resources_called=None, mcp_prompts_called=None, custom_column_key_values=None),
 LLMTestCase(input='What is Relationship between function calling & Model Context Protocol', actual_output="According to the text, the Model Context Protocol (MCP) doesn't replace or solve the issue of inconsistent integrations through function calling. Instead, it standardizes how this API feature works by adding context for the Large Language Model (LLM). \n\nIn other words, MCP builds upon function calling as a way to make development simpler and more consistent, but it's not mutually exclusive with function calling.", expected_output='The Model Context Protocol (MCP) builds on top of function calling, a well-established feature that allows large language models (LLMs) to invoke predetermined functions based on user requests. MCP simplifies and standardizes the development process by connecting AI applications to context while leveraging function calling to make API interactions more consistent across different applications and model vendors.', context=None, retrieval_context=["while building on top of function callingâ€”the primary method for calling APIs from LLMsâ€”to make development simpler and more consistent.\xa0Relationship between function calling & Model Context ProtocolFunction calling, which allows LLMs to invoke predetermined functions based on user requests, is a well-established feature of modern AI models. Sometimes referred to as â€œtool use,â€ function calling is not mutually exclusive with MCP; the new protocol simply standardizes how this API feature works,\n\nsimilar functions in totally unexpected ways, creating unpredictable or undesirable results. This fragmentation can lead to end user confusion or frustration as different developers and companies implement inconsistent integrations.However, itâ€™s important to understand that MCP doesnâ€™t solve the NxM problem by simply replacing the integration methods that came before. It connects AI apps to context while building on top of function callingâ€”the primary method for calling APIs from LLMsâ€”to make\n\nexecuting them.Creating a universal, plug-and-play format where any AI app can use any tool without custom integration code.You might be familiar with AI apps that use function calling, like Custom GPTs using GPT Actions. A Custom GPT can determine which API call resolves the user's prompt, create the necessary JSON, then make the API call with it. While this allows some purpose-built tooling, itâ€™s bound to OpenAIâ€™s ecosystem. MCP brings similar capabilities to any AI application that\n\nnot mutually exclusive with MCP; the new protocol simply standardizes how this API feature works, adding context for the LLM. This is achieved by streaming tool definitions (including their capabilities, data stores, and possible prompts) to LLMs from the MCP server.\xa0Without MCP, when you use a function call directly with an LLM API, you need to:Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.Implement handlers (the"], metadata=None, tools_called=None, comments=None, expected_tools=None, token_cost=None, completion_time=None, multimodal=False, name=None, tags=None, mcp_servers=None, mcp_tools_called=None, mcp_resources_called=None, mcp_prompts_called=None, custom_column_key_values=None),
 LLMTestCase(input='What are the core components of MCP, just give the heading', actual_output='Model Context Protocol (MCP) Core Components', expected_output=' \n                    - MCP Client\n                    - MCP Servers\n                    - Protocol Handshake\n                    - Capability Discovery\n                ', context=None, retrieval_context=["What Is the Model Context Protocol (MCP) and How It WorksSkip to main contentArrow RightGet your complimentary copy of the Gartner Report: IAM Adapts to Secure and Enable AI Agents. Let's go >Log InUser CircleProductUse CasesDevelopersCustomersResourcesCompanyPricingSign upArrow RightBook a demoArrow Right# Contents\n\n## Summary\nExplains the Model Context Protocol (MCP), how it standardizes LLM integration with external systems, and its client-server architecture.\n\nknown as Codeium, an IDE with MCP support through the Cascade clientContinue: Open-source AI coding companion for JetBrains and VS CodeVisual Studio Code: Microsoftâ€™s IDE, which added MCP support in June 2025JetBrains IDEs: Full coding suite that added AI Assistant MCP integration in August 2025Xcode: Appleâ€™s IDE, which received MCP support through GitHub Copilot in August 2025Eclipse: Open-source IDE with MCP support through GitHub Copilot as of August 2025Zed: Performance-focused code editor\n\nof ContentsLLM isolation & the NxM problemMCP architecture and core componentsHow MCP worksMCP client & server ecosystemSecurity considerations for MCP serversConclusionIdentity and auth news.  Straight to your inbox.SubscribeSummarize with AI Don't have the time to read the entire post? Our human writers will be sad, but we understand. Summarize the post with your preferred LLM here instead.Summarize with AILarge language models (LLMs) like Claude, ChatGPT, Gemini, and Llama have completely\n\nnot mutually exclusive with MCP; the new protocol simply standardizes how this API feature works, adding context for the LLM. This is achieved by streaming tool definitions (including their capabilities, data stores, and possible prompts) to LLMs from the MCP server.\xa0Without MCP, when you use a function call directly with an LLM API, you need to:Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.Implement handlers (the"], metadata=None, tools_called=None, comments=None, expected_tools=None, token_cost=None, completion_time=None, multimodal=False, name=None, tags=None, mcp_servers=None, mcp_tools_called=None, mcp_resources_called=None, mcp_prompts_called=None, custom_column_key_values=None)]
```

## Cell 21 - code

```python
import deepeval.metrics  # Import the metrics module from deepeval to grade various parameters of LLM performance


deepeval.evaluate(  # Execute batch evaluation sweep on the compiled test cases
    data,   # Pass the list of compiled test cases
    metrics= [  # Run a comprehensive suite of advanced RAG evaluation metrics
        deepeval.metrics.AnswerRelevancyMetric(),  # Check if generated answers match queries without filler
        deepeval.metrics.FaithfulnessMetric(),  # Check if generated answers are grounded in context without hallucinating
        deepeval.metrics.ContextualPrecisionMetric(),  # Check if retrieved chunks are ranked effectively
        deepeval.metrics.ContextualRelevancyMetric()  # Check if retrieved chunks actually contain relevant information
    ]  # Close metrics list
)  # Close evaluate function
```

### Outputs

Output type: display_data

```text
âœ¨ You're running DeepEval's latest [38;2;106;0;255mAnswer Relevancy Metric[0m! [1;38;2;55;65;81m([0m[38;2;55;65;81musing gpt-4o-mini [0m[1;38;2;55;65;81m([0m[38;2;55;65;81mAzure[0m[1;38;2;55;65;81m)[0m[38;2;55;65;81m, [0m[38;2;55;65;81mstrict[0m[38;2;55;65;81m=[0m[3;38;2;55;65;81mFalse[0m[38;2;55;65;81m, [0m
[38;2;55;65;81masync_mode[0m[38;2;55;65;81m=[0m[3;38;2;55;65;81mTrue[0m[1;38;2;55;65;81m)[0m[38;2;55;65;81m...[0m
```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">âœ¨ You're running DeepEval's latest <span style="color: #6a00ff; text-decoration-color: #6a00ff">Answer Relevancy Metric</span>! <span style="color: #374151; text-decoration-color: #374151; font-weight: bold">(</span><span style="color: #374151; text-decoration-color: #374151">using gpt-4o-mini </span><span style="color: #374151; text-decoration-color: #374151; font-weight: bold">(</span><span style="color: #374151; text-decoration-color: #374151">Azure</span><span style="color: #374151; text-decoration-color: #374151; font-weight: bold">)</span><span style="color: #374151; text-decoration-color: #374151">, </span><span style="color: #374151; text-decoration-color: #374151">strict</span><span style="color: #374151; text-decoration-color: #374151">=</span><span style="color: #374151; text-decoration-color: #374151; font-style: italic">False</span><span style="color: #374151; text-decoration-color: #374151">, </span>
<span style="color: #374151; text-decoration-color: #374151">async_mode</span><span style="color: #374151; text-decoration-color: #374151">=</span><span style="color: #374151; text-decoration-color: #374151; font-style: italic">True</span><span style="color: #374151; text-decoration-color: #374151; font-weight: bold">)</span><span style="color: #374151; text-decoration-color: #374151">...</span>
</pre>
```

Output type: display_data

```text
âœ¨ You're running DeepEval's latest [38;2;106;0;255mFaithfulness Metric[0m! [1;38;2;55;65;81m([0m[38;2;55;65;81musing gpt-4o-mini [0m[1;38;2;55;65;81m([0m[38;2;55;65;81mAzure[0m[1;38;2;55;65;81m)[0m[38;2;55;65;81m, [0m[38;2;55;65;81mstrict[0m[38;2;55;65;81m=[0m[3;38;2;55;65;81mFalse[0m[38;2;55;65;81m, [0m
[38;2;55;65;81masync_mode[0m[38;2;55;65;81m=[0m[3;38;2;55;65;81mTrue[0m[1;38;2;55;65;81m)[0m[38;2;55;65;81m...[0m
```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">âœ¨ You're running DeepEval's latest <span style="color: #6a00ff; text-decoration-color: #6a00ff">Faithfulness Metric</span>! <span style="color: #374151; text-decoration-color: #374151; font-weight: bold">(</span><span style="color: #374151; text-decoration-color: #374151">using gpt-4o-mini </span><span style="color: #374151; text-decoration-color: #374151; font-weight: bold">(</span><span style="color: #374151; text-decoration-color: #374151">Azure</span><span style="color: #374151; text-decoration-color: #374151; font-weight: bold">)</span><span style="color: #374151; text-decoration-color: #374151">, </span><span style="color: #374151; text-decoration-color: #374151">strict</span><span style="color: #374151; text-decoration-color: #374151">=</span><span style="color: #374151; text-decoration-color: #374151; font-style: italic">False</span><span style="color: #374151; text-decoration-color: #374151">, </span>
<span style="color: #374151; text-decoration-color: #374151">async_mode</span><span style="color: #374151; text-decoration-color: #374151">=</span><span style="color: #374151; text-decoration-color: #374151; font-style: italic">True</span><span style="color: #374151; text-decoration-color: #374151; font-weight: bold">)</span><span style="color: #374151; text-decoration-color: #374151">...</span>
</pre>
```

Output type: display_data

```text
âœ¨ You're running DeepEval's latest [38;2;106;0;255mContextual Precision Metric[0m! [1;38;2;55;65;81m([0m[38;2;55;65;81musing gpt-4o-mini [0m[1;38;2;55;65;81m([0m[38;2;55;65;81mAzure[0m[1;38;2;55;65;81m)[0m[38;2;55;65;81m, [0m[38;2;55;65;81mstrict[0m[38;2;55;65;81m=[0m[3;38;2;55;65;81mFalse[0m[38;2;55;65;81m, [0m
[38;2;55;65;81masync_mode[0m[38;2;55;65;81m=[0m[3;38;2;55;65;81mTrue[0m[1;38;2;55;65;81m)[0m[38;2;55;65;81m...[0m
```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">âœ¨ You're running DeepEval's latest <span style="color: #6a00ff; text-decoration-color: #6a00ff">Contextual Precision Metric</span>! <span style="color: #374151; text-decoration-color: #374151; font-weight: bold">(</span><span style="color: #374151; text-decoration-color: #374151">using gpt-4o-mini </span><span style="color: #374151; text-decoration-color: #374151; font-weight: bold">(</span><span style="color: #374151; text-decoration-color: #374151">Azure</span><span style="color: #374151; text-decoration-color: #374151; font-weight: bold">)</span><span style="color: #374151; text-decoration-color: #374151">, </span><span style="color: #374151; text-decoration-color: #374151">strict</span><span style="color: #374151; text-decoration-color: #374151">=</span><span style="color: #374151; text-decoration-color: #374151; font-style: italic">False</span><span style="color: #374151; text-decoration-color: #374151">, </span>
<span style="color: #374151; text-decoration-color: #374151">async_mode</span><span style="color: #374151; text-decoration-color: #374151">=</span><span style="color: #374151; text-decoration-color: #374151; font-style: italic">True</span><span style="color: #374151; text-decoration-color: #374151; font-weight: bold">)</span><span style="color: #374151; text-decoration-color: #374151">...</span>
</pre>
```

Output type: display_data

```text
âœ¨ You're running DeepEval's latest [38;2;106;0;255mContextual Relevancy Metric[0m! [1;38;2;55;65;81m([0m[38;2;55;65;81musing gpt-4o-mini [0m[1;38;2;55;65;81m([0m[38;2;55;65;81mAzure[0m[1;38;2;55;65;81m)[0m[38;2;55;65;81m, [0m[38;2;55;65;81mstrict[0m[38;2;55;65;81m=[0m[3;38;2;55;65;81mFalse[0m[38;2;55;65;81m, [0m
[38;2;55;65;81masync_mode[0m[38;2;55;65;81m=[0m[3;38;2;55;65;81mTrue[0m[1;38;2;55;65;81m)[0m[38;2;55;65;81m...[0m
```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">âœ¨ You're running DeepEval's latest <span style="color: #6a00ff; text-decoration-color: #6a00ff">Contextual Relevancy Metric</span>! <span style="color: #374151; text-decoration-color: #374151; font-weight: bold">(</span><span style="color: #374151; text-decoration-color: #374151">using gpt-4o-mini </span><span style="color: #374151; text-decoration-color: #374151; font-weight: bold">(</span><span style="color: #374151; text-decoration-color: #374151">Azure</span><span style="color: #374151; text-decoration-color: #374151; font-weight: bold">)</span><span style="color: #374151; text-decoration-color: #374151">, </span><span style="color: #374151; text-decoration-color: #374151">strict</span><span style="color: #374151; text-decoration-color: #374151">=</span><span style="color: #374151; text-decoration-color: #374151; font-style: italic">False</span><span style="color: #374151; text-decoration-color: #374151">, </span>
<span style="color: #374151; text-decoration-color: #374151">async_mode</span><span style="color: #374151; text-decoration-color: #374151">=</span><span style="color: #374151; text-decoration-color: #374151; font-style: italic">True</span><span style="color: #374151; text-decoration-color: #374151; font-weight: bold">)</span><span style="color: #374151; text-decoration-color: #374151">...</span>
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
[31mâ”‚[0m  â”œâ”€â”€ [1;36m  [0m[1;36mInput:          [0m[1;36m  [0m  What is MCP                                                                          [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m  [0m[1;36mActual Output:  [0m[1;36m  [0m  I don't know what MCP specifically refers to in this context. The text mentions      [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                    [0m  the Model Context Protocol (MCP) but doesn't provide a clear definition or           [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                    [0m  explanation of what it is. It appears to be related to integrating Large Language    [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                    [0m  Models (LLMs) with external systems, but more information would be needed to         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                    [0m  provide a definitive answer.                                                         [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m  [0m[1;36mExpected Output:[0m[1;36m  [0m  The Model Context Protocol (MCP) addresses this challenge by providing a             [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                    [0m  standardized way for LLMs to connect with external data sources and                  [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                    [0m  toolsâ€”essentially a â€œuniversal remoteâ€ for AI apps. Released by Anthropic as an      [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                    [0m  open-source protocol, MCP builds on existing function calling by eliminating the     [31mâ”‚[0m
[31mâ”‚[0m  â”‚   [1;36m                    [0m  need for custom integration between LLMs and other apps.                             [31mâ”‚[0m
[31mâ”‚[0m  â””â”€â”€ [3mMetrics                                                                                                  [0m  [31mâ”‚[0m
[31mâ”‚[0m      [1;38;2;106;0;255m [0m[1;38;2;106;0;255mStatus[0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mMetric              [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mScore[0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mThreshold[0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mReason                                             [0m[1;38;2;106;0;255m [0m  [31mâ”‚[0m
[31mâ”‚[0m      â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”  [31mâ”‚[0m
[31mâ”‚[0m        [1;32mPASS[0m  â”‚ Answer Relevancy     â”‚ 0.75  â”‚ 0.50      â”‚ The score is 0.75 because while the response li...    [31mâ”‚[0m
[31mâ”‚[0m        [1;32mPASS[0m  â”‚ Faithfulness         â”‚ 1.00  â”‚ 0.50      â”‚ The score is 1.00 because there are no contradi...    [31mâ”‚[0m
[31mâ”‚[0m        [1;32mPASS[0m  â”‚ Contextual Precision â”‚ 1.00  â”‚ 0.50      â”‚ The score is 1.00 because the first node provid...    [31mâ”‚[0m
[31mâ”‚[0m        [1;31mFAIL[0m  â”‚ Contextual Relevancy â”‚ 0.27  â”‚ 0.50      â”‚ The score is 0.27 because while there are relevant    [31mâ”‚[0m
[31mâ”‚[0m              â”‚                      â”‚       â”‚           â”‚ statements that explain the Model Context Protocol    [31mâ”‚[0m
[31mâ”‚[0m              â”‚                      â”‚       â”‚           â”‚ (MCP) and its integration with external systems,      [31mâ”‚[0m
[31mâ”‚[0m              â”‚                      â”‚       â”‚           â”‚ such as 'Explains the Model Context Protocol (MCP),   [31mâ”‚[0m
[31mâ”‚[0m              â”‚                      â”‚       â”‚           â”‚ how it standardizes LLM integration with external     [31mâ”‚[0m
[31mâ”‚[0m              â”‚                      â”‚       â”‚           â”‚ systems,' the majority of the context focuses on      [31mâ”‚[0m
[31mâ”‚[0m              â”‚                      â”‚       â”‚           â”‚ unrelated aspects like IDE compatibility and          [31mâ”‚[0m
[31mâ”‚[0m              â”‚                      â”‚       â”‚           â”‚ support, which do not define what MCP is.             [31mâ”‚[0m
[31mâ”‚[0m                                                                                                                 [31mâ”‚[0m
[31mâ•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯[0m
[38;2;25;227;160mâ•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®[0m
[38;2;25;227;160mâ”‚[0m [1;38;2;25;227;160mâœ… test_case_1 (Passed 4 metrics)[0m                                                                               [38;2;25;227;160mâ”‚[0m
[38;2;25;227;160mâ•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯[0m
[38;2;25;227;160mâ•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®[0m
[38;2;25;227;160mâ”‚[0m [1;38;2;25;227;160mâœ… test_case_2 (Passed 4 metrics)[0m                                                                               [38;2;25;227;160mâ”‚[0m
[38;2;25;227;160mâ•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯[0m
[38;2;106;0;255mâ•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®[0m
[38;2;106;0;255mâ”‚[0m [1;3mAggregate Metrics[0m[3m                                                                                              [0m [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ”‚[0m [3m                                                                                                               [0m [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ”‚[0m [1;38;2;106;0;255m [0m[1;38;2;106;0;255mMetric                                    [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mAverage Score               [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mPass Rate          [0m[1;38;2;106;0;255m [0mâ”ƒ[1;38;2;106;0;255m [0m[1;38;2;106;0;255mTotal      [0m[1;38;2;106;0;255m [0m [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ”‚[0m â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â” [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ”‚[0m  Answer Relevancy                           â”‚ 0.83                         â”‚ 100.00%             â”‚ 3            [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ”‚[0m  Faithfulness                               â”‚ 0.92                         â”‚ 100.00%             â”‚ 3            [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ”‚[0m  Contextual Precision                       â”‚ 1.00                         â”‚ 100.00%             â”‚ 3            [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ”‚[0m  Contextual Relevancy                       â”‚ 0.51                         â”‚ 66.67%              â”‚ 3            [38;2;106;0;255mâ”‚[0m
[38;2;106;0;255mâ•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯[0m
```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">â•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®
â”‚ <span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold">ðŸš€ DeepEval Evaluation Results</span>                                                                                  â”‚
â•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯
<span style="color: #800000; text-decoration-color: #800000">â•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>                                                                                                                 <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  <span style="color: #800000; text-decoration-color: #800000; font-weight: bold">âŒ test_case_0</span>                                                                                                 <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”œâ”€â”€ <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">  Input:            </span>  What is MCP                                                                          <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">  Actual Output:    </span>  I don't know what MCP specifically refers to in this context. The text mentions      <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                    </span>  the Model Context Protocol (MCP) but doesn't provide a clear definition or           <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                    </span>  explanation of what it is. It appears to be related to integrating Large Language    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                    </span>  Models (LLMs) with external systems, but more information would be needed to         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                    </span>  provide a definitive answer.                                                         <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">  Expected Output:  </span>  The Model Context Protocol (MCP) addresses this challenge by providing a             <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                    </span>  standardized way for LLMs to connect with external data sources and                  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                    </span>  toolsâ€”essentially a â€œuniversal remoteâ€ for AI apps. Released by Anthropic as an      <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                    </span>  open-source protocol, MCP builds on existing function calling by eliminating the     <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â”‚   <span style="color: #008080; text-decoration-color: #008080; font-weight: bold">                    </span>  need for custom integration between LLMs and other apps.                             <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>  â””â”€â”€ <span style="font-style: italic">Metrics                                                                                                  </span>  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>      <span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Status </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Metric               </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Score </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Threshold </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Reason                                              </span>  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>      â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”  <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>        <span style="color: #008000; text-decoration-color: #008000; font-weight: bold">PASS</span>  â”‚ Answer Relevancy     â”‚ 0.75  â”‚ 0.50      â”‚ The score is 0.75 because while the response li...    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>        <span style="color: #008000; text-decoration-color: #008000; font-weight: bold">PASS</span>  â”‚ Faithfulness         â”‚ 1.00  â”‚ 0.50      â”‚ The score is 1.00 because there are no contradi...    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>        <span style="color: #008000; text-decoration-color: #008000; font-weight: bold">PASS</span>  â”‚ Contextual Precision â”‚ 1.00  â”‚ 0.50      â”‚ The score is 1.00 because the first node provid...    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>        <span style="color: #800000; text-decoration-color: #800000; font-weight: bold">FAIL</span>  â”‚ Contextual Relevancy â”‚ 0.27  â”‚ 0.50      â”‚ The score is 0.27 because while there are relevant    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                      â”‚       â”‚           â”‚ statements that explain the Model Context Protocol    <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                      â”‚       â”‚           â”‚ (MCP) and its integration with external systems,      <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                      â”‚       â”‚           â”‚ such as 'Explains the Model Context Protocol (MCP),   <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                      â”‚       â”‚           â”‚ how it standardizes LLM integration with external     <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                      â”‚       â”‚           â”‚ systems,' the majority of the context focuses on      <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                      â”‚       â”‚           â”‚ unrelated aspects like IDE compatibility and          <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>              â”‚                      â”‚       â”‚           â”‚ support, which do not define what MCP is.             <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â”‚</span>                                                                                                                 <span style="color: #800000; text-decoration-color: #800000">â”‚</span>
<span style="color: #800000; text-decoration-color: #800000">â•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯</span>
<span style="color: #19e3a0; text-decoration-color: #19e3a0">â•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®</span>
<span style="color: #19e3a0; text-decoration-color: #19e3a0">â”‚</span> <span style="color: #19e3a0; text-decoration-color: #19e3a0; font-weight: bold">âœ… test_case_1 (Passed 4 metrics)</span>                                                                               <span style="color: #19e3a0; text-decoration-color: #19e3a0">â”‚</span>
<span style="color: #19e3a0; text-decoration-color: #19e3a0">â•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯</span>
<span style="color: #19e3a0; text-decoration-color: #19e3a0">â•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®</span>
<span style="color: #19e3a0; text-decoration-color: #19e3a0">â”‚</span> <span style="color: #19e3a0; text-decoration-color: #19e3a0; font-weight: bold">âœ… test_case_2 (Passed 4 metrics)</span>                                                                               <span style="color: #19e3a0; text-decoration-color: #19e3a0">â”‚</span>
<span style="color: #19e3a0; text-decoration-color: #19e3a0">â•°â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•¯</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â•­â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â•®</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span> <span style="font-weight: bold; font-style: italic">Aggregate Metrics</span><span style="font-style: italic">                                                                                              </span> <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span> <span style="font-style: italic">                                                                                                               </span> <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span> <span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Metric                                     </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Average Score                </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Pass Rate           </span>â”ƒ<span style="color: #6a00ff; text-decoration-color: #6a00ff; font-weight: bold"> Total       </span> <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span> â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â•‡â”â”â”â”â”â”â”â”â”â”â”â”â” <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>  Answer Relevancy                           â”‚ 0.83                         â”‚ 100.00%             â”‚ 3            <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>  Faithfulness                               â”‚ 0.92                         â”‚ 100.00%             â”‚ 3            <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>  Contextual Precision                       â”‚ 1.00                         â”‚ 100.00%             â”‚ 3            <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
<span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>  Contextual Relevancy                       â”‚ 0.51                         â”‚ 66.67%              â”‚ 3            <span style="color: #6a00ff; text-decoration-color: #6a00ff">â”‚</span>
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
Â» ]8;id=14810511;https://deepeval.com/docs/evaluation-prompts\[1;34mLog hyperparameters[0m]8;;\ to attribute prompts and models to your test runs.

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
]8;id=14810514;https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpch4wm9001ao913msf7q38d/test-cases\[4;94mhttps://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpch4wm9001ao913msf7q38d/test-cases[0m]8;;\
```

```html
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="color: #05f58d; text-decoration-color: #05f58d">âœ“</span> Done ðŸŽ‰! View results on 
<a href="https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpch4wm9001ao913msf7q38d/test-cases" target="_blank"><span style="color: #0000ff; text-decoration-color: #0000ff; text-decoration: underline">https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpch4wm9001ao913msf7q38d/test-cases</span></a>
</pre>
```

Output type: execute_result

```text
EvaluationResult(test_results=[TestResult(name='test_case_1', success=True, metrics_data=[MetricData(name='Answer Relevancy', threshold=0.5, success=True, score=0.75, reason='The score is 0.75 because while the response touches on the limitations of MCP in relation to function calling, it fails to directly address the specific relationship between the two concepts. This lack of direct relevance prevents a higher score, but the information provided is still somewhat related to the topic.', strict_mode=False, evaluation_model='gpt-4o-mini (Azure)', error=None, evaluation_cost=0.00036509999999999993, verbose_logs='Statements:\n[\n    "The Model Context Protocol (MCP) doesn\'t replace or solve the issue of inconsistent integrations through function calling.",\n    "MCP standardizes how the API feature works by adding context for the Large Language Model (LLM).",\n    "MCP builds upon function calling to make development simpler and more consistent.",\n    "MCP is not mutually exclusive with function calling."\n] \n \nVerdicts:\n[\n    {\n        "verdict": "no",\n        "reason": "The statement discusses the limitations of MCP in relation to function calling but does not directly address the relationship between them."\n    },\n    {\n        "verdict": "yes",\n        "reason": "This statement explains how MCP enhances the function calling feature, making it relevant to the input."\n    },\n    {\n        "verdict": "yes",\n        "reason": "This statement indicates that MCP is built on function calling, which is directly relevant to understanding their relationship."\n    },\n    {\n        "verdict": "yes",\n        "reason": "This statement clarifies that MCP and function calling can coexist, which is relevant to the relationship inquiry."\n    }\n]'), MetricData(name='Faithfulness', threshold=0.5, success=True, score=0.75, reason='The score is 0.75 because the actual output suggests that the MCP does not replace previous integration methods, while the retrieval context indicates that it enhances them, leading to a partial misalignment.', strict_mode=False, evaluation_model='gpt-4o-mini (Azure)', error=None, evaluation_cost=0.0005786999999999999, verbose_logs='Truths (limit=None):\n[\n    "Function calling is a primary method for calling APIs from LLMs.",\n    "Function calling allows LLMs to invoke predetermined functions based on user requests.",\n    "Function calling is sometimes referred to as \'tool use.\'",\n    "Function calling is a well-established feature of modern AI models.",\n    "MCP (Model Context Protocol) standardizes how the function calling API feature works.",\n    "MCP connects AI apps to context while building on top of function calling.",\n    "MCP does not simply replace previous integration methods but enhances them.",\n    "MCP aims to create a universal, plug-and-play format for AI apps to use any tool without custom integration code.",\n    "Custom GPTs can use function calling to determine which API call resolves a user\'s prompt.",\n    "Custom GPTs can create the necessary JSON for API calls.",\n    "MCP brings capabilities similar to function calling to any AI application.",\n    "MCP achieves its functionality by streaming tool definitions to LLMs from the MCP server."\n] \n \nClaims:\n[\n    "The Model Context Protocol (MCP) doesn\'t replace or solve the issue of inconsistent integrations through function calling.",\n    "MCP standardizes how the API feature works by adding context for the Large Language Model (LLM).",\n    "MCP builds upon function calling to make development simpler and more consistent.",\n    "MCP is not mutually exclusive with function calling."\n] \n \nVerdicts:\n[\n    {\n        "verdict": "no",\n        "reason": "The MCP enhances previous integration methods rather than simply not replacing them."\n    },\n    {\n        "verdict": "yes",\n        "reason": null\n    },\n    {\n        "verdict": "yes",\n        "reason": null\n    },\n    {\n        "verdict": "yes",\n        "reason": null\n    }\n]'), MetricData(name='Contextual Precision', threshold=0.5, success=True, score=1.0, reason='The score is 1.00 because the relevant nodes are ranked higher than the irrelevant node. The first node provides a clear explanation of how the Model Context Protocol (MCP) builds on function calling, which is directly relevant to the inquiry. The second node further supports this by detailing how function calling enables LLMs to invoke functions based on user requests, reinforcing the relationship. The third node, ranked lower, discusses integration issues and user confusion, which does not pertain to the relationship being asked about, thus justifying its lower rank.', strict_mode=False, evaluation_model='gpt-4o-mini (Azure)', error=None, evaluation_cost=0.00038924999999999995, verbose_logs='Verdicts:\n[\n    {\n        "verdict": "yes",\n        "reason": "The context explains that the Model Context Protocol (MCP) builds on top of function calling, which is directly relevant to the relationship being asked about."\n    },\n    {\n        "verdict": "yes",\n        "reason": "It mentions that function calling allows LLMs to invoke predetermined functions based on user requests, which is a key aspect of the relationship between function calling and MCP."\n    },\n    {\n        "verdict": "no",\n        "reason": "The latter part of the context discusses issues related to integration and user confusion, which does not directly address the relationship between function calling and MCP."\n    }\n]'), MetricData(name='Contextual Relevancy', threshold=0.5, success=True, score=0.7692307692307693, reason="The score is 0.77 because while there are relevant statements like 'Relationship between function calling & Model Context Protocol' and 'function callingâ€”the primary method for calling APIs from LLMsâ€”to make development simpler and more consistent,' the context also includes irrelevant points about 'fragmentation' and 'end user confusion' that detract from the main topic.", strict_mode=False, evaluation_model='gpt-4o-mini (Azure)', error=None, evaluation_cost=0.0007167, verbose_logs='Verdicts:\n[\n    {\n        "verdicts": [\n            {\n                "statement": "Relationship between function calling & Model Context Protocol",\n                "verdict": "yes",\n                "reason": null\n            },\n            {\n                "statement": "function calling\\u2014the primary method for calling APIs from LLMs\\u2014to make development simpler and more consistent.",\n                "verdict": "yes",\n                "reason": null\n            },\n            {\n                "statement": "Function calling, which allows LLMs to invoke predetermined functions based on user requests, is a well-established feature of modern AI models.",\n                "verdict": "yes",\n                "reason": null\n            },\n            {\n                "statement": "Sometimes referred to as \\u201ctool use,\\u201d function calling is not mutually exclusive with MCP; the new protocol simply standardizes how this API feature works.",\n                "verdict": "yes",\n                "reason": null\n            },\n            {\n                "statement": "This fragmentation can lead to end user confusion or frustration as different developers and companies implement inconsistent integrations.",\n                "verdict": "no",\n                "reason": "The statement discusses \'fragmentation\' and \'end user confusion\' which is not directly relevant to the relationship between function calling and Model Context Protocol."\n            },\n            {\n                "statement": "It connects AI apps to context while building on top of function calling\\u2014the primary method for calling APIs from LLMs\\u2014to make executing them.",\n                "verdict": "yes",\n                "reason": null\n            },\n            {\n                "statement": "Creating a universal, plug-and-play format where any AI app can use any tool without custom integration code.",\n                "verdict": "yes",\n                "reason": null\n            },\n            {\n                "statement": "You might be familiar with AI apps that use function calling, like Custom GPTs using GPT Actions.",\n                "verdict": "yes",\n                "reason": null\n            },\n            {\n                "statement": "A Custom GPT can determine which API call resolves the user\'s prompt, create the necessary JSON, then make the API call with it.",\n                "verdict": "yes",\n                "reason": null\n            },\n            {\n                "statement": "While this allows some purpose-built tooling, it\\u2019s bound to OpenAI\\u2019s ecosystem.",\n                "verdict": "no",\n                "reason": "The statement mentions \'bound to OpenAI\\u2019s ecosystem\' which does not directly relate to the relationship between function calling and Model Context Protocol."\n            },\n            {\n                "statement": "MCP brings similar capabilities to any AI application that is not mutually exclusive with MCP; the new protocol simply standardizes how this API feature works, adding context for the LLM.",\n                "verdict": "yes",\n                "reason": null\n            },\n            {\n                "statement": "This is achieved by streaming tool definitions (including their capabilities, data stores, and possible prompts) to LLMs from the MCP server.",\n                "verdict": "yes",\n                "reason": null\n            },\n            {\n                "statement": "Without MCP, when you use a function call directly with an LLM API, you need to: Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.",\n                "verdict": "no",\n                "reason": "The statement focuses on \'model-specific function schemas\' which is not directly relevant to the relationship between function calling and Model Context Protocol."\n            }\n        ]\n    }\n]')], conversational=False, index=1, multimodal=False, input='What is Relationship between function calling & Model Context Protocol', actual_output="According to the text, the Model Context Protocol (MCP) doesn't replace or solve the issue of inconsistent integrations through function calling. Instead, it standardizes how this API feature works by adding context for the Large Language Model (LLM). \n\nIn other words, MCP builds upon function calling as a way to make development simpler and more consistent, but it's not mutually exclusive with function calling.", expected_output='The Model Context Protocol (MCP) builds on top of function calling, a well-established feature that allows large language models (LLMs) to invoke predetermined functions based on user requests. MCP simplifies and standardizes the development process by connecting AI applications to context while leveraging function calling to make API interactions more consistent across different applications and model vendors.', context=None, retrieval_context=["while building on top of function callingâ€”the primary method for calling APIs from LLMsâ€”to make development simpler and more consistent.\xa0Relationship between function calling & Model Context ProtocolFunction calling, which allows LLMs to invoke predetermined functions based on user requests, is a well-established feature of modern AI models. Sometimes referred to as â€œtool use,â€ function calling is not mutually exclusive with MCP; the new protocol simply standardizes how this API feature works,\n\nsimilar functions in totally unexpected ways, creating unpredictable or undesirable results. This fragmentation can lead to end user confusion or frustration as different developers and companies implement inconsistent integrations.However, itâ€™s important to understand that MCP doesnâ€™t solve the NxM problem by simply replacing the integration methods that came before. It connects AI apps to context while building on top of function callingâ€”the primary method for calling APIs from LLMsâ€”to make\n\nexecuting them.Creating a universal, plug-and-play format where any AI app can use any tool without custom integration code.You might be familiar with AI apps that use function calling, like Custom GPTs using GPT Actions. A Custom GPT can determine which API call resolves the user's prompt, create the necessary JSON, then make the API call with it. While this allows some purpose-built tooling, itâ€™s bound to OpenAIâ€™s ecosystem. MCP brings similar capabilities to any AI application that\n\nnot mutually exclusive with MCP; the new protocol simply standardizes how this API feature works, adding context for the LLM. This is achieved by streaming tool definitions (including their capabilities, data stores, and possible prompts) to LLMs from the MCP server.\xa0Without MCP, when you use a function call directly with an LLM API, you need to:Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.Implement handlers (the"], turns=None, metadata=None), TestResult(name='test_case_0', success=False, metrics_data=[MetricData(name='Answer Relevancy', threshold=0.5, success=True, score=0.75, reason='The score is 0.75 because while the response likely contained some relevant information about MCP, it failed to provide a clear definition or specific details that directly address the question. This lack of clarity and focus on the core inquiry prevents the score from being higher.', strict_mode=False, evaluation_model='gpt-4o-mini (Azure)', error=None, evaluation_cost=0.00031095, verbose_logs='Statements:\n[\n    "MCP refers to the Model Context Protocol.",\n    "The text does not provide a clear definition of MCP.",\n    "MCP appears to be related to integrating Large Language Models (LLMs) with external systems.",\n    "More information is needed to provide a definitive answer."\n] \n \nVerdicts:\n[\n    {\n        "verdict": "yes",\n        "reason": null\n    },\n    {\n        "verdict": "no",\n        "reason": "The statement does not provide a definition or relevant information about MCP."\n    },\n    {\n        "verdict": "yes",\n        "reason": null\n    },\n    {\n        "verdict": "idk",\n        "reason": "The statement suggests uncertainty and does not directly address what MCP is."\n    }\n]'), MetricData(name='Faithfulness', threshold=0.5, success=True, score=1.0, reason='The score is 1.00 because there are no contradictions present, indicating that the actual output aligns perfectly with the retrieval context.', strict_mode=False, evaluation_model='gpt-4o-mini (Azure)', error=None, evaluation_cost=0.0005682, verbose_logs='Truths (limit=None):\n[\n    "The Model Context Protocol (MCP) standardizes LLM integration with external systems.",\n    "MCP uses a client-server architecture.",\n    "Codeium is an IDE that supports MCP through the Cascade client.",\n    "Visual Studio Code added MCP support in June 2025.",\n    "JetBrains IDEs added AI Assistant MCP integration in August 2025.",\n    "Xcode received MCP support through GitHub Copilot in August 2025.",\n    "Eclipse is an open-source IDE that has MCP support through GitHub Copilot as of August 2025.",\n    "Zed is a performance-focused code editor."\n] \n \nClaims:\n[\n    "The text mentions the Model Context Protocol (MCP).",\n    "The text does not provide a clear definition or explanation of what MCP is.",\n    "MCP appears to be related to integrating Large Language Models (LLMs) with external systems.",\n    "More information would be needed to provide a definitive answer about MCP."\n] \n \nVerdicts:\n[\n    {\n        "verdict": "yes",\n        "reason": "The text does not provide a clear definition or explanation of what MCP is, only mentions it in context with integration and architecture."\n    },\n    {\n        "verdict": "yes",\n        "reason": "The text does not provide a clear definition or explanation of what MCP is, only mentions it in context with integration and architecture."\n    },\n    {\n        "verdict": "idk",\n        "reason": "The text does not explicitly state that MCP is related to integrating LLMs with external systems, it only mentions its standardization role."\n    },\n    {\n        "verdict": "idk",\n        "reason": "The text does not provide enough information to determine if more information is needed about MCP."\n    }\n]'), MetricData(name='Contextual Precision', threshold=0.5, success=True, score=1.0, reason='The score is 1.00 because the first node provides a clear and direct explanation of the Model Context Protocol (MCP), which is exactly what the input question asks for. There are no irrelevant nodes present to lower the score, making this a perfect match!', strict_mode=False, evaluation_model='gpt-4o-mini (Azure)', error=None, evaluation_cost=0.00028049999999999993, verbose_logs='Verdicts:\n[\n    {\n        "verdict": "yes",\n        "reason": "The document explains the Model Context Protocol (MCP) and how it standardizes LLM integration with external systems, which directly relates to the question \'What is MCP\'."\n    }\n]'), MetricData(name='Contextual Relevancy', threshold=0.5, success=False, score=0.2727272727272727, reason="The score is 0.27 because while there are relevant statements that explain the Model Context Protocol (MCP) and its integration with external systems, such as 'Explains the Model Context Protocol (MCP), how it standardizes LLM integration with external systems,' the majority of the context focuses on unrelated aspects like IDE compatibility and support, which do not define what MCP is.", strict_mode=False, evaluation_model='gpt-4o-mini (Azure)', error=None, evaluation_cost=0.0006495, verbose_logs='Verdicts:\n[\n    {\n        "verdicts": [\n            {\n                "statement": "Explains the Model Context Protocol (MCP), how it standardizes LLM integration with external systems, and its client-server architecture.",\n                "verdict": "yes",\n                "reason": null\n            },\n            {\n                "statement": "not mutually exclusive with MCP; the new protocol simply standardizes how this API feature works, adding context for the LLM.",\n                "verdict": "yes",\n                "reason": null\n            },\n            {\n                "statement": "This is achieved by streaming tool definitions (including their capabilities, data stores, and possible prompts) to LLMs from the MCP server.",\n                "verdict": "yes",\n                "reason": null\n            },\n            {\n                "statement": "Without MCP, when you use a function call directly with an LLM API, you need to: Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.",\n                "verdict": "no",\n                "reason": "The statement discusses the requirements without MCP, which is not directly relevant to defining what MCP is."\n            },\n            {\n                "statement": "known as Codeium, an IDE with MCP support through the Cascade client.",\n                "verdict": "no",\n                "reason": "The statement refers to Codeium and its support for MCP, which does not define what MCP is."\n            },\n            {\n                "statement": "Open-source AI coding companion for JetBrains and VS Code.",\n                "verdict": "no",\n                "reason": "The statement mentions specific IDEs and their compatibility with MCP, which does not explain what MCP is."\n            },\n            {\n                "statement": "Visual Studio Code: Microsoft\\u2019s IDE, which added MCP support in June 2025.",\n                "verdict": "no",\n                "reason": "The statement provides a timeline for MCP support in a specific IDE, which does not define what MCP is."\n            },\n            {\n                "statement": "JetBrains IDEs: Full coding suite that added AI Assistant MCP integration in August 2025.",\n                "verdict": "no",\n                "reason": "The statement focuses on JetBrains IDEs and their integration with MCP, which does not explain what MCP is."\n            },\n            {\n                "statement": "Xcode: Apple\\u2019s IDE, which received MCP support through GitHub Copilot in August 2025.",\n                "verdict": "no",\n                "reason": "The statement discusses Xcode\'s support for MCP, which does not define what MCP is."\n            },\n            {\n                "statement": "Eclipse: Open-source IDE with MCP support through GitHub Copilot as of August 2025.",\n                "verdict": "no",\n                "reason": "The statement mentions Eclipse\'s support for MCP, which does not explain what MCP is."\n            },\n            {\n                "statement": "Zed: Performance-focused code editor.",\n                "verdict": "no",\n                "reason": "The statement refers to Zed as a code editor without explaining its relation to MCP."\n            }\n        ]\n    }\n]')], conversational=False, index=0, multimodal=False, input='What is MCP', actual_output="I don't know what MCP specifically refers to in this context. The text mentions the Model Context Protocol (MCP) but doesn't provide a clear definition or explanation of what it is. It appears to be related to integrating Large Language Models (LLMs) with external systems, but more information would be needed to provide a definitive answer.", expected_output='The Model Context Protocol (MCP) addresses this challenge by providing a standardized way for LLMs to connect with external data sources and toolsâ€”essentially a â€œuniversal remoteâ€ for AI apps. Released by Anthropic as an open-source protocol, MCP builds on existing function calling by eliminating the need for custom integration between LLMs and other apps.', context=None, retrieval_context=["## Why this matters\n\nnot mutually exclusive with MCP; the new protocol simply standardizes how this API feature works, adding context for the LLM. This is achieved by streaming tool definitions (including their capabilities, data stores, and possible prompts) to LLMs from the MCP server.\xa0Without MCP, when you use a function call directly with an LLM API, you need to:Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.Implement handlers (the\n\nWhat Is the Model Context Protocol (MCP) and How It WorksSkip to main contentArrow RightGet your complimentary copy of the Gartner Report: IAM Adapts to Secure and Enable AI Agents. Let's go >Log InUser CircleProductUse CasesDevelopersCustomersResourcesCompanyPricingSign upArrow RightBook a demoArrow Right# Contents\n\n## Summary\nExplains the Model Context Protocol (MCP), how it standardizes LLM integration with external systems, and its client-server architecture.\n\nknown as Codeium, an IDE with MCP support through the Cascade clientContinue: Open-source AI coding companion for JetBrains and VS CodeVisual Studio Code: Microsoftâ€™s IDE, which added MCP support in June 2025JetBrains IDEs: Full coding suite that added AI Assistant MCP integration in August 2025Xcode: Appleâ€™s IDE, which received MCP support through GitHub Copilot in August 2025Eclipse: Open-source IDE with MCP support through GitHub Copilot as of August 2025Zed: Performance-focused code editor"], turns=None, metadata=None), TestResult(name='test_case_2', success=True, metrics_data=[MetricData(name='Answer Relevancy', threshold=0.5, success=True, score=1.0, reason='The score is 1.00 because the response directly addressed the input by providing the requested heading without any irrelevant statements.', strict_mode=False, evaluation_model='gpt-4o-mini (Azure)', error=None, evaluation_cost=0.00022005, verbose_logs='Statements:\n[\n    "Model Context Protocol (MCP)",\n    "Core Components"\n] \n \nVerdicts:\n[\n    {\n        "verdict": "yes",\n        "reason": null\n    },\n    {\n        "verdict": "yes",\n        "reason": null\n    }\n]'), MetricData(name='Faithfulness', threshold=0.5, success=True, score=1.0, reason='The score is 1.00 because there are no contradictions present, indicating that the actual output aligns perfectly with the retrieval context.', strict_mode=False, evaluation_model='gpt-4o-mini (Azure)', error=None, evaluation_cost=0.00045989999999999996, verbose_logs='Truths (limit=None):\n[\n    "The Model Context Protocol (MCP) standardizes LLM integration with external systems.",\n    "MCP has a client-server architecture.",\n    "Codeium is an IDE that supports MCP through the Cascade client.",\n    "Visual Studio Code added MCP support in June 2025.",\n    "JetBrains IDEs added AI Assistant MCP integration in August 2025.",\n    "Xcode received MCP support through GitHub Copilot in August 2025.",\n    "Eclipse is an open-source IDE that has MCP support through GitHub Copilot as of August 2025.",\n    "Zed is a performance-focused code editor.",\n    "MCP allows for streaming tool definitions to LLMs from the MCP server."\n] \n \nClaims:\n[\n    "The text refers to the Model Context Protocol (MCP) as a concept.",\n    "The MCP is described as having core components."\n] \n \nVerdicts:\n[\n    {\n        "verdict": "yes",\n        "reason": "The MCP is not described as having core components in the retrieval context, so this claim cannot be confirmed."\n    }\n]'), MetricData(name='Contextual Precision', threshold=0.5, success=True, score=1.0, reason="The score is 1.00 because the first node provides relevant information about 'MCP architecture and core components', which directly addresses the input query. The subsequent nodes, ranked lower, discuss topics such as 'IDE with MCP support', 'security considerations for MCP servers', and 'streaming tool definitions', which do not pertain to the core components of MCP, thus justifying their lower ranking.", strict_mode=False, evaluation_model='gpt-4o-mini (Azure)', error=None, evaluation_cost=0.00037815, verbose_logs='Verdicts:\n[\n    {\n        "verdict": "yes",\n        "reason": "The context includes \'MCP architecture and core components\', which directly relates to the core components of MCP."\n    },\n    {\n        "verdict": "no",\n        "reason": "The mention of \'IDE with MCP support\' does not provide relevant information about the core components of MCP."\n    },\n    {\n        "verdict": "no",\n        "reason": "The section discussing \'security considerations for MCP servers\' does not address the core components of MCP."\n    },\n    {\n        "verdict": "no",\n        "reason": "The content about \'streaming tool definitions\' does not specifically list or describe the core components of MCP."\n    }\n]'), MetricData(name='Contextual Relevancy', threshold=0.5, success=True, score=0.5, reason="The score is 0.50 because while there are relevant statements like 'MCP architecture and core components' and 'Explains the Model Context Protocol (MCP)', the majority of the context focuses on unrelated topics such as security considerations and specific IDEs, which do not directly address the input request.", strict_mode=False, evaluation_model='gpt-4o-mini (Azure)', error=None, evaluation_cost=0.00044489999999999997, verbose_logs='Verdicts:\n[\n    {\n        "verdicts": [\n            {\n                "statement": "Explains the Model Context Protocol (MCP), how it standardizes LLM integration with external systems, and its client-server architecture.",\n                "verdict": "yes",\n                "reason": null\n            },\n            {\n                "statement": "MCP architecture and core components",\n                "verdict": "yes",\n                "reason": null\n            },\n            {\n                "statement": "Security considerations for MCP servers",\n                "verdict": "no",\n                "reason": "The statement \'Security considerations for MCP servers\' does not directly address the core components of MCP as requested."\n            },\n            {\n                "statement": "MCP client & server ecosystem",\n                "verdict": "yes",\n                "reason": null\n            },\n            {\n                "statement": "known as Codeium, an IDE with MCP support through the Cascade client",\n                "verdict": "no",\n                "reason": "The statement \'known as Codeium, an IDE with MCP support through the Cascade client\' is irrelevant as it focuses on a specific IDE rather than the core components of MCP."\n            },\n            {\n                "statement": "Large language models (LLMs) like Claude, ChatGPT, Gemini, and Llama have completely",\n                "verdict": "no",\n                "reason": "The statement \'Large language models (LLMs) like Claude, ChatGPT, Gemini, and Llama have completely\' does not pertain to the core components of MCP."\n            }\n        ]\n    }\n]')], conversational=False, index=2, multimodal=False, input='What are the core components of MCP, just give the heading', actual_output='Model Context Protocol (MCP) Core Components', expected_output=' \n                    - MCP Client\n                    - MCP Servers\n                    - Protocol Handshake\n                    - Capability Discovery\n                ', context=None, retrieval_context=["What Is the Model Context Protocol (MCP) and How It WorksSkip to main contentArrow RightGet your complimentary copy of the Gartner Report: IAM Adapts to Secure and Enable AI Agents. Let's go >Log InUser CircleProductUse CasesDevelopersCustomersResourcesCompanyPricingSign upArrow RightBook a demoArrow Right# Contents\n\n## Summary\nExplains the Model Context Protocol (MCP), how it standardizes LLM integration with external systems, and its client-server architecture.\n\nknown as Codeium, an IDE with MCP support through the Cascade clientContinue: Open-source AI coding companion for JetBrains and VS CodeVisual Studio Code: Microsoftâ€™s IDE, which added MCP support in June 2025JetBrains IDEs: Full coding suite that added AI Assistant MCP integration in August 2025Xcode: Appleâ€™s IDE, which received MCP support through GitHub Copilot in August 2025Eclipse: Open-source IDE with MCP support through GitHub Copilot as of August 2025Zed: Performance-focused code editor\n\nof ContentsLLM isolation & the NxM problemMCP architecture and core componentsHow MCP worksMCP client & server ecosystemSecurity considerations for MCP serversConclusionIdentity and auth news.  Straight to your inbox.SubscribeSummarize with AI Don't have the time to read the entire post? Our human writers will be sad, but we understand. Summarize the post with your preferred LLM here instead.Summarize with AILarge language models (LLMs) like Claude, ChatGPT, Gemini, and Llama have completely\n\nnot mutually exclusive with MCP; the new protocol simply standardizes how this API feature works, adding context for the LLM. This is achieved by streaming tool definitions (including their capabilities, data stores, and possible prompts) to LLMs from the MCP server.\xa0Without MCP, when you use a function call directly with an LLM API, you need to:Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.Implement handlers (the"], turns=None, metadata=None)], confident_link='https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpch4wm9001ao913msf7q38d/test-cases', test_run_id='cmpch4wm9001ao913msf7q38d')
```

