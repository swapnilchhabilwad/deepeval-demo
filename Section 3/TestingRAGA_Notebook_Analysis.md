# TestingRAGA.ipynb Complete Technical Walkthrough

This document analyzes `Section 3/TestingRAGA.ipynb` in detail. It explains what the notebook does, why each part exists, how the RAG pipeline works, how DeepEval is used, what dependencies and external services are involved, and what issues or improvements are visible from the notebook outputs and project files.

The notebook is located at:

```text
Section 3/TestingRAGA.ipynb
```

The related project files inspected include:

```text
requirements.txt
.env
Section 3/.deepeval/.latest_run_full.json
Section 3/.deepeval/.latest_test_run.json
Section 3/.deepeval/.deepeval-cache.json
Section 3/img/RAG.png
Section 3/img/RAGTesting.png
```

## 1. High-Level Overview

The notebook demonstrates a basic Retrieval-Augmented Generation, or RAG, application and then evaluates its generated answer using DeepEval.

At a high level, the notebook does the following:

1. Imports LangChain, Ollama, Chroma, and DeepEval components.
2. Configures a local Ollama chat model.
3. Loads an external web article about MCP from the internet.
4. Splits the web article into smaller text chunks.
5. Converts those chunks into embeddings using a local Ollama embedding model.
6. Stores the embedded chunks in Chroma, a vector database.
7. Creates a retriever from the vector database.
8. Builds a LangChain RAG chain.
9. Asks the RAG chain the question, `What is MCP?`.
10. Captures the generated answer.
11. Creates a DeepEval test case with the user question, actual output, and expected output.
12. Defines two custom DeepEval `GEval` metrics: `Concise` and `Completeness`.
13. Runs DeepEval evaluation using the custom metrics plus `AnswerRelevancyMetric`.
14. Displays evaluation scores, reasons, pass/fail status, and a Confident AI result link.

The notebook's intended objective is to show how a RAG application can be tested after it produces an answer. The RAG portion demonstrates retrieval and generation. The DeepEval portion demonstrates evaluation of the generated output.

However, the notebook also reveals an important evaluation weakness: the generated answer is factually wrong, but all metrics still pass. This happens because the configured metrics mostly judge relevance and conciseness, not factual correctness or grounding against retrieved context.

## 2. Notebook Metadata

The notebook metadata shows:

```text
nbformat: 4
nbformat_minor: 5
kernel display name: venv1
kernel language: python
kernel name: python3
Python version: 3.12.4
```

The local virtual environment used by the project is:

```text
venv1
```

The Python executable inspected from the environment is:

```text
C:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Scripts\python.exe
```

The Python version is:

```text
3.12.4
```

The notebook contains 14 cells:

```text
14 total cells
```

Those cells include markdown cells for section labels and code cells for the RAG pipeline and evaluation.

## 3. Cell-By-Cell Explanation

## Cell 1: Markdown Title

Source:

```markdown
### Testing RAG Applications 📑
```

This markdown cell introduces the notebook topic. The notebook is about testing RAG applications.

RAG stands for Retrieval-Augmented Generation. It is a design pattern where an application retrieves relevant external information and passes that information to a language model so the model can answer using fresh or domain-specific context.

The purpose of this title is to signal that the notebook is not only building a RAG chain, but also testing or evaluating it.

## Cell 2: Markdown RAG Application Description

Source:

```markdown
#### RAG Application
This application reads data about Model Context Protocol (MCP) server from internet, stores in vector stores, chunks the data with embedding and useful to answer the question about MCP while inferenced.

<img src="./img/RAG.png" width="500" height="400" style="display: block; margin: auto;">
```

This markdown cell explains the intended RAG workflow in plain language.

The notebook says the application:

1. Reads data about Model Context Protocol, or MCP, from the internet.
2. Stores the data in a vector store.
3. Chunks the data.
4. Uses embeddings.
5. Answers questions about MCP during inference.

The cell also displays an image:

```text
./img/RAG.png
```

The inspected project contains this file at:

```text
Section 3/img/RAG.png
```

Its purpose is likely to visually explain the RAG process.

There is also another image in the same folder:

```text
Section 3/img/RAGTesting.png
```

That second image is not referenced in this notebook, but it appears related to the broader course or project section.

Important observation:

The markdown wording says "MCP server", but the article URL and expected answer refer to Model Context Protocol more generally. MCP can include servers, tools, resources, and clients, but this notebook is mostly asking what MCP is, not building an MCP server.

## Cell 3: Imports For RAG Pipeline

Source:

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

This cell imports the main LangChain and Ollama components needed to build the RAG application.

### `OllamaEmbeddings`

`OllamaEmbeddings` is imported from `langchain_ollama`.

Purpose:

It connects LangChain to an embedding model served locally by Ollama.

In this notebook, it is later used with:

```python
OllamaEmbeddings(model="nomic-embed-text")
```

Embeddings convert text into numeric vectors. These vectors make semantic search possible. Instead of matching only keywords, the vector store can retrieve text chunks whose meaning is close to the meaning of the question.

### `ChatOllama`

`ChatOllama` is also imported from `langchain_ollama`.

Purpose:

It connects LangChain to a chat model served by local Ollama.

In this notebook, it is later used to create an LLM:

```python
ChatOllama(
    base_url="http://localhost:11434",
    model="llama3.2:latest",
    temperature=0.5,
    max_tokens=250
)
```

This is the model that generates the final answer after retrieved context is inserted into the prompt.

### `Chroma`

`Chroma` is imported from `langchain_chroma`.

Purpose:

It provides the LangChain wrapper around ChromaDB.

ChromaDB is a vector database. It stores embeddings and their associated text chunks, then supports similarity search.

In this notebook, Chroma is used with:

```python
Chroma.from_documents(
    documents=splits,
    embedding=embedding
)
```

That call embeds the split document chunks and stores them in a vector database.

### `WebBaseLoader`

`WebBaseLoader` is imported from `langchain_community.document_loaders`.

Purpose:

It loads text content from web pages into LangChain `Document` objects.

In this notebook, it loads:

```text
https://www.descope.com/learn/post/mcp
```

A `Document` normally contains:

1. `page_content`: the extracted text.
2. `metadata`: information such as the source URL.

### `RecursiveCharacterTextSplitter`

`RecursiveCharacterTextSplitter` is imported from `langchain_text_splitters`.

Purpose:

It breaks long documents into smaller chunks.

This matters because:

1. Embedding models have input size limits.
2. Vector search works better on focused chunks than very long pages.
3. LLM prompts have context limits.
4. Smaller chunks improve retrieval granularity.

The "recursive" part means the splitter tries progressively smaller separators to preserve structure where possible. It typically tries to split on paragraph boundaries, then line breaks, then spaces, then characters.

### `ChatPromptTemplate`

`ChatPromptTemplate` is imported from `langchain_core.prompts`.

Purpose:

It converts a text template into a prompt object that can be used in a LangChain pipeline.

In this notebook, it is used to create a prompt containing:

1. Retrieved context.
2. User question.
3. Instruction to summarize.
4. Instruction to answer only from context.

### `StrOutputParser`

`StrOutputParser` is imported from `langchain_core.output_parsers`.

Purpose:

LangChain chat models return message-like objects. `StrOutputParser` extracts the string content from the model response.

Without it, the final output may be a structured AI message object instead of a plain string.

### `RunnablePassthrough`

`RunnablePassthrough` is imported from `langchain_core.runnables`.

Purpose:

It passes the original input through unchanged inside the LangChain chain.

In this notebook, the user question is used in two ways:

1. It is passed into the retriever to produce context.
2. It is also passed directly into the prompt as `{question}`.

`RunnablePassthrough()` handles the second path.

### `Document`

`Document` is imported from `langchain_core.documents`.

Purpose:

It represents text plus metadata in LangChain.

However, in this notebook, `Document` is imported but never directly used. It is unnecessary in the current code.

### `List`

`List` is imported from Python's `typing` module.

Purpose:

It is normally used for type hints like:

```python
def format_docs(docs: List[Document]) -> str:
    ...
```

However, in this notebook, `List` is imported but never used. It is also unnecessary in the current code.

### Output From Cell 3

The notebook output shows:

```text
USER_AGENT environment variable not set, consider setting it to identify your requests.
```

This warning likely comes from the web-loading stack. It is not fatal. The notebook can still run.

Why it matters:

When scraping or loading websites, it is good practice to send a user agent identifying the client. Some sites block or treat anonymous clients differently. A proper user agent can also help site administrators understand who is making requests.

Recommended improvement:

Set an environment variable before loading the page:

```python
import os
os.environ["USER_AGENT"] = "deepevaldemo2-rag-notebook/1.0"
```

## Cell 4: Configure The Local Ollama Chat Model

Source:

```python
from langchain_ollama import ChatOllama  # Import ChatOllama to configure local models
    
llm = ChatOllama(  # Instantiate ChatOllama connection
    base_url="http://localhost:11434",  # Provide the standard port where the Ollama server is hosted locally
    model="llama3.2:latest",   # or just "llama3.2"  # Load the llama3.2 model for general text generation
    temperature=0.5,  # Control response randomness to make summaries consistent and precise
    max_tokens=250  # Limit output generation to 250 tokens per invoke call
)  # Close the ChatOllama instantiation
```

This cell creates the LLM used by the RAG chain.

### `from langchain_ollama import ChatOllama`

This import is repeated even though `ChatOllama` was already imported in cell 3.

This is not harmful, but it is redundant.

### `llm`

`llm` is the configured chat model object.

The rest of the notebook later pipes prompts into this object.

### `base_url="http://localhost:11434"`

This tells LangChain where the Ollama server is running.

Ollama commonly runs locally at:

```text
http://localhost:11434
```

Hidden assumption:

Ollama must already be installed and running on the machine.

If Ollama is not running, model calls will fail.

### `model="llama3.2:latest"`

This tells Ollama which chat model to use.

Hidden assumption:

The model `llama3.2:latest` must already be pulled into Ollama.

For example, a user may need to run:

```text
ollama pull llama3.2
```

before the notebook can work.

### `temperature=0.5`

Temperature controls randomness in generation.

Lower values produce more deterministic and conservative answers. Higher values produce more varied and creative answers.

Here, `0.5` is a moderate setting. It tries to balance stable answers with natural language flexibility.

For evaluation notebooks, a lower value such as `0` or `0.1` is often preferred because it improves repeatability.

### `max_tokens=250`

This limits the generated answer to about 250 tokens.

This aligns with the prompt instruction:

```text
Give a summary, not the full details.
```

The purpose is to prevent overly long answers.

## Cell 5: Build The RAG Pipeline

Source:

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

This is the most important cell in the notebook. It creates the RAG application.

## Step 1: Load Data From The Web

```python
loader = WebBaseLoader("https://www.descope.com/learn/post/mcp")
data = loader.load()
```

`WebBaseLoader` loads the web page at:

```text
https://www.descope.com/learn/post/mcp
```

The page is about MCP.

The loaded result is assigned to:

```python
data
```

`data` is expected to be a list of LangChain `Document` objects.

Each document contains text in:

```python
doc.page_content
```

and metadata in:

```python
doc.metadata
```

Why this step exists:

RAG applications need a knowledge source. The web article is the external knowledge source used to answer MCP questions.

Hidden assumptions:

1. The internet is available.
2. The web page exists.
3. The page content is accessible to `WebBaseLoader`.
4. The page layout can be parsed into useful text.
5. The page content has not changed in a way that breaks the expected answer.

Potential issue:

Because this uses a live web page, results can change over time. The notebook is not fully reproducible unless the content is saved or versioned.

## Step 2: Split Text Into Chunks

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
splits = text_splitter.split_documents(data)
```

The loaded web document may be too long to embed or retrieve effectively as one piece.

The splitter creates smaller chunks.

### `chunk_size=500`

This means each chunk should be around 500 characters.

This is a character count, not a token count.

Purpose:

Smaller chunks make retrieval more precise. If a chunk is too large, it may contain many unrelated ideas. If a chunk is too small, it may lose necessary context.

### `chunk_overlap=100`

This means adjacent chunks share 100 characters.

Purpose:

Overlap prevents information from being lost at chunk boundaries.

For example, if the definition of MCP starts at the end of one chunk and continues into the next, overlap helps both chunks contain enough context.

Tradeoff:

Overlap increases the number of chunks and therefore increases embedding time and storage size.

### `splits`

`splits` is the list of chunked documents.

Each split is still a LangChain `Document`, but its `page_content` is a smaller section of the original web page.

## Step 3: Create Embeddings

```python
embedding = OllamaEmbeddings(model="nomic-embed-text")
```

This creates an embedding function.

`nomic-embed-text` is a local embedding model served by Ollama.

Purpose:

The embedding model converts text chunks and queries into numeric vectors.

These vectors allow semantic search.

Example idea:

The query `What is MCP?` and a paragraph defining Model Context Protocol should have similar vectors even if the exact words do not match perfectly.

Hidden assumptions:

1. Ollama is running.
2. The `nomic-embed-text` model is installed locally.
3. The local machine has enough resources to run the embedding model.

Potential issue:

The code comments contain a typo:

```text
Nomix embedding model
```

It should be `Nomic`, not `Nomix`.

## Step 4: Create The Chroma Vector Store

```python
vectordb = Chroma.from_documents(
    documents=splits,
    embedding=embedding
)
```

This creates a Chroma vector database from the chunked documents.

What happens internally:

1. Each document chunk in `splits` is passed to the embedding function.
2. The embedding model creates a vector for each chunk.
3. Chroma stores each vector alongside the original text and metadata.
4. Later, query vectors can be compared against stored vectors.

Purpose:

This allows the app to retrieve relevant parts of the MCP article when a question is asked.

Important implementation detail:

No `persist_directory` is provided.

That means the vector database is temporary for the notebook session. It is not saved to disk in a durable way by this code.

If the notebook kernel restarts, the vector store must be rebuilt.

## Step 5: Create A Retriever

```python
retriever = vectordb.as_retriever()
```

The retriever is a standard LangChain interface for searching the vector store.

Input:

```text
question string
```

Output:

```text
list of relevant Document chunks
```

Purpose:

The retriever hides vector database details and gives the rest of the chain a simple search interface.

Default behavior:

Because no search settings are passed, LangChain uses default retriever settings. Typically this means similarity search with a default number of returned chunks, often `k=4`, though exact defaults can depend on versions.

Improvement:

For reproducibility, explicitly configure:

```python
retriever = vectordb.as_retriever(search_kwargs={"k": 4})
```

or another chosen `k`.

## Step 6: Format Retrieved Documents

```python
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)
```

This helper function takes the list of retrieved `Document` objects and combines their `page_content` into one string.

Input:

```text
list of Document objects
```

Output:

```text
single context string
```

Why this is needed:

The prompt template expects `{context}` to be a string. The retriever returns a list of documents. The function converts retrieved documents into prompt-ready text.

Important detail:

Only `page_content` is included. Metadata such as source URL is discarded.

Potential improvement:

Include source metadata or document boundaries to make answers easier to trace:

```python
"\n\n".join(f"Source: {doc.metadata.get('source')}\n{doc.page_content}" for doc in docs)
```

## Step 7: Define The Prompt Template

```python
template = """
Answer the question based only on the following context:

{context}

Give a summary, not the full details.

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)
```

The prompt instructs the model to answer only from the retrieved context.

It contains two placeholders:

```text
{context}
{question}
```

At runtime:

`{context}` is replaced by the formatted retrieved chunks.

`{question}` is replaced by the user's question.

Purpose:

This is the generation step's instruction layer. It tells the LLM how to use retrieval results.

Important observation:

The prompt says:

```text
Answer the question based only on the following context
```

This is meant to reduce hallucination. However, the model output later still gives incorrect expansions of MCP. That shows prompt instructions alone do not guarantee factual grounding.

Potential improvement:

Use a stricter prompt:

```text
If the answer is not explicitly present in the context, say "I don't know based on the provided context."
Do not guess acronyms.
Quote or paraphrase only from the context.
```

## Step 8: Retrieve And Format Context

```python
def retrieve_and_format(question):
    docs = retriever.invoke(question)
    return format_docs(docs)
```

This function wraps retrieval and formatting into one callable.

Input:

```text
question string
```

Process:

1. Send the question to the retriever.
2. Retrieve semantically similar document chunks.
3. Format those chunks into a single context string.

Output:

```text
formatted context string
```

Why it exists:

LangChain chains can use callables as components. This function can be placed inside the chain mapping so the context is created automatically from the question.

## Step 9: Build The Chain

```python
chain = (
    {
        "context": retrieve_and_format,
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
    | StrOutputParser()
)
```

This creates the final RAG chain.

The chain uses LangChain Expression Language, where `|` pipes one step into the next.

### First Stage: Input Mapping

```python
{
    "context": retrieve_and_format,
    "question": RunnablePassthrough(),
}
```

When the user passes a question into the chain, this mapping creates a dictionary with two keys.

For the key `context`:

```python
retrieve_and_format(question)
```

is called.

For the key `question`:

```python
RunnablePassthrough()
```

returns the original input unchanged.

If the input is:

```text
What is MCP?
```

then the mapping creates something conceptually like:

```python
{
    "context": "retrieved chunks about MCP...",
    "question": "What is MCP?"
}
```

### Second Stage: Prompt

```python
| prompt
```

The dictionary is inserted into the prompt template.

The result is a prompt message ready for the LLM.

### Third Stage: LLM

```python
| llm
```

The prompt is sent to the local Ollama chat model.

The LLM generates an answer.

### Fourth Stage: Output Parser

```python
| StrOutputParser()
```

The model's structured chat message is converted into a plain string.

## Cell 6: Markdown Output Section

Source:

```markdown
### Output of the LLM Applications.
```

This markdown cell introduces the next output section.

It labels the point where the notebook runs the RAG application and prints the model's answer.

The wording "Applications" is plural, but the notebook runs one RAG application.

## Cell 7: Invoke The RAG Chain

Source:

```python
response = chain.invoke("What is MCP?")  # Trigger the complete RAG pipeline for the question "What is MCP?"
print(response)  # Output the generated summarized answer to the console
```

This cell runs the full RAG pipeline.

Input:

```text
What is MCP?
```

Execution flow:

1. `chain.invoke(...)` receives the question.
2. The retriever searches Chroma for relevant chunks.
3. Retrieved chunks are formatted into context.
4. The question and context are inserted into the prompt.
5. The prompt is sent to `llama3.2:latest`.
6. The model response is parsed into a string.
7. The answer is assigned to `response`.
8. `print(response)` displays the answer.

Notebook output:

```text
MCP (Microsoft Cognitive Protocol) is an API protocol that standardizes how AI features work, adding context for LLMs.
```

This output is important because it shows a failure.

The answer says:

```text
Microsoft Cognitive Protocol
```

But the expected answer later says:

```text
Model Context Protocol
```

So the model produced an incorrect expansion of MCP.

This is either:

1. A hallucination by the LLM.
2. A retrieval failure where the correct definition was not retrieved.
3. A prompt-following failure where the model ignored or misused the context.
4. A consequence of weak or noisy web page chunks.
5. A result of model randomness from `temperature=0.5`.

Practical significance:

This is exactly the type of failure RAG evaluation should catch. A RAG system should not only produce relevant and concise answers; it should produce faithful, grounded, correct answers.

## Cell 8: Markdown DeepEval Section

Source:

```markdown
### Testing RAG Application with DeepEval
```

This marks the beginning of the evaluation portion of the notebook.

DeepEval is an LLM evaluation framework. It allows users to create test cases and run metrics against LLM outputs.

In this notebook, DeepEval is used to evaluate the answer produced by the RAG chain.

## Cell 9: Create A DeepEval Test Case And Dataset

Source:

```python
from deepeval.test_case import LLMTestCase  # Import LLMTestCase to compile inputs, actual responses, and expected outputs
from deepeval.dataset import EvaluationDataset  # Import EvaluationDataset to build collection sweeps

test_case = LLMTestCase(  # Construct an LLMTestCase representing a single run of our RAG chain
    input="What is MCP?",  # Define the user's prompt query
    actual_output=chain.invoke("What is MCP"),  # Run the RAG pipeline dynamically to extract the actual answer string
    expected_output="The Model Context Protocol (MCP) addresses this challenge by providing a standardized way for LLMs to connect with external data sources and tools—essentially a “universal remote” for AI apps"
)  # Close the LLMTestCase instantiation

dataset = EvaluationDataset()  # Instantiate an empty EvaluationDataset container
dataset.add_test_case(test_case=test_case)  # Add the RAG test case to our dataset collection
```

This cell creates the evaluation dataset.

### `LLMTestCase`

`LLMTestCase` is a DeepEval object representing one evaluation example.

It usually contains:

1. `input`: the user prompt or question.
2. `actual_output`: the answer produced by the model/application.
3. `expected_output`: the ideal or reference answer.
4. Optional `context`.
5. Optional `retrieval_context`.
6. Optional metadata.

Here, the test case is:

```python
LLMTestCase(
    input="What is MCP?",
    actual_output=chain.invoke("What is MCP"),
    expected_output="The Model Context Protocol (MCP) addresses this challenge by providing a standardized way for LLMs to connect with external data sources and tools—essentially a “universal remote” for AI apps"
)
```

### `input`

The input is:

```text
What is MCP?
```

This is the user question being evaluated.

### `actual_output`

The actual output is generated dynamically:

```python
chain.invoke("What is MCP")
```

Important nuance:

The string used here is:

```text
What is MCP
```

without a question mark.

But the `input` field is:

```text
What is MCP?
```

with a question mark.

This means the notebook evaluates an answer generated from a slightly different input than the input stored in the test case.

That difference is small, but it can matter. Retrieval and generation can be sensitive to query wording.

Best practice:

Use the exact same variable for both:

```python
question = "What is MCP?"
actual_output = chain.invoke(question)
test_case = LLMTestCase(
    input=question,
    actual_output=actual_output,
    expected_output=expected_output
)
```

### `expected_output`

The expected output is:

```text
The Model Context Protocol (MCP) addresses this challenge by providing a standardized way for LLMs to connect with external data sources and tools—essentially a “universal remote” for AI apps
```

This is the reference answer the generated answer should roughly match.

It defines MCP as:

```text
Model Context Protocol
```

and explains that it standardizes how LLMs connect with external data sources and tools.

### `EvaluationDataset`

`EvaluationDataset` is a DeepEval collection object.

The notebook creates an empty dataset:

```python
dataset = EvaluationDataset()
```

Then adds one test case:

```python
dataset.add_test_case(test_case=test_case)
```

Purpose:

Even though there is only one test case, using a dataset makes it easy to scale later to many questions and expected answers.

## Cell 10: Display The Dataset

Source:

```python
dataset  # Display the dataset object to verify its contents in the notebook
```

This cell displays the `EvaluationDataset` object.

Notebook output:

```text
EvaluationDataset(test_cases=[LLMTestCase(input='What is MCP?', actual_output="MCP likely stands for Model Consumption Protocol. It's a standard that allows models to consume API features in a standardized way, enabling better context and functionality.", expected_output='The Model Context Protocol (MCP) addresses this challenge by providing a standardized way for LLMs to connect with external data sources and tools—essentially a “universal remote” for AI apps', context=None, retrieval_context=None, metadata=None, tools_called=None, comments=None, expected_tools=None, token_cost=None, completion_time=None, multimodal=False, name=None, tags=None, mcp_servers=None, mcp_tools_called=None, mcp_resources_called=None, mcp_prompts_called=None, custom_column_key_values=None)], goldens=[], _alias=None, _id=None, _multi_turn=False)
```

This output confirms the dataset contains one test case.

The actual output in the dataset is:

```text
MCP likely stands for Model Consumption Protocol. It's a standard that allows models to consume API features in a standardized way, enabling better context and functionality.
```

This is different from the output printed in cell 7.

Cell 7 output:

```text
MCP (Microsoft Cognitive Protocol) is an API protocol that standardizes how AI features work, adding context for LLMs.
```

Cell 10 dataset actual output:

```text
MCP likely stands for Model Consumption Protocol. It's a standard that allows models to consume API features in a standardized way, enabling better context and functionality.
```

Why they differ:

1. The chain was invoked twice.
2. The two prompts differed slightly: `What is MCP?` versus `What is MCP`.
3. The LLM has `temperature=0.5`, so output is not fully deterministic.
4. Retrieval may have returned slightly different results.

Important issue:

Both outputs are wrong because they do not identify MCP as Model Context Protocol.

The dataset shows:

```text
context=None
retrieval_context=None
```

This is important.

Because `retrieval_context` is not provided, DeepEval cannot directly evaluate whether:

1. The retriever found the right chunks.
2. The answer is faithful to retrieved chunks.
3. The answer omitted important retrieved information.

For a RAG evaluation, this is a major limitation.

## Cell 11: Define A Custom Conciseness GEval Metric

Source:

```python
from deepeval.test_case import LLMTestCaseParams  # Import LLMTestCaseParams to specify which fields the GEval judge evaluates
from deepeval.metrics import GEval  # Import GEval to write custom scoring definitions

concise_metrics = GEval(  # Instantiate GEval to define a custom conciseness metric
    name = "Concise",  # Name the custom metric 'Concise'
    criteria="Assess if the actual output remains concise while preserving all essential information.",  # Define the core judging criteria
    
    evaluation_params=[  # Specify the parameters passed to the judge model
        LLMTestCaseParams.ACTUAL_OUTPUT  # Only analyze the generated output
    ]  # Close evaluation params list
)  # Close GEval instantiation
```

This cell defines a custom DeepEval metric using `GEval`.

### `LLMTestCaseParams`

`LLMTestCaseParams` tells DeepEval which fields from the test case should be passed into the evaluator model.

Here, only this field is passed:

```python
LLMTestCaseParams.ACTUAL_OUTPUT
```

That means the judge sees only the generated answer.

It does not see:

1. The question.
2. The expected output.
3. The retrieved context.
4. The source document.

### Deprecation Warning

The notebook output shows:

```text
DeprecationWarning: 'LLMTestCaseParams' is deprecated and will be removed in a future release. Use 'SingleTurnParams' instead.
```

This means the notebook uses an older DeepEval API.

Recommended update:

Use `SingleTurnParams` instead of `LLMTestCaseParams`.

### `GEval`

`GEval` is a DeepEval metric that uses an LLM judge.

Instead of computing a score using only deterministic code, it asks another LLM to evaluate the output according to criteria.

### `name="Concise"`

The metric will appear in results as:

```text
Concise [GEval]
```

### `criteria`

The criteria are:

```text
Assess if the actual output remains concise while preserving all essential information.
```

This means the judge should reward answers that are short but still informative.

### `evaluation_params`

The metric only receives:

```text
actual_output
```

Important limitation:

Because the judge sees only the actual output, it cannot know whether all essential information was preserved relative to the expected answer or source context.

For example, an answer can be concise and still factually wrong.

That is exactly what happens in this notebook.

## Cell 12: Define A Custom Completeness GEval Metric

Source:

```python
from deepeval.test_case import LLMTestCaseParams  # Import LLMTestCaseParams to map fields for custom metrics
from deepeval.metrics import GEval  # Import GEval to write custom judging rules

completness_metrics = GEval(  # Instantiate GEval to define a custom completeness metric
    name = "Completeness",  # Name the custom metric 'Completeness'
    criteria="Assess whether the actual output retains all the key information from the input",  # Define the core scoring guidelines
    
    evaluation_params=[  # Specify the parameters passed to the judge model
        LLMTestCaseParams.ACTUAL_OUTPUT  # Graders will read the actual output response
    ]  # Close evaluation params list
)  # Close GEval instantiation
```

This cell defines another custom GEval metric.

### Variable Name Typo

The variable is named:

```python
completness_metrics
```

This is misspelled. It should be:

```python
completeness_metrics
```

The typo does not break the notebook because the same misspelled variable is used later.

But it is a code quality issue.

### `name="Completeness"`

The metric is displayed as:

```text
Completeness [GEval]
```

### `criteria`

The criteria are:

```text
Assess whether the actual output retains all the key information from the input
```

This wording is problematic.

The "input" is just:

```text
What is MCP?
```

There is almost no key information in the input beyond the request for a definition.

Usually, completeness should be judged against:

1. The expected answer.
2. The retrieved context.
3. A reference document.

But the metric receives only:

```python
LLMTestCaseParams.ACTUAL_OUTPUT
```

So the evaluator cannot truly determine whether all key information was retained.

### Deprecation Warning

The notebook again shows:

```text
DeprecationWarning: 'LLMTestCaseParams' is deprecated and will be removed in a future release. Use 'SingleTurnParams' instead.
```

This confirms both custom metrics need API modernization.

## Cell 13: Markdown GEval Section

Source:

```markdown
### Evaluation with GEval 
```

This markdown cell introduces the final evaluation run.

`GEval` is the custom LLM-as-a-judge metric framework used by DeepEval.

The notebook will run two GEval metrics and one built-in metric.

## Cell 14: Run DeepEval Evaluation

Source:

```python
from deepeval.evaluate import evaluate  # Import evaluate framework to sweep multiple tests
from deepeval.metrics import AnswerRelevancyMetric  # Import AnswerRelevancyMetric to score query-to-answer alignment

evaluate(dataset.test_cases, metrics=[  # Execute batch evaluation on the dataset test cases
    completness_metrics,   # Pass custom completeness metric
    AnswerRelevancyMetric(),  # Pass standard answer relevancy metric (uses default API evaluator)
    concise_metrics  # Pass custom concise metric
])  # Close evaluate function
```

This cell runs the evaluation.

### `evaluate`

`evaluate` is DeepEval's batch evaluation function.

Input:

```python
dataset.test_cases
```

This is the list of test cases.

In this notebook, there is only one test case.

### Metrics Passed

The metrics are:

```python
[
    completness_metrics,
    AnswerRelevancyMetric(),
    concise_metrics
]
```

The evaluation runs all three metrics against the test case.

### `completness_metrics`

This is the custom completeness GEval metric from cell 12.

### `AnswerRelevancyMetric()`

This is a built-in DeepEval metric.

Purpose:

It checks whether the answer is relevant to the input question.

It does not necessarily check whether the answer is factually correct.

In this notebook, this matters because the answer is relevant to MCP but expands MCP incorrectly.

### `concise_metrics`

This is the custom conciseness GEval metric from cell 11.

## 4. Evaluation Outputs

The final cell produced 11 notebook outputs.

### Output: Running Completeness GEval

DeepEval prints:

```text
You're running DeepEval's latest Completeness [GEval] Metric!
using gpt-4o-mini (Azure), strict=False, async_mode=True
```

This tells us:

1. The metric is `Completeness [GEval]`.
2. The evaluator model is `gpt-4o-mini`.
3. The evaluator model is accessed through Azure.
4. Strict mode is off.
5. Async mode is on.

Important:

The RAG answer generator is local Ollama, but the evaluator is Azure OpenAI via DeepEval.

### Output: Running Answer Relevancy

DeepEval prints:

```text
You're running DeepEval's latest Answer Relevancy Metric!
using gpt-4o-mini (Azure), strict=False, async_mode=True
```

This means the built-in answer relevancy metric also uses the Azure `gpt-4o-mini` evaluator.

### Output: Running Concise GEval

DeepEval prints:

```text
You're running DeepEval's latest Concise [GEval] Metric!
using gpt-4o-mini (Azure), strict=False, async_mode=True
```

This confirms the custom conciseness metric uses the same evaluator.

### Output: Rich/Jupyter Warning

The notebook output contains:

```text
c:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\rich\live.py:260: UserWarning: install "ipywidgets" for Jupyter support
  warnings.warn('install "ipywidgets" for Jupyter support')
```

This warning comes from the `rich` display library.

It means the progress display would work better in Jupyter if `ipywidgets` were installed.

It is not fatal.

Recommended fix:

Install `ipywidgets` in the environment if rich interactive output is desired.

### Output: DeepEval Evaluation Results

DeepEval prints a summary table:

```text
DeepEval Evaluation Results

test_case_0 (Passed 3 metrics)

Aggregate Metrics

Metric                  Average Score   Pass Rate   Total
Completeness [GEval]    0.73            100.00%     1
Answer Relevancy        1.00            100.00%     1
Concise [GEval]         0.75            100.00%     1
```

This means:

1. There was one test case.
2. It passed all three metrics.
3. The average score for each metric is the same as the single test case's score.
4. Each metric has a 100% pass rate because there is only one test case and it passed.

### Output: No Hyperparameters Logged Warning

DeepEval prints:

```text
WARNING: No hyperparameters logged.
Log hyperparameters to attribute prompts and models to your test runs.
```

This means the evaluation run did not record details such as:

1. LLM model name.
2. Embedding model name.
3. Temperature.
4. Max tokens.
5. Prompt template.
6. Chunk size.
7. Chunk overlap.
8. Retriever settings.
9. Source URL.

Why this matters:

Without hyperparameters, it is harder to reproduce or compare evaluation runs.

### Output: Confident AI Link

DeepEval prints a result link:

```text
https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpcf16lq0003o2134ihxik1j/test-cases
```

This indicates the run was uploaded or associated with Confident AI.

That requires a Confident AI API key or configured account.

The project `.env` contains:

```text
CONFIDENT_API_KEY=<redacted>
```

This likely enables the link/upload.

### Output: EvaluationResult Object

The final output is an `EvaluationResult` object.

It contains:

```text
test_results=[TestResult(...)]
confident_link='https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpcf16lq0003o2134ihxik1j/test-cases'
test_run_id='cmpcf16lq0003o2134ihxik1j'
```

The test result has:

```text
name='test_case_0'
success=True
input='What is MCP?'
actual_output="MCP likely stands for Model Consumption Protocol. It's a standard that allows models to consume API features in a standardized way, enabling better context and functionality."
expected_output='The Model Context Protocol (MCP) addresses this challenge by providing a standardized way for LLMs to connect with external data sources and tools—essentially a “universal remote” for AI apps'
```

Again, the actual output is wrong because it says:

```text
Model Consumption Protocol
```

instead of:

```text
Model Context Protocol
```

## 5. Metric Details

## Completeness GEval

Score:

```text
0.7294874961499598
```

Displayed rounded score:

```text
0.73
```

Threshold:

```text
0.5
```

Success:

```text
True
```

Evaluator model:

```text
gpt-4o-mini (Azure)
```

Reason from DeepEval:

```text
The response identifies MCP as Model Consumption Protocol and explains its purpose effectively, which aligns with the key information. However, it lacks details about specific API features or examples of its application, which would enhance completeness.
```

Important observation:

The evaluator reason repeats the incorrect phrase:

```text
Model Consumption Protocol
```

It does not penalize the answer enough for this factual error.

This confirms that the metric is not well configured for factual correctness.

Verbose logs show DeepEval generated evaluation steps:

```text
Identify the key information present in the input.
Compare the actual output against the identified key information to check for retention.
Evaluate the completeness of the actual output by noting any missing key information.
Rank the actual outputs based on the degree to which they retain the key information, from most to least complete.
```

The issue is that the metric only received `actual_output`, so the judge did not have enough grounding information.

## Answer Relevancy

Score:

```text
1.0
```

Threshold:

```text
0.5
```

Success:

```text
True
```

Evaluator model:

```text
gpt-4o-mini (Azure)
```

Reason from DeepEval:

```text
The score is 1.00 because the response directly addressed the question about MCP without any irrelevant statements. Great job providing clear and focused information!
```

Verbose logs show the answer was broken into statements:

```text
MCP likely stands for Model Consumption Protocol.
It is a standard that allows models to consume API features in a standardized way.
MCP enables better context and functionality.
```

Verdicts:

```text
yes
yes
yes
```

Interpretation:

The answer is relevant to the question because it talks about MCP. But relevance is not the same as correctness.

This metric passing does not mean the answer is factually correct.

## Concise GEval

Score:

```text
0.7463566651362255
```

Displayed rounded score:

```text
0.75
```

Threshold:

```text
0.5
```

Success:

```text
True
```

Evaluator model:

```text
gpt-4o-mini (Azure)
```

Reason from DeepEval:

```text
The output identifies MCP as Model Consumption Protocol and explains its purpose effectively. However, it could be more concise by omitting phrases like 'in a standardized way' which do not add significant value. Overall, it conveys essential information but could improve in brevity.
```

Again, the metric focuses on conciseness, not correctness.

The answer can be concise and still wrong.

## 6. DeepEval Cache And Logged Results

The file:

```text
Section 3/.deepeval/.latest_run_full.json
```

contains the latest full evaluation run.

It confirms:

```text
testPassed: 1
testFailed: 0
runDuration: 17.463978400002816
evaluationCost: 0.0005637
```

Per-test duration:

```text
16.700565000006463
```

Metric scores:

```text
Completeness [GEval]: 0.7294874961499598
Answer Relevancy: 1.0
Concise [GEval]: 0.7463566651362255
```

The file:

```text
Section 3/.deepeval/.latest_test_run.json
```

contains:

```text
{
    "testRunLink": "https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpcf16lq0003o2134ihxik1j/test-cases"
}
```

The file:

```text
Section 3/.deepeval/.deepeval-cache.json
```

contains cached metric data for the exact test case. It stores metric configuration and cached results.

Important cache detail:

Cached metric data shows evaluation costs as `0` in the cache entries, while the full run file shows actual costs. This is normal because cached results may not incur new evaluator calls.

The telemetry file:

```text
Section 3/.deepeval/.deepeval_telemetry.txt
```

contains:

```text
DEEPEVAL_ID=cfb055f4-5721-490c-b2a7-f805c773e04c
DEEPEVAL_STATUS=old
DEEPEVAL_LAST_FEATURE=evaluation
DEEPEVAL_EVALUATION_STATUS=old
```

This indicates DeepEval telemetry metadata exists for the project.

## 7. Complete Data Flow

The full notebook data flow is:

1. A URL is hardcoded:

```text
https://www.descope.com/learn/post/mcp
```

2. `WebBaseLoader` loads the page.

3. The loaded page becomes a list of LangChain `Document` objects:

```python
data
```

4. `RecursiveCharacterTextSplitter` splits those documents:

```python
splits
```

5. `OllamaEmbeddings` embeds each split using:

```text
nomic-embed-text
```

6. `Chroma.from_documents` stores chunk embeddings and original text:

```python
vectordb
```

7. `vectordb.as_retriever()` creates:

```python
retriever
```

8. A user question enters:

```text
What is MCP?
```

9. The retriever embeds/searches the question and returns similar chunks.

10. `format_docs` joins chunk text into:

```python
context
```

11. `RunnablePassthrough` passes the same question forward as:

```python
question
```

12. `ChatPromptTemplate` creates a prompt with:

```text
context + question + instructions
```

13. `ChatOllama` sends the prompt to local Ollama model:

```text
llama3.2:latest
```

14. The model generates an answer.

15. `StrOutputParser` converts the answer to a string.

16. The string becomes:

```python
response
```

or:

```python
actual_output
```

17. `LLMTestCase` stores:

```text
input
actual_output
expected_output
```

18. `EvaluationDataset` stores the test case.

19. `evaluate` sends the test case to DeepEval metrics.

20. DeepEval uses Azure `gpt-4o-mini` as the evaluator.

21. Metrics produce scores, reasons, costs, and pass/fail status.

22. Results are shown in notebook output and cached in `.deepeval` files.

## 8. Dependencies Used By The Notebook

The project `requirements.txt` contains many packages. The notebook directly uses only a subset.

## Directly Used Packages

### `langchain-ollama==1.1.0`

Used for:

```python
OllamaEmbeddings
ChatOllama
```

Role:

Connects LangChain to local Ollama models.

Interaction:

`OllamaEmbeddings` creates vectors for Chroma.

`ChatOllama` generates answers from prompts.

### `ollama==0.6.2`

Used indirectly by `langchain-ollama`.

Role:

Provides Python client functionality for communicating with the Ollama server.

Interaction:

LangChain uses it underneath to call local models.

### `langchain-chroma==1.1.0`

Used for:

```python
Chroma
```

Role:

Provides LangChain integration with ChromaDB.

Interaction:

Takes document chunks and embeddings, stores them, and exposes a retriever.

### `chromadb==1.5.9`

Used indirectly through `langchain-chroma`.

Role:

The actual vector database backend.

Interaction:

Stores vectors and performs similarity search.

### `langchain-community==0.4.1`

Used for:

```python
WebBaseLoader
```

Role:

Provides community-maintained document loaders.

Interaction:

Loads external web page content into LangChain documents.

### `langchain-text-splitters==1.1.2`

Used for:

```python
RecursiveCharacterTextSplitter
```

Role:

Splits long documents into retrievable chunks.

Interaction:

Takes web-loaded documents and returns chunked documents for embedding.

### `langchain-core==1.4.0`

Used for:

```python
ChatPromptTemplate
StrOutputParser
RunnablePassthrough
Document
```

Role:

Provides core LangChain abstractions used to build the chain.

Interaction:

It ties the prompt, retriever function, LLM, and output parser together.

### `deepeval==4.0.3`

Used for:

```python
LLMTestCase
EvaluationDataset
LLMTestCaseParams
GEval
evaluate
AnswerRelevancyMetric
```

Role:

Evaluates LLM/RAG output using metrics.

Interaction:

Wraps the RAG output into a test case and scores it with Azure evaluator models.

### `openai==2.36.0`

Used indirectly by DeepEval.

Role:

Provides OpenAI/Azure OpenAI API client functionality.

Interaction:

DeepEval uses it to call `gpt-4o-mini (Azure)` as an evaluator model.

### `python-dotenv==1.2.2`

Used indirectly by DeepEval/configuration.

Role:

Loads environment variables from `.env`.

Interaction:

Helps DeepEval and Azure OpenAI configuration read API keys and endpoints.

### `requests==2.34.1`, `beautifulsoup4==4.14.3`, `aiohttp`, `httpx`

Used directly or indirectly by web loading and API clients.

Role:

HTTP calls and HTML parsing.

Interaction:

`WebBaseLoader` relies on web request and parsing infrastructure to fetch and extract page text.

## Installed But Not Used In This Notebook

### `ragas==0.4.3`

This package is installed but not imported in the notebook.

The notebook name says `TestingRAGA`, but no RAGAS code is present.

Therefore:

```text
RAGAS is not used in this notebook.
```

### Other packages

The environment also includes packages such as:

```text
torch
tensorflow
transformers
datasets
evaluate
langchain-openai
langgraph
langsmith
```

These may be used by other notebooks in the project, but they are not directly used in `TestingRAGA.ipynb`.

## 9. External Services, APIs, Models, Credentials, And Integrations

## Web Source

The notebook depends on:

```text
https://www.descope.com/learn/post/mcp
```

Purpose:

This page supplies the external knowledge used by the RAG pipeline.

Risk:

The page can change or become unavailable.

## Ollama Local Server

The notebook depends on:

```text
http://localhost:11434
```

Purpose:

Runs local LLM and embedding models.

Required models:

```text
llama3.2:latest
nomic-embed-text
```

If Ollama is not running or the models are missing, the notebook will fail.

## Azure OpenAI Through DeepEval

The evaluation output shows:

```text
gpt-4o-mini (Azure)
```

Purpose:

DeepEval uses this model as the judge/evaluator.

This is separate from the local Ollama model used to generate the RAG answer.

## Confident AI

The notebook output includes a Confident AI link:

```text
https://app.confident-ai.com/project/cmp52k6c90006rp13fbmggamo/test-runs/cmpcf16lq0003o2134ihxik1j/test-cases
```

Purpose:

Stores or displays DeepEval evaluation results in the Confident AI platform.

The `.env` file contains:

```text
CONFIDENT_API_KEY=<redacted>
```

## Environment Variables

The inspected `.env` contains these key names:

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

The actual values were not included in this document for security.

Security consideration:

`.env` contains secrets and should not be committed to public repositories.

## 10. RAG Workflow Explained

## Data Loading

Data loading retrieves external content from the web.

In this notebook:

```python
loader = WebBaseLoader("https://www.descope.com/learn/post/mcp")
data = loader.load()
```

Practical significance:

RAG systems need knowledge sources. They can be web pages, PDFs, databases, internal docs, tickets, or APIs.

This notebook uses a web page as the knowledge source.

## Document Splitting

The page is split using:

```python
RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
```

Practical significance:

LLMs and embedding models work better with chunks than entire long documents.

Chunking controls:

1. Retrieval precision.
2. Context quality.
3. Cost.
4. Latency.
5. Faithfulness.

Poor chunking can cause missing or misleading retrieved context.

## Embedding Generation

Embeddings are created using:

```python
OllamaEmbeddings(model="nomic-embed-text")
```

Practical significance:

Embeddings transform text into vectors so semantic similarity can be computed.

The same embedding model should be used for indexing and querying.

## Vector Store Creation

The vector store is created using:

```python
Chroma.from_documents(documents=splits, embedding=embedding)
```

Practical significance:

The vector store allows the app to find relevant chunks quickly.

Without a vector store, the app would need to scan all text manually or rely only on keyword search.

## Retrieval Process

The retriever is created using:

```python
retriever = vectordb.as_retriever()
```

When a question arrives, the retriever:

1. Embeds the question.
2. Compares the question vector to stored chunk vectors.
3. Returns the most similar chunks.

Practical significance:

Retrieval quality heavily determines answer quality.

If the correct chunk is not retrieved, the model may hallucinate or answer incompletely.

## LLM Response Generation

The model receives:

1. Retrieved context.
2. User question.
3. Prompt instructions.

It generates an answer.

In this notebook, the model is:

```text
llama3.2:latest
```

served by Ollama.

Practical significance:

The LLM turns retrieved evidence into a natural-language answer.

## Evaluation Process

The generated answer is wrapped into:

```python
LLMTestCase
```

Then passed into:

```python
evaluate(...)
```

with metrics.

Practical significance:

Evaluation helps detect whether the application is producing acceptable outputs.

However, the chosen metrics must match the risks being tested.

In this notebook, the metrics do not adequately test factual correctness.

## Metrics Calculation

DeepEval uses an evaluator model, shown as:

```text
gpt-4o-mini (Azure)
```

The evaluator reads the test case fields specified by each metric and produces:

1. Score.
2. Reason.
3. Pass/fail status.
4. Cost.
5. Verbose logs.

## Result Interpretation

The notebook reports all metrics passed.

But this should be interpreted carefully:

The output passed the specific configured metrics, not necessarily the true quality bar for a RAG system.

Because the answer is factually wrong, the evaluation design should be strengthened.

## 11. RAGAS

RAGAS is not used in this notebook.

The package is installed:

```text
ragas==0.4.3
```

But the notebook does not contain:

```python
import ragas
```

or any RAGAS metric calls.

## What RAGAS Is

RAGAS is an evaluation framework for RAG and LLM applications.

It provides metrics for evaluating RAG pipelines, commonly including ideas such as:

1. Faithfulness.
2. Answer relevancy.
3. Context precision.
4. Context recall.
5. Answer correctness.

RAGAS is useful because RAG quality depends on both retrieval and generation.

## RAGAS Metrics In This Notebook

No RAGAS metrics are used.

Therefore, no RAGAS scores are produced.

The notebook instead uses DeepEval metrics:

```text
Completeness [GEval]
Answer Relevancy
Concise [GEval]
```

## Practical Note

If RAGAS were added, the notebook would need a dataset containing fields such as:

1. Question.
2. Answer.
3. Contexts.
4. Ground truth/reference answer.

The current notebook does not preserve retrieved contexts in the test case, so it is not yet well structured for full RAGAS-style evaluation.

## 12. LangChain Components

## `WebBaseLoader`

Needed because the source data lives on a web page.

Interaction:

It produces LangChain documents consumed by the splitter.

## `RecursiveCharacterTextSplitter`

Needed because the loaded page is too large and unfocused for effective vector search as one document.

Interaction:

It converts loaded documents into smaller document chunks.

## `OllamaEmbeddings`

Needed because Chroma requires vectors for similarity search.

Interaction:

It embeds document chunks and query text.

## `Chroma`

Needed to store vectors and perform similarity search.

Interaction:

It stores embedded chunks and exposes a retriever.

## `retriever`

Needed to convert a user question into relevant document chunks.

Interaction:

It feeds context into the prompt.

## `ChatPromptTemplate`

Needed to structure the final prompt sent to the model.

Interaction:

It combines context and question.

## `ChatOllama`

Needed to generate the final answer.

Interaction:

It receives the prompt and returns a chat model response.

## `StrOutputParser`

Needed to convert the chat response into a plain string.

Interaction:

It produces the final answer consumed by DeepEval.

## `RunnablePassthrough`

Needed to pass the original question into the prompt while also using the same question for retrieval.

Interaction:

It keeps the question available as `{question}`.

## 13. Hidden Assumptions

The notebook assumes:

1. The user has internet access.
2. The Descope article URL is reachable.
3. The web page content is parseable.
4. Ollama is installed.
5. Ollama is running at `http://localhost:11434`.
6. `llama3.2:latest` is available locally.
7. `nomic-embed-text` is available locally.
8. The virtual environment has all dependencies installed.
9. Azure OpenAI credentials are correctly configured.
10. DeepEval can read configuration from `.env` or environment variables.
11. Confident AI credentials are available if results are uploaded.
12. One test case is enough to demonstrate evaluation.
13. Answer relevancy and custom GEval metrics are enough to judge quality.

Several of these assumptions are fragile.

The most important fragile assumption is that relevance plus conciseness implies correctness. It does not.

## 14. Warnings, Errors, Deprecations, And Issues

## USER_AGENT Warning

Warning:

```text
USER_AGENT environment variable not set, consider setting it to identify your requests.
```

Meaning:

The web loader is making requests without an identifying user agent.

Fix:

Set `USER_AGENT`.

## DeepEval Deprecation Warning

Warning:

```text
'LLMTestCaseParams' is deprecated and will be removed in a future release. Use 'SingleTurnParams' instead.
```

Meaning:

The notebook uses an older DeepEval API.

Fix:

Replace `LLMTestCaseParams` with `SingleTurnParams`.

## Rich/Jupyter Warning

Warning:

```text
install "ipywidgets" for Jupyter support
```

Meaning:

Rich live display support in Jupyter would work better with `ipywidgets`.

Fix:

Install `ipywidgets` if desired.

## Incorrect Generated Answers

Cell 7 answer:

```text
Microsoft Cognitive Protocol
```

Cell 10 evaluated answer:

```text
Model Consumption Protocol
```

Expected answer:

```text
Model Context Protocol
```

This is the most important issue in the notebook.

## Weak Evaluation Design

The evaluation passes despite the wrong acronym expansion.

Reasons:

1. `AnswerRelevancyMetric` checks relevance, not factual correctness.
2. Custom GEval metrics only receive `ACTUAL_OUTPUT`.
3. No metric compares actual output to expected output strongly enough.
4. No retrieval context is included.
5. No faithfulness or groundedness metric is used.

## Missing Retrieval Context

The test case shows:

```text
retrieval_context=None
```

This prevents proper RAG-specific evaluation.

## Non-Determinism

The LLM uses:

```python
temperature=0.5
```

The chain is invoked multiple times.

This causes different generated answers.

## Live Web Dependency

The notebook depends on a live website.

This can reduce reproducibility.

## Temporary Vector Store

No `persist_directory` is set for Chroma.

The vector store is rebuilt each session.

## Unused Imports

Unused imports:

```python
Document
List
```

## Redundant Import

`ChatOllama` is imported in both cell 3 and cell 4.

## Typo

Variable:

```python
completness_metrics
```

should be:

```python
completeness_metrics
```

## 15. Security Considerations

The `.env` file contains secrets.

Key names include:

```text
CONFIDENT_API_KEY
AZURE_OPENAI_API_KEY
OPENAI_API_KEY
```

These values should remain private.

The notebook output exposes a Confident AI test run link. Depending on the platform permissions, that link may reveal evaluation data.

The notebook sends evaluation data to Azure OpenAI and Confident AI. This matters if the input, output, or retrieved context contains sensitive data.

For sensitive enterprise RAG systems, confirm:

1. What data is sent to external evaluators.
2. Whether telemetry is enabled.
3. Whether result upload is enabled.
4. Whether logs contain confidential information.

## 16. Expected Outputs And Their Meaning

## RAG Answer Output

Expected from cell 7:

```text
An answer to "What is MCP?"
```

Actual displayed output:

```text
MCP (Microsoft Cognitive Protocol) is an API protocol that standardizes how AI features work, adding context for LLMs.
```

Meaning:

The chain ran successfully, but the answer is factually wrong.

## Dataset Display

Expected from cell 10:

```text
An EvaluationDataset with one LLMTestCase.
```

Actual dataset includes:

```text
input='What is MCP?'
actual_output="MCP likely stands for Model Consumption Protocol..."
expected_output='The Model Context Protocol (MCP)...'
```

Meaning:

The evaluation case was created, but the actual output differs from the expected answer.

## Evaluation Result

Expected from cell 14:

```text
Metric scores and pass/fail status.
```

Actual result:

```text
Completeness [GEval]: 0.73, passed
Answer Relevancy: 1.00, passed
Concise [GEval]: 0.75, passed
```

Meaning:

The answer passed the configured metrics, but the configured metrics are insufficient to catch factual errors.

## 17. Opportunities For Improvement

## Improve Determinism

Use one question variable:

```python
question = "What is MCP?"
```

Use it everywhere:

```python
actual_output = chain.invoke(question)
```

Set a lower temperature:

```python
temperature=0
```

or:

```python
temperature=0.1
```

## Capture Retrieval Context

Instead of hiding retrieval inside the chain only, capture retrieved docs:

```python
question = "What is MCP?"
retrieved_docs = retriever.invoke(question)
retrieval_context = [doc.page_content for doc in retrieved_docs]
actual_output = chain.invoke(question)
```

Then:

```python
test_case = LLMTestCase(
    input=question,
    actual_output=actual_output,
    expected_output=expected_output,
    retrieval_context=retrieval_context
)
```

This enables RAG-specific evaluation.

## Add Better Metrics

Add metrics that test:

1. Faithfulness.
2. Hallucination.
3. Contextual precision.
4. Contextual recall.
5. Answer correctness.
6. Semantic similarity to expected answer.

The current metrics test relevance and style more than truth.

## Make GEval Use Better Parameters

For completeness, include:

```text
INPUT
ACTUAL_OUTPUT
EXPECTED_OUTPUT
```

For faithfulness, include:

```text
ACTUAL_OUTPUT
RETRIEVAL_CONTEXT
```

The current custom metrics only include `ACTUAL_OUTPUT`, which is too little information.

## Update Deprecated API

Replace:

```python
LLMTestCaseParams
```

with:

```python
SingleTurnParams
```

according to the installed DeepEval version.

## Log Hyperparameters

Log:

1. Source URL.
2. Chunk size.
3. Chunk overlap.
4. Embedding model.
5. Vector database.
6. Retriever `k`.
7. Prompt template.
8. Chat model.
9. Temperature.
10. Max tokens.

This makes evaluation runs comparable.

## Persist Or Version The Knowledge Source

For reproducibility, save the source article content locally or snapshot it.

Live web pages can change.

## Persist Chroma If Needed

Use:

```python
persist_directory="..."
```

if the vector store should survive notebook restarts.

## Set User Agent

Set:

```python
USER_AGENT
```

before using `WebBaseLoader`.

## Improve Prompt

Use stricter grounding instructions:

```text
Answer only using the provided context.
If the context does not contain the answer, say you do not know.
Do not guess acronym expansions.
```

This would help prevent mistakes like "Microsoft Cognitive Protocol" or "Model Consumption Protocol."

## Add More Test Cases

One test case is not enough.

Add questions such as:

1. What problem does MCP solve?
2. How does MCP connect LLMs to tools?
3. What are MCP clients and servers?
4. What is the difference between MCP and traditional API integration?
5. What should the model answer if the context does not mention a topic?

## 18. Final Interpretation

The notebook successfully demonstrates the mechanics of a RAG pipeline:

1. Load web content.
2. Split it into chunks.
3. Embed chunks.
4. Store chunks in Chroma.
5. Retrieve relevant chunks.
6. Generate an answer with an LLM.
7. Evaluate the answer with DeepEval.

It also demonstrates a common evaluation trap:

The answer can be relevant, concise, and rated as complete by a weak evaluator setup, while still being factually incorrect.

The key learning from this notebook is not only how to build and evaluate a RAG chain, but why evaluation metrics must be aligned with the actual risks of the system.

For this notebook, the biggest risk is factual grounding. The current evaluation does not adequately test that. A stronger version should capture retrieval context, compare the answer against the expected output, use faithfulness and correctness metrics, reduce randomness, and log hyperparameters for reproducibility.

