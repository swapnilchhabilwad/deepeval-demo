# Complete Technical Walkthrough

This Markdown file is intentionally self-contained. It includes a detailed explanation of `Section 7\TestingRAGAwithRAGA.ipynb`, followed by a full export of every notebook cell and stored output in the exact order they appear.

## High-Level Purpose

Theme: RAG application evaluation with RAGAS.

This notebook builds a LangChain RAG pipeline over a Descope MCP article, generates answers with local Ollama, converts question-answer-context records into a RAGAS dataset, and evaluates the RAG application with RAGAS metrics such as context recall, noise sensitivity, faithfulness, factual correctness, and answer relevancy.

## Architecture And Workflow

`	ext
Web article -> WebBaseLoader -> text splitter -> Ollama embeddings -> Chroma retriever -> RetrievalQA/LCEL answer -> RAGAS EvaluationDataset -> RAGAS metrics
`

The workflow is teaching-oriented: each section introduces a concept, executes a small example, and stores the notebook output so the result can be inspected later without rerunning the notebook.

## Notebook Structure

- Total cells: $cellCount
- Markdown cells: $markdownCount
- Code cells: $codeCount
- Kernel display name: $kernel
- Python version recorded in notebook metadata: $pyver

## Imported Dependencies In This Notebook

- `from langchain_chroma import Chroma  # Import Chroma database wrapper for lightweight in-memory vector storage`
- `from langchain_classic.chains import RetrievalQA # changed this line from from langchain.chains import RetrievalQA  # Import legacy RetrievalQA class to quickly bundle retriever and LLM`
- `from langchain_community.document_loaders import WebBaseLoader  # Import WebBaseLoader to scrape text content recursively from URLs`
- `from langchain_core.documents import Document  # Import Document object type to represent retrieved text metadata and contents`
- `from langchain_core.output_parsers import StrOutputParser  # Import StrOutputParser to cleanly convert the model's message object to raw string`
- `from langchain_core.prompts import ChatPromptTemplate  # Import ChatPromptTemplate to format structured instructions for the model`
- `from langchain_core.runnables import RunnablePassthrough  # Import RunnablePassthrough to cleanly pipe context inputs untouched`
- `from langchain_ollama import ChatOllama  # Import ChatOllama to configure local models`
- `from langchain_ollama import OllamaEmbeddings, ChatOllama  # Import local embeddings and chat LLM integration wrappers for Ollama`
- `from langchain_text_splitters import RecursiveCharacterTextSplitter  # Import splitter to break text down into semantic chunks`
- `from ragas import (EvaluationDataset, evaluate)`
- `from ragas.embeddings import LangchainEmbeddingsWrapper`
- `from ragas.llms import LangchainLLMWrapper`
- `from ragas.metrics import LLMContextRecall, NoiseSensitivity, Faithfulness, FactualCorrectness, AnswerRelevancy`
- `from ragas.run_config import RunConfig`
- `from typing import List  # Import List type hinting to specify list elements`

## Local Evaluation Artifacts

No local `.deepeval` artifact folder was found beside this notebook.

## Cell-By-Cell Inventory

| Cell | Type | Execution | Outputs | What It Does |
|---:|---|---:|---:|---|
| 0 | code | 20 | 0 | Code cell. See full source and stored outputs below. Preview: from langchain_ollama import OllamaEmbeddings, ChatOllama  # Import local embeddings and chat LLM integration wrappers for Ollama from langchain_chroma import Chroma  # Import Chro... |
| 1 | code | 19 | 0 | Code cell. See full source and stored outputs below. Preview: from langchain_ollama import ChatOllama  # Import ChatOllama to configure local models      llm = ChatOllama(  # Instantiate ChatOllama connection     base_url="http://localhost:11... |
| 2 | code | 3 | 0 | Code cell. See full source and stored outputs below. Preview: # Load data from Web loader = WebBaseLoader("https://www.descope.com/learn/post/mcp")  # Instantiate web scraper loading a specific article on Model Context Protocol data = loader.... |
| 3 | code | 4 | 1 | Code cell. See full source and stored outputs below. Preview: response = chain.invoke("What is MCP")  print(response) |
| 4 | code | 5 | 0 | Code cell. See full source and stored outputs below. Preview: from langchain_classic.chains import RetrievalQA # changed this line from from langchain.chains import RetrievalQA  # Import legacy RetrievalQA class to quickly bundle retriever an... |
| 5 | code | 6 | 0 | Code cell. See full source and stored outputs below. Preview: def query_with_context(question):  # Define a helper function to retrieve context and generate answer simultaneously     retrieved_document = retrieve_and_format(question)  # Fetch... |
| 6 | code | 7 | 2 | Code cell. See full source and stored outputs below. Preview: actual, context = query_with_context("What is MCP")  # Execute the query_with_context helper function for "What is MCP"  actual, context  # Output the actual generated response and... |
| 7 | markdown |  | 0 | Markdown narrative/section marker: ### Testing RAGA Application with RAGAs |
| 8 | code | 8 | 0 | Code cell. See full source and stored outputs below. Preview: test_data = [  # Define a list of raw test data dictionaries containing inputs and reference expected outputs     {  # Start of first dictionary         "input": "What is MCP",  # ... |
| 9 | code | 14 | 1 | Code cell. See full source and stored outputs below. Preview: dataset = []  for question in test_data:     context, actual = query_with_context(question['input'])          dataset.append({         "user_input": question['input'],         "ret... |
| 10 | code | 18 | 2 | Code cell. See full source and stored outputs below. Preview: from ragas.metrics import LLMContextRecall, NoiseSensitivity, Faithfulness, FactualCorrectness, AnswerRelevancy from ragas.llms import LangchainLLMWrapper from ragas.embeddings imp... |

## Important Implementation Notes

The exact source code, markdown text, warnings, displayed objects, tracebacks, and stored outputs are preserved in the full export below. The inventory above is a guide; the export below is the audit trail.

If a cell uses live services such as Ollama, DuckDuckGo, LangChain Hub, Hugging Face model downloads, RAGAS evaluator calls, or DeepEval/Confident AI, rerunning it can produce different results from the stored output. Live web search and model generation are especially non-deterministic.

Where metrics are used, remember that each metric only measures its own target. A tool-correctness score can pass even when the final answer is weak. A relevancy score can pass even when exact answer completeness is not verified. A RAG metric can fail because retrieved context is noisy even if some useful evidence is present.

## Improvement Opportunities

Use deterministic model settings for reproducible tests, capture all required outputs in structured test cases, prefer stable/mocked external tools for tests, and keep metric choice aligned with the behavior being evaluated. For RAG notebooks, clean source documents before chunking and make retriever settings explicit. For agent notebooks, capture every intermediate tool call instead of only the first one.

## Full Notebook Export

# TestingRAGAwithRAGA.ipynb - Full Notebook Export

Source notebook: `Section 7/TestingRAGAwithRAGA.ipynb`

## Cell 0 - code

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

## Cell 1 - code

```python
from langchain_ollama import ChatOllama  # Import ChatOllama to configure local models
    
llm = ChatOllama(  # Instantiate ChatOllama connection
    base_url="http://localhost:11434",  # Provide the standard port where the Ollama server is hosted locally
    model="qwen2.5-coder:7b",   # or just "llama3.2"  # Load the llama3.2 model for general text generation
    temperature=0.5,  # Control response randomness to make summaries consistent and precise
    num_predict=250  # Limit output generation to 250 tokens per invoke call
)  # Close the ChatOllama instantiation
```

## Cell 2 - code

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

## Cell 3 - code

```python
response = chain.invoke("What is MCP")

print(response)
```

### Outputs

Output type: stream

Name: stdout

```text
MCP stands for Model Context Protocol. It's a standard that helps integrate Large Language Models (LLMs) with external systems by providing context and definitions for API features. This allows LLMs to understand and use functions more effectively without needing model-specific function schemas or handlers.
```

## Cell 4 - code

```python
from langchain_classic.chains import RetrievalQA # changed this line from from langchain.chains import RetrievalQA  # Import legacy RetrievalQA class to quickly bundle retriever and LLM

# It is going to use the LLM and Vector database stored information (RAG)
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)  # Instantiate qa_chain using the configured llama model and Chroma retriever
```

## Cell 5 - code

```python
def query_with_context(question):  # Define a helper function to retrieve context and generate answer simultaneously
    retrieved_document = retrieve_and_format(question)  # Fetch and format the retrieved knowledge chunks from Chroma
    response = qa_chain.run(question)  # Trigger the RAG chain run to fetch the core string response
    return retrieved_document, response  # Return the tuple of retrieved document context and actual generated output
```

## Cell 6 - code

```python
actual, context = query_with_context("What is MCP")  # Execute the query_with_context helper function for "What is MCP"

actual, context  # Output the actual generated response and retrieved context to confirm successful extraction
```

### Outputs

Output type: stream

Name: stderr

```text
C:\Users\SwapnilRChhabilwad\AppData\Local\Temp\ipykernel_22716\4146353898.py:3: LangChainDeprecationWarning: The method `Chain.run` was deprecated in langchain-classic 0.1.0 and will be removed in 2.0.0. Use `invoke` instead.
  response = qa_chain.run(question)  # Trigger the RAG chain run to fetch the core string response
```

Output type: execute_result

```text
("## Why this matters\n\nnot mutually exclusive with MCP; the new protocol simply standardizes how this API feature works, adding context for the LLM. This is achieved by streaming tool definitions (including their capabilities, data stores, and possible prompts) to LLMs from the MCP server.\xa0Without MCP, when you use a function call directly with an LLM API, you need to:Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.Implement handlers (the\n\nWhat Is the Model Context Protocol (MCP) and How It WorksSkip to main contentArrow RightGet your complimentary copy of the Gartner Report: IAM Adapts to Secure and Enable AI Agents. Let's go >Log InUser CircleProductUse CasesDevelopersCustomersResourcesCompanyPricingSign upArrow RightBook a demoArrow Right# Contents\n\n## Summary\nExplains the Model Context Protocol (MCP), how it standardizes LLM integration with external systems, and its client-server architecture.\n\nknown as Codeium, an IDE with MCP support through the Cascade clientContinue: Open-source AI coding companion for JetBrains and VS CodeVisual Studio Code: Microsoftâ€™s IDE, which added MCP support in June 2025JetBrains IDEs: Full coding suite that added AI Assistant MCP integration in August 2025Xcode: Appleâ€™s IDE, which received MCP support through GitHub Copilot in August 2025Eclipse: Open-source IDE with MCP support through GitHub Copilot as of August 2025Zed: Performance-focused code editor",
 'The Model Context Protocol (MCP) is a protocol that standardizes how large language models (LLMs) integrate with external systems. It allows for the streaming of tool definitions, including their capabilities, data stores, and possible prompts, to LLMs from an MCP server. This simplifies the process of using function calls directly with an LLM API by eliminating the need to define model-specific function schemas or implement handlers manually.')
```

## Cell 7 - markdown

### Testing RAGA Application with RAGAs

## Cell 8 - code

```python
test_data = [  # Define a list of raw test data dictionaries containing inputs and reference expected outputs
    {  # Start of first dictionary
        "input": "What is MCP",  # Define the test prompt query
        "reference": "The Model Context Protocol (MCP) addresses this challenge by providing a standardized way for LLMs to connect with external data sources and toolsâ€”essentially a â€œuniversal remoteâ€ for AI apps. Released by Anthropic as an open-source protocol, MCP builds on existing function calling by eliminating the need for custom integration between LLMs and other apps."
    },  # End of first dictionary
    {  # Start of second dictionary
        "input": "What is Relationship between function calling & Model Context Protocol",  # Define the second prompt query
        "reference": "The Model Context Protocol (MCP) builds on top of function calling, a well-established feature that allows large language models (LLMs) to invoke predetermined functions based on user requests. MCP simplifies and standardizes the development process by connecting AI applications to context while leveraging function calling to make API interactions more consistent across different applications and model vendors."
    },  # End of second dictionary
    {  # Start of third dictionary
        "input": "What are the core components of MCP, just give the heading",  # Define the third prompt query requesting headings
        "reference":""" 
                    - MCP Client
                    - MCP Servers
                    - Protocol Handshake
                    - Capability Discovery
                """
    }
]  # Close test data list
```

## Cell 9 - code

```python
dataset = []

for question in test_data:
    context, actual = query_with_context(question['input'])
    
    dataset.append({
        "user_input": question['input'],
        "retrieved_contexts": [context],
        "response": actual,
        "reference": question['reference']
    })

dataset
```

### Outputs

Output type: execute_result

```text
[{'user_input': 'What is MCP',
  'retrieved_contexts': ["## Why this matters\n\nnot mutually exclusive with MCP; the new protocol simply standardizes how this API feature works, adding context for the LLM. This is achieved by streaming tool definitions (including their capabilities, data stores, and possible prompts) to LLMs from the MCP server.\xa0Without MCP, when you use a function call directly with an LLM API, you need to:Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.Implement handlers (the\n\nWhat Is the Model Context Protocol (MCP) and How It WorksSkip to main contentArrow RightGet your complimentary copy of the Gartner Report: IAM Adapts to Secure and Enable AI Agents. Let's go >Log InUser CircleProductUse CasesDevelopersCustomersResourcesCompanyPricingSign upArrow RightBook a demoArrow Right# Contents\n\n## Summary\nExplains the Model Context Protocol (MCP), how it standardizes LLM integration with external systems, and its client-server architecture.\n\nknown as Codeium, an IDE with MCP support through the Cascade clientContinue: Open-source AI coding companion for JetBrains and VS CodeVisual Studio Code: Microsoftâ€™s IDE, which added MCP support in June 2025JetBrains IDEs: Full coding suite that added AI Assistant MCP integration in August 2025Xcode: Appleâ€™s IDE, which received MCP support through GitHub Copilot in August 2025Eclipse: Open-source IDE with MCP support through GitHub Copilot as of August 2025Zed: Performance-focused code editor"],
  'response': 'The Model Context Protocol (MCP) is a protocol that standardizes how large language models (LLMs) integrate with external systems. It allows for the streaming of tool definitions, including their capabilities, data stores, and possible prompts, to LLMs from an MCP server. This simplifies the process of using function calls directly with LLM APIs by eliminating the need to define model-specific function schemas or implement handlers.',
  'reference': 'The Model Context Protocol (MCP) addresses this challenge by providing a standardized way for LLMs to connect with external data sources and toolsâ€”essentially a â€œuniversal remoteâ€ for AI apps. Released by Anthropic as an open-source protocol, MCP builds on existing function calling by eliminating the need for custom integration between LLMs and other apps.'},
 {'user_input': 'What is Relationship between function calling & Model Context Protocol',
  'retrieved_contexts': ["while building on top of function callingâ€”the primary method for calling APIs from LLMsâ€”to make development simpler and more consistent.\xa0Relationship between function calling & Model Context ProtocolFunction calling, which allows LLMs to invoke predetermined functions based on user requests, is a well-established feature of modern AI models. Sometimes referred to as â€œtool use,â€ function calling is not mutually exclusive with MCP; the new protocol simply standardizes how this API feature works,\n\nsimilar functions in totally unexpected ways, creating unpredictable or undesirable results. This fragmentation can lead to end user confusion or frustration as different developers and companies implement inconsistent integrations.However, itâ€™s important to understand that MCP doesnâ€™t solve the NxM problem by simply replacing the integration methods that came before. It connects AI apps to context while building on top of function callingâ€”the primary method for calling APIs from LLMsâ€”to make\n\nexecuting them.Creating a universal, plug-and-play format where any AI app can use any tool without custom integration code.You might be familiar with AI apps that use function calling, like Custom GPTs using GPT Actions. A Custom GPT can determine which API call resolves the user's prompt, create the necessary JSON, then make the API call with it. While this allows some purpose-built tooling, itâ€™s bound to OpenAIâ€™s ecosystem. MCP brings similar capabilities to any AI application that\n\nnot mutually exclusive with MCP; the new protocol simply standardizes how this API feature works, adding context for the LLM. This is achieved by streaming tool definitions (including their capabilities, data stores, and possible prompts) to LLMs from the MCP server.\xa0Without MCP, when you use a function call directly with an LLM API, you need to:Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.Implement handlers (the"],
  'response': "The Relationship between function calling & Model Context Protocol is that MCP doesn't solve the NxM problem by simply replacing the integration methods that came before. It connects AI apps to context while building on top of function callingâ€”the primary method for calling APIs from LLMsâ€”to make executing them a universal, plug-and-play format where any AI app can use any tool without custom integration code.",
  'reference': 'The Model Context Protocol (MCP) builds on top of function calling, a well-established feature that allows large language models (LLMs) to invoke predetermined functions based on user requests. MCP simplifies and standardizes the development process by connecting AI applications to context while leveraging function calling to make API interactions more consistent across different applications and model vendors.'},
 {'user_input': 'What are the core components of MCP, just give the heading',
  'retrieved_contexts': ["What Is the Model Context Protocol (MCP) and How It WorksSkip to main contentArrow RightGet your complimentary copy of the Gartner Report: IAM Adapts to Secure and Enable AI Agents. Let's go >Log InUser CircleProductUse CasesDevelopersCustomersResourcesCompanyPricingSign upArrow RightBook a demoArrow Right# Contents\n\n## Summary\nExplains the Model Context Protocol (MCP), how it standardizes LLM integration with external systems, and its client-server architecture.\n\nknown as Codeium, an IDE with MCP support through the Cascade clientContinue: Open-source AI coding companion for JetBrains and VS CodeVisual Studio Code: Microsoftâ€™s IDE, which added MCP support in June 2025JetBrains IDEs: Full coding suite that added AI Assistant MCP integration in August 2025Xcode: Appleâ€™s IDE, which received MCP support through GitHub Copilot in August 2025Eclipse: Open-source IDE with MCP support through GitHub Copilot as of August 2025Zed: Performance-focused code editor\n\nof ContentsLLM isolation & the NxM problemMCP architecture and core componentsHow MCP worksMCP client & server ecosystemSecurity considerations for MCP serversConclusionIdentity and auth news.  Straight to your inbox.SubscribeSummarize with AI Don't have the time to read the entire post? Our human writers will be sad, but we understand. Summarize the post with your preferred LLM here instead.Summarize with AILarge language models (LLMs) like Claude, ChatGPT, Gemini, and Llama have completely\n\nnot mutually exclusive with MCP; the new protocol simply standardizes how this API feature works, adding context for the LLM. This is achieved by streaming tool definitions (including their capabilities, data stores, and possible prompts) to LLMs from the MCP server.\xa0Without MCP, when you use a function call directly with an LLM API, you need to:Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.Implement handlers (the"],
  'response': 'MCP Architecture and Core Components',
  'reference': ' \n                    - MCP Client\n                    - MCP Servers\n                    - Protocol Handshake\n                    - Capability Discovery\n                '}]
```

## Cell 10 - code

```python
from ragas.metrics import LLMContextRecall, NoiseSensitivity, Faithfulness, FactualCorrectness, AnswerRelevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas import (EvaluationDataset, evaluate)
from ragas.run_config import RunConfig



evaluator_llm = LangchainLLMWrapper(llm)
evaluator_embeddings = LangchainEmbeddingsWrapper(
    OllamaEmbeddings(model="nomic-embed-text")
)
evaluation_dataset = EvaluationDataset.from_list(dataset)


result = evaluate(
    dataset=evaluation_dataset,
    metrics=[
        Faithfulness(),
        AnswerRelevancy(),
    ],
    llm=evaluator_llm,
    embeddings=evaluator_embeddings,
    run_config=RunConfig(
        timeout=300,
        max_workers=1,
        max_retries=2,
    ),
)

result
```

### Outputs

Output type: stream

Name: stderr

```text
C:\Users\SwapnilRChhabilwad\AppData\Local\Temp\ipykernel_22716\2277718466.py:1: DeprecationWarning: Importing LLMContextRecall from 'ragas.metrics' is deprecated and will be removed in v1.0. Please use 'ragas.metrics.collections' instead. Example: from ragas.metrics.collections import LLMContextRecall
  from ragas.metrics import LLMContextRecall, NoiseSensitivity, Faithfulness, FactualCorrectness, AnswerRelevancy
C:\Users\SwapnilRChhabilwad\AppData\Local\Temp\ipykernel_22716\2277718466.py:1: DeprecationWarning: Importing NoiseSensitivity from 'ragas.metrics' is deprecated and will be removed in v1.0. Please use 'ragas.metrics.collections' instead. Example: from ragas.metrics.collections import NoiseSensitivity
  from ragas.metrics import LLMContextRecall, NoiseSensitivity, Faithfulness, FactualCorrectness, AnswerRelevancy
C:\Users\SwapnilRChhabilwad\AppData\Local\Temp\ipykernel_22716\2277718466.py:1: DeprecationWarning: Importing Faithfulness from 'ragas.metrics' is deprecated and will be removed in v1.0. Please use 'ragas.metrics.collections' instead. Example: from ragas.metrics.collections import Faithfulness
  from ragas.metrics import LLMContextRecall, NoiseSensitivity, Faithfulness, FactualCorrectness, AnswerRelevancy
C:\Users\SwapnilRChhabilwad\AppData\Local\Temp\ipykernel_22716\2277718466.py:1: DeprecationWarning: Importing FactualCorrectness from 'ragas.metrics' is deprecated and will be removed in v1.0. Please use 'ragas.metrics.collections' instead. Example: from ragas.metrics.collections import FactualCorrectness
  from ragas.metrics import LLMContextRecall, NoiseSensitivity, Faithfulness, FactualCorrectness, AnswerRelevancy
C:\Users\SwapnilRChhabilwad\AppData\Local\Temp\ipykernel_22716\2277718466.py:1: DeprecationWarning: Importing AnswerRelevancy from 'ragas.metrics' is deprecated and will be removed in v1.0. Please use 'ragas.metrics.collections' instead. Example: from ragas.metrics.collections import AnswerRelevancy
  from ragas.metrics import LLMContextRecall, NoiseSensitivity, Faithfulness, FactualCorrectness, AnswerRelevancy
C:\Users\SwapnilRChhabilwad\AppData\Local\Temp\ipykernel_22716\2277718466.py:9: DeprecationWarning: LangchainLLMWrapper is deprecated and will be removed in a future version. Use llm_factory instead: from openai import OpenAI; from ragas.llms import llm_factory; llm = llm_factory('gpt-4o-mini', client=OpenAI(api_key='...'))
  evaluator_llm = LangchainLLMWrapper(llm)
C:\Users\SwapnilRChhabilwad\AppData\Local\Temp\ipykernel_22716\2277718466.py:10: DeprecationWarning: LangchainEmbeddingsWrapper is deprecated and will be removed in a future version. Use the modern embedding providers instead: embedding_factory('openai', model='text-embedding-3-small', client=openai_client) or from ragas.embeddings import OpenAIEmbeddings, GoogleEmbeddings, HuggingFaceEmbeddings
  evaluator_embeddings = LangchainEmbeddingsWrapper(
Evaluating: 100%|â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ| 6/6 [14:04<00:00, 140.82s/it]
```

Output type: execute_result

```text
{'faithfulness': 0.6667, 'answer_relevancy': 0.7194}
```

