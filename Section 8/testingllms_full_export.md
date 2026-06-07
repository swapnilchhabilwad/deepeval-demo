# Complete Technical Walkthrough

This Markdown file is intentionally self-contained. It includes a detailed explanation of `Section 8\testingllms.ipynb`, followed by a full export of every notebook cell and stored output in the exact order they appear.

## High-Level Purpose

Theme: basic LLM and Hugging Face pipeline testing.

This notebook demonstrates simple LLM tasks with Ollama and Hugging Face Transformers pipelines. It covers sentiment analysis, summarization/text generation, text classification, zero-shot classification, named entity recognition, and experiments with default and custom Hugging Face models.

## Architecture And Workflow

`	ext
Input text -> Ollama prompt or Transformers pipeline -> model output -> printed/displayed classification, generated text, or extracted entities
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
- `import ollama`
- `import transformers`

## Local Evaluation Artifacts

No local `.deepeval` artifact folder was found beside this notebook.

## Cell-By-Cell Inventory

| Cell | Type | Execution | Outputs | What It Does |
|---:|---|---:|---:|---|
| 0 | markdown |  | 0 | Markdown narrative/section marker: #### Testing LLMs  In this section, we will discuss testing LLMs which we used as Judge to evaluate our metrics before in DeepEval and RAGAs  <img src="./img/TestingLLMs.png" width... |
| 1 | markdown |  | 0 | Markdown narrative/section marker: #### Simple Code using Ollama for Sentiment Analysis |
| 2 | code | 1 | 1 | Code cell. See full source and stored outputs below. Preview: import ollama  def analyse_sentiment(text):     prompt = f"Analyse the sentiment of this text and give me POSITIVE, NEGATIVE and NEUTRAL for this {text}"          response = ollama... |
| 3 | markdown |  | 0 | Markdown narrative/section marker: #### Text Summarization (Classification) ðŸ“š |
| 4 | code | 5 | 1 | Code cell. See full source and stored outputs below. Preview: import ollama  def summarize_text(text):     prompt = f"Please provide a consice summary of the given {text} and keep it as simple as possible"          response = ollama.chat(mode... |
| 5 | markdown |  | 0 | Markdown narrative/section marker: ### NLP Library (Transformer) from HuggingFace |
| 6 | code | 6 | 0 | Code cell. See full source and stored outputs below. Preview: # !pip install transformers # !pip install evaluate # !pip install tensorflow # !pip install tf-keras # !pip install scikit-learn |
| 7 | code | 4 | 2 | Code cell. See full source and stored outputs below. Preview: from transformers import pipeline  classifier = pipeline("sentiment-analysis") classifier("I love this food")  |
| 8 | code | 5 | 2 | Code cell. See full source and stored outputs below. Preview: from transformers import pipeline  classifier = pipeline("text-classification") classifier("I think I love this food eventhough many people says its terrible and bad and worst")  |
| 9 | markdown |  | 0 | Markdown narrative/section marker: #### Text Summarization (Classification) ðŸ“š |
| 10 | code | 2 | 1 | Code cell. See full source and stored outputs below. Preview: import transformers print(transformers.__version__) |
| 11 | code | 3 | 1 | Code cell. See full source and stored outputs below. Preview: import transformers print(transformers.__file__) print(transformers.__version__) |
| 12 | code | 6 | 2 | Code cell. See full source and stored outputs below. Preview: from transformers import pipeline  generator = pipeline(     "text-generation",     model="google/flan-t5-base" )  result = generator(     f"Summarize the following text:\n\n{text}... |
| 13 | code | 7 | 1 | Code cell. See full source and stored outputs below. Preview: summary |
| 14 | markdown |  | 0 | Markdown narrative/section marker: #### Testing custom LLM model from HF ðŸ§ ðŸ¤– |
| 15 | code | 9 | 2 | Code cell. See full source and stored outputs below. Preview: from transformers import pipeline  classifier = pipeline("text-classification", model="ExecuteAutomation/bert-base-text-classification-model") classifier("I think I love this food ... |
| 16 | code | 10 | 2 | Code cell. See full source and stored outputs below. Preview: from transformers import pipeline  classifier = pipeline("text-classification", model="ExecuteAutomation/bert-base-text-classification-model")  classifier([     'I like learning AI... |
| 17 | markdown |  | 0 | Markdown narrative/section marker: #### Might get Failed in following scenario. |
| 18 | code | 13 | 2 | Code cell. See full source and stored outputs below. Preview: from transformers import pipeline  classifier = pipeline("text-classification", model="ExecuteAutomation/bert-base-text-classification-model") #classifier('My child plays tennis al... |
| 19 | markdown |  | 0 | Markdown narrative/section marker: #### Zero Shot Classification |
| 20 | code | 14 | 2 | Code cell. See full source and stored outputs below. Preview: from transformers import pipeline  classifier = pipeline("zero-shot-classification")  classifier("I love learning Machine Learning and AI Testing from ExecuteAutomation",          ... |
| 21 | markdown |  | 0 | Markdown narrative/section marker: #### NER Classification |
| 22 | code | 15 | 2 | Code cell. See full source and stored outputs below. Preview: from transformers import pipeline  classifier = pipeline("ner", grouped_entities=True) classifier("Karthik is working in ExecuteAutomation and living in NZ and my email is karthik@... |

## Important Implementation Notes

The exact source code, markdown text, warnings, displayed objects, tracebacks, and stored outputs are preserved in the full export below. The inventory above is a guide; the export below is the audit trail.

If a cell uses live services such as Ollama, DuckDuckGo, LangChain Hub, Hugging Face model downloads, RAGAS evaluator calls, or DeepEval/Confident AI, rerunning it can produce different results from the stored output. Live web search and model generation are especially non-deterministic.

Where metrics are used, remember that each metric only measures its own target. A tool-correctness score can pass even when the final answer is weak. A relevancy score can pass even when exact answer completeness is not verified. A RAG metric can fail because retrieved context is noisy even if some useful evidence is present.

## Improvement Opportunities

Use deterministic model settings for reproducible tests, capture all required outputs in structured test cases, prefer stable/mocked external tools for tests, and keep metric choice aligned with the behavior being evaluated. For RAG notebooks, clean source documents before chunking and make retriever settings explicit. For agent notebooks, capture every intermediate tool call instead of only the first one.

## Full Notebook Export

# testingllms.ipynb - Full Notebook Export

Source notebook: `Section 8/testingllms.ipynb`

## Cell 0 - markdown

#### Testing LLMs

In this section, we will discuss testing LLMs which we used as Judge to evaluate our metrics before in DeepEval and RAGAs

<img src="./img/TestingLLMs.png" width="800" height="400" style="display: block; margin: auto;">

## Cell 1 - markdown

#### Simple Code using Ollama for Sentiment Analysis

## Cell 2 - code

```python
import ollama

def analyse_sentiment(text):
    prompt = f"Analyse the sentiment of this text and give me POSITIVE, NEGATIVE and NEUTRAL for this {text}"
    
    response = ollama.chat(model='qwen2.5-coder:7b',messages=[{'role': 'user', 'content': prompt}])
    
    return response['message']['content']

texts = [
    "I love this product",
    "I hate the food in this resturant",
    "The movie was just okay"
]

for text in texts:
    sentiment = analyse_sentiment(text)
    print(f"Text: {text}")
    print(f"Sentiment: {sentiment}")
```

### Outputs

Output type: stream

Name: stdout

```text
Text: I love this product
Sentiment: The sentiment of the text "I love this product" is **POSITIVE**.
Text: I hate the food in this resturant
Sentiment: The sentiment of the text "I hate the food in this restaurant" is NEGATIVE.
Text: The movie was just okay
Sentiment: The sentiment of "The movie was just okay" is NEUTRAL.
```

## Cell 3 - markdown

#### Text Summarization (Classification) ðŸ“š

## Cell 4 - code

```python
import ollama

def summarize_text(text):
    prompt = f"Please provide a consice summary of the given {text} and keep it as simple as possible"
    
    response = ollama.chat(model='llama3.2:latest',messages=[{'role': 'user', 'content': prompt}])
    
    return response['message']['content']

text = """
        Function calling, which allows LLMs to invoke predetermined functions based on user requests, is a well-established feature of modern AI models. Sometimes referred to as â€œtool use,â€ function calling is not mutually exclusive with MCP; the new protocol simply standardizes how this API feature works. 

        Without MCP, when you use a function call directly with an LLM API, you need to:

        Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.
        Implement handlers (the actual code that executes when a function is called) for those functions.
        Create different implementations for each model you support.
        MCP standardizes this process by:

        Defining a consistent way to specify tools (functions) across any AI system.
        Providing a protocol for discovering available tools and executing them.
        Creating a universal, plug-and-play format where any AI app can use any tool without custom integration code.
        You might be familiar with AI apps that use function calling, like Custom GPTs using GPT Actions. A Custom GPT can determine which API call resolves the user's prompt, create the necessary JSON, then make the API call with it. While this allows some purpose-built tooling, itâ€™s bound to OpenAIâ€™s ecosystem. MCP brings similar capabilities to any AI application that implements the protocol, regardless of the underlying model vendor.
"""

summary = summarize_text(text)
print(f"Text: {text}")
print(f"Summary: {summary}")
```

### Outputs

Output type: stream

Name: stdout

```text
Text: 
        Function calling, which allows LLMs to invoke predetermined functions based on user requests, is a well-established feature of modern AI models. Sometimes referred to as â€œtool use,â€ function calling is not mutually exclusive with MCP; the new protocol simply standardizes how this API feature works. 

        Without MCP, when you use a function call directly with an LLM API, you need to:

        Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.
        Implement handlers (the actual code that executes when a function is called) for those functions.
        Create different implementations for each model you support.
        MCP standardizes this process by:

        Defining a consistent way to specify tools (functions) across any AI system.
        Providing a protocol for discovering available tools and executing them.
        Creating a universal, plug-and-play format where any AI app can use any tool without custom integration code.
        You might be familiar with AI apps that use function calling, like Custom GPTs using GPT Actions. A Custom GPT can determine which API call resolves the user's prompt, create the necessary JSON, then make the API call with it. While this allows some purpose-built tooling, itâ€™s bound to OpenAIâ€™s ecosystem. MCP brings similar capabilities to any AI application that implements the protocol, regardless of the underlying model vendor.

Summary: Here's a concise summary:

Function calling is a feature in LLMs where they can invoke predetermined functions based on user requests. 

* Without MCP (Model Protocol Coalition), using function calls requires:
	+ Defining model-specific function schemas
	+ Implementing handlers for those functions
	+ Creating custom implementations for each model

MCP standardizes the process by:
	+ Providing a consistent way to specify tools across any AI system
	+ Discovering available tools and executing them
	+ Creating a universal, plug-and-play format for AI apps to use any tool without custom integration code.
```

## Cell 5 - markdown

### NLP Library (Transformer) from HuggingFace

## Cell 6 - code

```python
# !pip install transformers
# !pip install evaluate
# !pip install tensorflow
# !pip install tf-keras
# !pip install scikit-learn
```

## Cell 7 - code

```python
from transformers import pipeline

classifier = pipeline("sentiment-analysis")
classifier("I love this food")
```

### Outputs

Output type: stream

Name: stderr

```text
[transformers] No model was supplied, defaulted to distilbert/distilbert-base-uncased-finetuned-sst-2-english and revision 714eb0f.
Using a pipeline without specifying a model name and revision in production is not recommended.
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
c:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\huggingface_hub\file_download.py:138: UserWarning: `huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them in C:\Users\SwapnilRChhabilwad\.cache\huggingface\hub\models--distilbert--distilbert-base-uncased-finetuned-sst-2-english. Caching files will still work but in a degraded version that might require more space on your disk. This warning can be disabled by setting the `HF_HUB_DISABLE_SYMLINKS_WARNING` environment variable. For more details, see https://huggingface.co/docs/huggingface_hub/how-to-cache#limitations.
To support symlinks on Windows, you either need to activate Developer Mode or to run Python as an administrator. In order to activate developer mode, see this article: https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development
  warnings.warn(message)
Loading weights: 100%|â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ| 104/104 [00:00<00:00, 5827.06it/s]
```

Output type: execute_result

```text
[{'label': 'POSITIVE', 'score': 0.999876856803894}]
```

## Cell 8 - code

```python
from transformers import pipeline

classifier = pipeline("text-classification")
classifier("I think I love this food eventhough many people says its terrible and bad and worst")
```

### Outputs

Output type: stream

Name: stderr

```text
[transformers] No model was supplied, defaulted to distilbert/distilbert-base-uncased-finetuned-sst-2-english and revision 714eb0f.
Using a pipeline without specifying a model name and revision in production is not recommended.
Loading weights: 100%|â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ| 104/104 [00:00<00:00, 5263.25it/s]
```

Output type: execute_result

```text
[{'label': 'NEGATIVE', 'score': 0.9976416826248169}]
```

## Cell 9 - markdown

#### Text Summarization (Classification) ðŸ“š

## Cell 10 - code

```python
import transformers
print(transformers.__version__)
```

### Outputs

Output type: stream

Name: stdout

```text
5.9.0
```

## Cell 11 - code

```python
import transformers
print(transformers.__file__)
print(transformers.__version__)
```

### Outputs

Output type: stream

Name: stdout

```text
c:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\transformers\__init__.py
5.9.0
```

## Cell 12 - code

```python
from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="google/flan-t5-base"
)

result = generator(
    f"Summarize the following text:\n\n{text}",
    max_new_tokens=100
)

print(result[0]["generated_text"])
```

### Outputs

Output type: stream

Name: stderr

```text
Loading weights: 100%|â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ| 282/282 [00:00<00:00, 6017.87it/s]
[transformers] The tied weights mapping and config for this model specifies to tie shared.weight to lm_head.weight, but both are present in the checkpoints with different values, so we will NOT tie them. You should update the config with `tie_word_embeddings=False` to silence this warning.
[transformers] The model 'T5ForConditionalGeneration' is not supported for text-generation. Supported models are ['PeftModelForCausalLM', 'AfmoeForCausalLM', 'ApertusForCausalLM', 'ArceeForCausalLM', 'AriaTextForCausalLM', 'BambaForCausalLM', 'BartForCausalLM', 'BertLMHeadModel', 'BertGenerationDecoder', 'BigBirdForCausalLM', 'BigBirdPegasusForCausalLM', 'BioGptForCausalLM', 'BitNetForCausalLM', 'BlenderbotForCausalLM', 'BlenderbotSmallForCausalLM', 'BloomForCausalLM', 'BltForCausalLM', 'CamembertForCausalLM', 'CodeGenForCausalLM', 'CohereForCausalLM', 'Cohere2ForCausalLM', 'Cohere2MoeForCausalLM', 'CpmAntForCausalLM', 'CTRLLMHeadModel', 'CwmForCausalLM', 'Data2VecTextForCausalLM', 'DbrxForCausalLM', 'DeepseekV2ForCausalLM', 'DeepseekV3ForCausalLM', 'DeepseekV4ForCausalLM', 'DiffLlamaForCausalLM', 'DogeForCausalLM', 'Dots1ForCausalLM', 'ElectraForCausalLM', 'Emu3ForCausalLM', 'ErnieForCausalLM', 'Ernie4_5ForCausalLM', 'Ernie4_5_MoeForCausalLM', 'Exaone4ForCausalLM', 'ExaoneMoeForCausalLM', 'FalconForCausalLM', 'FalconH1ForCausalLM', 'FalconMambaForCausalLM', 'FlexOlmoForCausalLM', 'FuyuForCausalLM', 'GemmaForCausalLM', 'Gemma2ForCausalLM', 'Gemma3ForConditionalGeneration', 'Gemma3ForCausalLM', 'Gemma3nForConditionalGeneration', 'Gemma3nForCausalLM', 'Gemma4ForConditionalGeneration', 'Gemma4AssistantForCausalLM', 'Gemma4ForCausalLM', 'GitForCausalLM', 'GlmForCausalLM', 'Glm4ForCausalLM', 'Glm4MoeForCausalLM', 'Glm4MoeLiteForCausalLM', 'GlmMoeDsaForCausalLM', 'GotOcr2ForConditionalGeneration', 'GPT2LMHeadModel', 'GPT2LMHeadModel', 'GPTBigCodeForCausalLM', 'GPTNeoForCausalLM', 'GPTNeoXForCausalLM', 'GPTNeoXJapaneseForCausalLM', 'GptOssForCausalLM', 'GPTJForCausalLM', 'GraniteForCausalLM', 'GraniteMoeForCausalLM', 'GraniteMoeHybridForCausalLM', 'GraniteMoeSharedForCausalLM', 'HeliumForCausalLM', 'HrmTextForCausalLM', 'HunYuanDenseV1ForCausalLM', 'HunYuanMoEV1ForCausalLM', 'HYV3ForCausalLM', 'HyperCLOVAXForCausalLM', 'Jais2ForCausalLM', 'JambaForCausalLM', 'JetMoeForCausalLM', 'LagunaForCausalLM', 'Lfm2ForCausalLM', 'Lfm2MoeForCausalLM', 'LlamaForCausalLM', 'Llama4ForCausalLM', 'Llama4ForCausalLM', 'LongcatFlashForCausalLM', 'MambaForCausalLM', 'Mamba2ForCausalLM', 'MarianForCausalLM', 'MBartForCausalLM', 'MegatronBertForCausalLM', 'MiniMaxForCausalLM', 'MiniMaxM2ForCausalLM', 'MinistralForCausalLM', 'Ministral3ForCausalLM', 'MistralForCausalLM', 'MixtralForCausalLM', 'MllamaForCausalLM', 'ModernBertDecoderForCausalLM', 'MoshiForCausalLM', 'MptForCausalLM', 'MusicgenForCausalLM', 'MusicgenMelodyForCausalLM', 'MvpForCausalLM', 'NanoChatForCausalLM', 'NemotronForCausalLM', 'NemotronHForCausalLM', 'OlmoForCausalLM', 'Olmo2ForCausalLM', 'Olmo3ForCausalLM', 'OlmoHybridForCausalLM', 'OlmoeForCausalLM', 'OpenAIGPTLMHeadModel', 'OPTForCausalLM', 'PegasusForCausalLM', 'PersimmonForCausalLM', 'PhiForCausalLM', 'Phi3ForCausalLM', 'Phi4MultimodalForCausalLM', 'PhimoeForCausalLM', 'PLBartForCausalLM', 'ProphetNetForCausalLM', 'Qwen2ForCausalLM', 'Qwen2MoeForCausalLM', 'Qwen3ForCausalLM', 'Qwen3_5ForCausalLM', 'Qwen3_5MoeForCausalLM', 'Qwen3_5MoeForCausalLM', 'Qwen3_5ForCausalLM', 'Qwen3MoeForCausalLM', 'Qwen3NextForCausalLM', 'RecurrentGemmaForCausalLM', 'ReformerModelWithLMHead', 'RemBertForCausalLM', 'RobertaForCausalLM', 'RobertaPreLayerNormForCausalLM', 'RoCBertForCausalLM', 'RoFormerForCausalLM', 'RwkvForCausalLM', 'SeedOssForCausalLM', 'SmolLM3ForCausalLM', 'SolarOpenForCausalLM', 'StableLmForCausalLM', 'Starcoder2ForCausalLM', 'TrOCRForCausalLM', 'VaultGemmaForCausalLM', 'WhisperForCausalLM', 'XGLMForCausalLM', 'XLMWithLMHeadModel', 'XLMRobertaForCausalLM', 'XLMRobertaXLForCausalLM', 'XLNetLMHeadModel', 'xLSTMForCausalLM', 'XmodForCausalLM', 'YoutuForCausalLM', 'ZambaForCausalLM', 'Zamba2ForCausalLM'].
[transformers] Passing `generation_config` together with generation-related arguments=({'max_new_tokens'}) is deprecated and will be removed in future versions. Please pass either a `generation_config` object OR all generation parameters explicitly, but not both.
[transformers] Both `max_new_tokens` (=100) and `max_length`(=20) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
```

Output type: stream

Name: stdout

```text
Summarize the following text:


        Function calling, which allows LLMs to invoke predetermined functions based on user requests, is a well-established feature of modern AI models. Sometimes referred to as â€œtool use,â€ function calling is not mutually exclusive with MCP; the new protocol simply standardizes how this API feature works. 

        Without MCP, when you use a function call directly with an LLM API, you need to:

        Define model-specific function schemas, which are JSON descriptions of the function, acceptable parameters, and what it returns.
        Implement handlers (the actual code that executes when a function is called) for those functions.
        Create different implementations for each model you support.
        MCP standardizes this process by:

        Defining a consistent way to specify tools (functions) across any AI system.
        Providing a protocol for discovering available tools and executing them.
        Creating a universal, plug-and-play format where any AI app can use any tool without custom integration code.
        You might be familiar with AI apps that use function calling, like Custom GPTs using GPT Actions. A Custom GPT can determine which API call resolves the user's prompt, create the necessary JSON, then make the API call with it. While this allows some purpose-built tooling, itâ€™s bound to OpenAIâ€™s ecosystem. MCP brings similar capabilities to any AI application that implements the protocol, regardless of the underlying model vendor.
```

## Cell 13 - code

```python
summary
```

### Outputs

Output type: execute_result

```text
"Here's a concise summary:\n\nFunction calling is a feature in LLMs where they can invoke predetermined functions based on user requests. \n\n* Without MCP (Model Protocol Coalition), using function calls requires:\n\t+ Defining model-specific function schemas\n\t+ Implementing handlers for those functions\n\t+ Creating custom implementations for each model\n\nMCP standardizes the process by:\n\t+ Providing a consistent way to specify tools across any AI system\n\t+ Discovering available tools and executing them\n\t+ Creating a universal, plug-and-play format for AI apps to use any tool without custom integration code."
```

## Cell 14 - markdown

#### Testing custom LLM model from HF ðŸ§ ðŸ¤–

## Cell 15 - code

```python
from transformers import pipeline

classifier = pipeline("text-classification", model="ExecuteAutomation/bert-base-text-classification-model")
classifier("I think I love this food eventhough many people says its terrible and bad and worst")
```

### Outputs

Output type: stream

Name: stderr

```text
c:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\huggingface_hub\file_download.py:138: UserWarning: `huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them in C:\Users\SwapnilRChhabilwad\.cache\huggingface\hub\models--ExecuteAutomation--bert-base-text-classification-model. Caching files will still work but in a degraded version that might require more space on your disk. This warning can be disabled by setting the `HF_HUB_DISABLE_SYMLINKS_WARNING` environment variable. For more details, see https://huggingface.co/docs/huggingface_hub/how-to-cache#limitations.
To support symlinks on Windows, you either need to activate Developer Mode or to run Python as an administrator. In order to activate developer mode, see this article: https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development
  warnings.warn(message)
Loading weights: 100%|â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ| 201/201 [00:00<00:00, 4927.93it/s]
```

Output type: execute_result

```text
[{'label': 'sadness', 'score': 0.39890527725219727}]
```

## Cell 16 - code

```python
from transformers import pipeline

classifier = pipeline("text-classification", model="ExecuteAutomation/bert-base-text-classification-model")

classifier([
    'I like learning AI Testing',
    'I started annoyed with my laptop which has no GPU',
    'I am low today',
    'I think I love this food eventhough many people says its terrible and bad and worst'
])

# classifier('My child plays tennis all the time, and this affects his studies')
```

### Outputs

Output type: stream

Name: stderr

```text
Loading weights: 100%|â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ| 201/201 [00:00<00:00, 6926.75it/s]
```

Output type: execute_result

```text
[{'label': 'joy', 'score': 0.9306565523147583},
 {'label': 'anger', 'score': 0.973496675491333},
 {'label': 'sadness', 'score': 0.9617275595664978},
 {'label': 'sadness', 'score': 0.39890527725219727}]
```

## Cell 17 - markdown

#### Might get Failed in following scenario.

## Cell 18 - code

```python
from transformers import pipeline

classifier = pipeline("text-classification", model="ExecuteAutomation/bert-base-text-classification-model")
#classifier('My child plays tennis all the time, and this affects his studies')
classifier("My child plays tennis all the time, and he don't studies because of this")
```

### Outputs

Output type: stream

Name: stderr

```text
Loading weights: 100%|â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ| 201/201 [00:00<00:00, 5927.53it/s]
```

Output type: execute_result

```text
[{'label': 'joy', 'score': 0.7203323841094971}]
```

## Cell 19 - markdown

#### Zero Shot Classification

## Cell 20 - code

```python
from transformers import pipeline

classifier = pipeline("zero-shot-classification")

classifier("I love learning Machine Learning and AI Testing from ExecuteAutomation",
           candidate_labels=["education", "marketing", "motivation", "business"])
```

### Outputs

Output type: stream

Name: stderr

```text
[transformers] No model was supplied, defaulted to facebook/bart-large-mnli and revision d7645e1.
Using a pipeline without specifying a model name and revision in production is not recommended.
c:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\huggingface_hub\file_download.py:138: UserWarning: `huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them in C:\Users\SwapnilRChhabilwad\.cache\huggingface\hub\models--facebook--bart-large-mnli. Caching files will still work but in a degraded version that might require more space on your disk. This warning can be disabled by setting the `HF_HUB_DISABLE_SYMLINKS_WARNING` environment variable. For more details, see https://huggingface.co/docs/huggingface_hub/how-to-cache#limitations.
To support symlinks on Windows, you either need to activate Developer Mode or to run Python as an administrator. In order to activate developer mode, see this article: https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development
  warnings.warn(message)
Loading weights: 100%|â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ| 515/515 [00:00<00:00, 6783.30it/s]
```

Output type: execute_result

```text
{'sequence': 'I love learning Machine Learning and AI Testing from ExecuteAutomation',
 'labels': ['motivation', 'business', 'education', 'marketing'],
 'scores': [0.36746713519096375,
  0.34937986731529236,
  0.20523692667484283,
  0.07791601121425629]}
```

## Cell 21 - markdown

#### NER Classification

## Cell 22 - code

```python
from transformers import pipeline

classifier = pipeline("ner", grouped_entities=True)
classifier("Karthik is working in ExecuteAutomation and living in NZ and my email is karthik@ea.com")
```

### Outputs

Output type: stream

Name: stderr

```text
[transformers] No model was supplied, defaulted to dbmdz/bert-large-cased-finetuned-conll03-english and revision 4c53496.
Using a pipeline without specifying a model name and revision in production is not recommended.
c:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\huggingface_hub\file_download.py:138: UserWarning: `huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them in C:\Users\SwapnilRChhabilwad\.cache\huggingface\hub\models--dbmdz--bert-large-cased-finetuned-conll03-english. Caching files will still work but in a degraded version that might require more space on your disk. This warning can be disabled by setting the `HF_HUB_DISABLE_SYMLINKS_WARNING` environment variable. For more details, see https://huggingface.co/docs/huggingface_hub/how-to-cache#limitations.
To support symlinks on Windows, you either need to activate Developer Mode or to run Python as an administrator. In order to activate developer mode, see this article: https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development
  warnings.warn(message)
Loading weights: 100%|â–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆâ–ˆ| 391/391 [00:00<00:00, 1488.53it/s]
[transformers] [1mBertForTokenClassification LOAD REPORT[0m from: dbmdz/bert-large-cased-finetuned-conll03-english
Key                      | Status     |  | 
-------------------------+------------+--+-
bert.pooler.dense.bias   | UNEXPECTED |  | 
bert.pooler.dense.weight | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
```

Output type: error

```text
TypeError: TokenClassificationPipeline._sanitize_parameters() got an unexpected keyword argument 'grouped_entities'
[31m---------------------------------------------------------------------------[39m
[31mTypeError[39m                                 Traceback (most recent call last)
[36mCell[39m[36m [39m[32mIn[15][39m[32m, line 3[39m
[32m      1[39m [38;5;28;01mfrom[39;00m transformers [38;5;28;01mimport[39;00m pipeline
[32m      2[39m 
[32m----> [39m[32m3[39m classifier = pipeline([33m"ner"[39m, grouped_entities=[38;5;28;01mTrue[39;00m)
[32m      4[39m classifier([33m"Karthik is working in ExecuteAutomation and living in NZ and my email is karthik@ea.com"[39m)

[36mFile [39m[32mc:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\transformers\pipelines\__init__.py:1081[39m, in [36mpipeline[39m[34m(task, model, config, tokenizer, feature_extractor, image_processor, processor, revision, use_fast, token, device, device_map, dtype, trust_remote_code, model_kwargs, pipeline_class, **kwargs)[39m
[32m   1078[39m [38;5;28;01mif[39;00m processor [38;5;129;01mis[39;00m [38;5;129;01mnot[39;00m [38;5;28;01mNone[39;00m:
[32m   1079[39m     kwargs[[33m"[39m[33mprocessor[39m[33m"[39m] = processor
[32m-> [39m[32m1081[39m [38;5;28;01mreturn[39;00m [30;43mpipeline_class[39;49m[30;43m([39;49m[30;43mmodel[39;49m[30;43m=[39;49m[30;43mmodel[39;49m[30;43m,[39;49m[30;43m [39;49m[30;43mtask[39;49m[30;43m=[39;49m[30;43mtask[39;49m[30;43m,[39;49m[30;43m [39;49m[30;43m*[39;49m[30;43m*[39;49m[30;43mkwargs[39;49m[30;43m)[39;49m

[36mFile [39m[32mc:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\transformers\pipelines\token_classification.py:137[39m, in [36mTokenClassificationPipeline.__init__[39m[34m(self, args_parser, **kwargs)[39m
[32m    136[39m [38;5;28;01mdef[39;00m[38;5;250m [39m[34m__init__[39m([38;5;28mself[39m, args_parser=TokenClassificationArgumentHandler(), **kwargs):
[32m--> [39m[32m137[39m     [30;43msuper[39;49m[30;43m([39;49m[30;43m)[39;49m[30;43m.[39;49m[30;43m__init__[39;49m[30;43m([39;49m[30;43m*[39;49m[30;43m*[39;49m[30;43mkwargs[39;49m[30;43m)[39;49m
[32m    139[39m     [38;5;28mself[39m.check_model_type(MODEL_FOR_TOKEN_CLASSIFICATION_MAPPING_NAMES)
[32m    141[39m     [38;5;28mself[39m._basic_tokenizer = BasicTokenizer(do_lower_case=[38;5;28;01mFalse[39;00m)

[36mFile [39m[32mc:\VS Code\Python Projects\deepeval\deepevaldemo2\venv1\Lib\site-packages\transformers\pipelines\base.py:916[39m, in [36mPipeline.__init__[39m[34m(self, model, tokenizer, feature_extractor, image_processor, processor, task, device, binary_output, **kwargs)[39m
[32m    914[39m [38;5;28mself[39m._batch_size = kwargs.pop([33m"[39m[33mbatch_size[39m[33m"[39m, [38;5;28;01mNone[39;00m)
[32m    915[39m [38;5;28mself[39m._num_workers = kwargs.pop([33m"[39m[33mnum_workers[39m[33m"[39m, [38;5;28;01mNone[39;00m)
[32m--> [39m[32m916[39m [38;5;28mself[39m._preprocess_params, [38;5;28mself[39m._forward_params, [38;5;28mself[39m._postprocess_params = [30;43mself[39;49m[30;43m.[39;49m[30;43m_sanitize_parameters[39;49m[30;43m([39;49m[30;43m*[39;49m[30;43m*[39;49m[30;43mkwargs[39;49m[30;43m)[39;49m
[32m    918[39m [38;5;66;03m# In processor only mode, we can get the modality processors from the processor[39;00m
[32m    919[39m [38;5;28;01mif[39;00m [38;5;28mself[39m.processor [38;5;129;01mis[39;00m [38;5;129;01mnot[39;00m [38;5;28;01mNone[39;00m [38;5;129;01mand[39;00m [38;5;28mall[39m(
[32m    920[39m     [[38;5;28mself[39m.tokenizer [38;5;129;01mis[39;00m [38;5;28;01mNone[39;00m, [38;5;28mself[39m.feature_extractor [38;5;129;01mis[39;00m [38;5;28;01mNone[39;00m, [38;5;28mself[39m.image_processor [38;5;129;01mis[39;00m [38;5;28;01mNone[39;00m]
[32m    921[39m ):

[31mTypeError[39m: TokenClassificationPipeline._sanitize_parameters() got an unexpected keyword argument 'grouped_entities'
```

