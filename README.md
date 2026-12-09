# RAG in Action

This repository is a hands-on learning path for building trustworthy Retrieval-Augmented Generation (RAG) applications with Python and LangChain. It follows the workshop **RAG in Action — Building Trustworthy LLM Apps**.

## Prerequisites

Before starting, you should have:

- basic Python knowledge: variables, functions, loops, imports, virtual environments, and reading files;
- basic awareness of LLMs and prompts;
- willingness to run and inspect the introductory HR assistant examples;
- a terminal and a code editor such as VS Code;
- Python 3.10 or newer; and
- permission to install Python packages and download local models.

The introductory HR assistant examples use [Ollama](https://ollama.com/) with the
`qwen3:8b` model. Install Ollama, then start it on the port used by the examples
and download the model:

```bash
curl -fsSL https://ollama.com/install.sh | sh
export OLLAMA_HOST=127.0.0.1:11435
ollama serve
```

Keep `ollama serve` running, open a second terminal, and run:

```bash
export OLLAMA_HOST=127.0.0.1:11435
ollama pull qwen3:8b
```

Run the Python examples from a terminal where `OLLAMA_HOST` is set. On systems
where Ollama is already managed as a service, start that service instead of
running `ollama serve`, but keep the same host and port configuration.

You do not need prior experience with vector databases, LangChain, embeddings, or machine learning. Those concepts are introduced step by step.

## Overall learning objectives

By completing this learning path, you will be able to:

1. explain RAG fundamentals, architecture, and when to use RAG instead of fine-tuning;
2. load documents and extract text from PDF, Word, and text files;
3. split content into retrieval-friendly chunks;
4. generate embeddings and store them in a vector database;
5. build a RAG pipeline with LangChain, retrievers, prompts, and an LLM;
6. improve retrieval with Top-K selection, similarity search, MMR, and metadata filtering;
7. add conversation memory and source citations;
8. build tool-calling agents that can select among trusted local and MCP tools; and
9. test and assess retrieval, tool selection, and generated answers with different questions.

## Quick start

Clone the repository, create an isolated environment, and install the project dependencies:

```bash
git clone <repository-url>
cd RAG-Agent-Training
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

With Ollama still running, the introductory agent can be started with:

```bash
export OLLAMA_HOST=127.0.0.1:11435
python hr_agent.py
```

The first embedding run may download `sentence-transformers/all-MiniLM-L6-v2`. An internet connection is required for that first download. Later runs can use the local model cache.

## Learning path

### Day 1 — RAG fundamentals and document processing

**Status:** completed

Tutorial: [DAY1_TUTORIAL.md](DAY1_TUTORIAL.md)

You will learn to:

- understand system prompts, LLM calls, and the difference between model instructions and retrieved context;
- compare no memory, in-memory conversation history, and SQLite-backed conversation history;
- explain RAG, embeddings, vector databases, and RAG versus fine-tuning;
- load text, PDF, and Word documents;
- split documents into overlapping chunks while preserving metadata;
- generate local embeddings and store them in Chroma; and
- test semantic retrieval before introducing an LLM.

The existing [chunking.py](chunking.py) script is the repository's starting chunking exercise. The Day 1 tutorial expands that idea into a complete indexing lab using the files in [documents/](documents/).

**Day 1 completion standard:** you should be able to load the sample policy files, create chunks with source metadata, store their embeddings in Chroma, and inspect the top results for a natural-language question.

### Day 2 — Chunking and building a RAG application

**Status:** completed

Compare character-, heading-, and token-based chunking before adding
retrievers, prompt templates, an LLM, and a simple RAG question-answering chain.

Tutorial: [DAY2_TUTORIAL.md](DAY2_TUTORIAL.md)

The Day 2 chunking examples are [chunking.py](chunking.py),
[chunking_headers.py](chunking_headers.py), and
[chunking_token.py](chunking_token.py). The vector database example is
[chunking_vector_db.py](chunking_vector_db.py). The integrated application is
[agent.py](agent.py), with retrieval in [rag.py](rag.py).

### Day 3 — Tool-calling agents and multi-source RAG

**Status:** in progress

Tutorial: [DAY3_TUTORIAL.md](DAY3_TUTORIAL.md)

You will learn how an agent chooses between a leave-policy retriever and a
travel-expense PDF retriever, how tool calls are represented in LangChain
messages, how retrieved context returns to the model, and why unsupported
questions should not trigger an HR-policy tool.

The Day 3 applications are [agent_tools.py](agent_tools.py), which combines
two HR RAG tools, and [agent_mcp.py](agent_mcp.py), which adds a weather tool
served by [mcp_server.py](mcp_server.py) over MCP. For a direct MCP query
without an LLM, use [query_mcp.py](query_mcp.py).

## Repository layout

```text
.
├── documents/             # Sample HR policy files used by the lessons
├── DAY1_TUTORIAL.md       # Completed Day 1 lesson and indexing lab
├── DAY2_TUTORIAL.md       # Day 2 chunking lesson
├── DAY3_TUTORIAL.md       # Day 3 tool-calling agent lesson
├── chunking.py            # Introductory text chunking exercise
├── chunking_headers.py    # Chunk documents by Markdown-style headers
├── chunking_token.py      # Chunk documents by token count
├── chunking_vector.py     # Generate local embeddings for chunks
├── chunking_vector_db.py  # Store chunks and embeddings in Chroma
├── chunking_incremental.py # Hash-based incremental chunk indexing
├── agent.py               # Day 2 single-tool HR assistant
├── agent_tools.py         # Day 3 multi-tool HR assistant
├── agent_mcp.py           # Day 3 HR plus MCP weather assistant
├── mcp_server.py          # MCP weather server used by agent_mcp.py
├── query_mcp.py           # Direct MCP weather-tool query
├── rag.py                 # Leave-policy chunking and retrieval
├── hr_agent.py            # Early LLM-only HR assistant example
├── hr_agent_memory.py     # Early conversation-memory example
└── hr_agent_db_memory.py  # Early SQLite-backed conversation example
```

Generated vector stores, model caches, virtual environments, and secrets should remain local and should not be committed to the repository.

## How to use this learning path

Read each lesson in order, run the code yourself, and inspect the output rather than copying it without testing. For every retrieval change, test several questions and check whether the returned source chunks actually support the expected answer.

## RAG stages covered in this course

RAG is a pattern that retrieves relevant information from an external knowledge source and supplies it to an LLM at question time. The model then generates an answer using that retrieved context instead of relying only on its training data or conversation history.

The complete flow is:

### General RAG lifecycle

This is the framework that applies to any RAG application, regardless of the document type, embedding model, vector database, or LLM:

```mermaid
flowchart TB
    S[Knowledge sources] --> I[Load and clean]
    I --> C[Create chunks]
    C --> E[Create embeddings]
    E --> R[Retrieve context]
    R --> A[Build prompt]
    A --> G[Generate answer]
    G --> T[Evaluate and improve]
    T -. improve .-> I
```

The first four stages prepare the searchable knowledge base. The last four stages happen when a user asks a question, followed by evaluation and improvement. The feedback arrow is important: a RAG system is improved by measuring failures and then adjusting the source data, chunking, indexing, retrieval, prompts, or model.

### RAG application flow for this project

```mermaid
flowchart TB
    D[Policy files] --> L[Load text]
    L --> C[Create chunks]
    C --> E[Create embeddings]
    E --> V[Vector database]
    Q[Employee question] --> R[Retrieve similar chunks]
    V --> R
    R --> X[Retrieved context]
    X --> P[Build prompt]
    Q --> P
    P --> M[LLM]
    M --> O[Answer and sources]
```

Read the diagram from left to right inside each lane:

- **Build lane:** documents are loaded, chunked, embedded, and stored before a question is asked.
- **Answer lane:** the question searches the vector database, the retrieved context is added to the prompt, and the LLM produces the answer.

The LLM does not search the documents directly. The retriever selects the context first; the LLM then generates an answer from the question, instructions, and selected context.

The course covers the lifecycle in three stages of learning:

1. **Prepare and index:** load documents, extract text, chunk content, generate embeddings, and store vectors.
2. **Retrieve and generate:** search for relevant chunks, build a context-aware prompt, and generate an answer with an LLM.
3. **Improve and deploy:** tune retrieval, add MMR and metadata filtering, preserve useful conversation memory, cite sources, evaluate answers, and expose the pipeline through FastAPI.

## Detailed three-day course map

| Stage | Main topics | Status |
| --- | --- | --- |
| Day 1 | LLMs and system prompts; conversation memory; RAG definition and architecture; document loading; text extraction; chunking; embeddings; vector storage; retrieval inspection | Completed |
| Day 2 | Character, heading, and token chunking; LangChain document objects; retrievers; Top-K; prompt templates; context augmentation; LLM generation; simple RAG chain; query testing | Completed |
| Day 3 | Tool-calling agents; multi-source RAG; leave and PDF policy tools; MCP weather server; tool-call messages; unsupported-question routing; retrieval tracing | In progress |

### Day 1 outcome

Build a local searchable index from the sample HR policies and understand why clean preparation and indexing are prerequisites for good retrieval.

### Day 2 outcome

Compare chunking strategies, then build a command-line RAG assistant that retrieves policy chunks and uses them as context when generating answers.

### Day 3 target outcome

Build and verify a multi-tool HR assistant that selects the appropriate policy retriever,
returns retrieved context to the model, and makes the tool-call and final-answer
stages visible for debugging.

## Notes

This is a learning project. The sample HR assistant must not be treated as an authoritative source for real employment decisions. A production RAG application needs access controls, document versioning, evaluation, observability, and careful handling of confidential data.
