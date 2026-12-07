# RAG in Action

This repository is a hands-on learning path for building trustworthy Retrieval-Augmented Generation (RAG) applications with Python and LangChain. It follows the workshop **RAG in Action — Building Trustworthy LLM Apps**.

## Prerequisites

Before starting, you should have:

- basic Python knowledge: variables, functions, loops, imports, virtual environments, and reading files;
- basic awareness of LLMs and prompts;
- willingness to run and inspect the introductory HR assistant examples;
- a terminal and a code editor such as VS Code;
- Python 3.10 or newer; and
- permission to install Python packages and download a local embedding model.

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
8. expose the application through a FastAPI REST API; and
9. test and assess the application with different questions.

## Quick start

Clone the repository, create an isolated environment, and install the Day 1 dependencies:

```bash
git clone <repository-url>
cd RAG-Agent-Training
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install langchain-community langchain-text-splitters \
    langchain-huggingface langchain-chroma chromadb pypdf python-docx \
    sentence-transformers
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

### Day 2 — Building a RAG application

Planned: retrievers, prompt templates, an LLM, and a simple RAG question-answering chain.

### Day 3 — Advanced RAG and deployment

Planned: Top-K tuning, similarity search versus MMR, metadata filtering, conversation memory, source citations, FastAPI, and API testing.

## Repository layout

```text
.
├── documents/             # Sample HR policy files used by the lessons
├── DAY1_TUTORIAL.md       # Completed Day 1 lesson and indexing lab
├── chunking.py            # Introductory text chunking exercise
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

```mermaid
flowchart LR
    A[HR policy documents<br/>TXT, PDF, DOCX] --> B[Load and extract text]
    B --> C[Split into chunks]
    C --> D[Create embeddings]
    D --> E[(Vector database<br/>chunks + vectors + metadata)]

    U[Employee question] --> Q[Embed question]
    Q --> R[Retriever<br/>similarity / MMR / filters]
    E --> R
    R --> X[Relevant document chunks]
    X --> P[Prompt template<br/>question + context + rules]
    U --> P
    P --> L[LLM]
    L --> O[Answer with source citations]
    O --> V[Evaluate groundedness<br/>and relevance]

    classDef data fill:#e8f1ff,stroke:#356ae6,color:#111;
    classDef process fill:#eaf7ea,stroke:#2e8b57,color:#111;
    classDef result fill:#fff4d6,stroke:#c58a00,color:#111;
    class A,E,U,X data;
    class B,C,D,Q,R,P,L,V process;
    class O result;
```

The diagram has two paths that meet at retrieval:

- **Indexing path:** documents are loaded, chunked, embedded, and stored before a question is asked.
- **Question path:** the employee's question is embedded, matched against the vector database, and combined with the retrieved chunks in the LLM prompt.

The LLM does not search the documents directly. The retriever selects the context first; the LLM then generates an answer from the question, instructions, and selected context.

The course covers the lifecycle in three stages of learning:

1. **Prepare and index:** load documents, extract text, chunk content, generate embeddings, and store vectors.
2. **Retrieve and generate:** search for relevant chunks, build a context-aware prompt, and generate an answer with an LLM.
3. **Improve and deploy:** tune retrieval, add MMR and metadata filtering, preserve useful conversation memory, cite sources, evaluate answers, and expose the pipeline through FastAPI.

## Detailed three-day course map

| Stage | Main topics | Status |
| --- | --- | --- |
| Day 1 | LLMs and system prompts; conversation memory; RAG definition and architecture; document loading; text extraction; chunking; embeddings; vector storage; retrieval inspection | Completed |
| Day 2 | LangChain document objects; retrievers; Top-K; prompt templates; context augmentation; LLM generation; simple RAG chain; query testing | Planned |
| Day 3 | Similarity search versus MMR; metadata filtering; conversation memory; source citations; evaluation; FastAPI REST API; Postman; end-to-end project | Planned |

### Day 1 outcome

Build a local searchable index from the sample HR policies and understand why clean preparation and indexing are prerequisites for good retrieval.

### Day 2 outcome

Build a command-line RAG assistant that retrieves policy chunks and uses them as context when generating answers.

### Day 3 outcome

Improve the assistant's retrieval and trustworthiness, add citations and evaluation, and deploy the complete pipeline as a REST API.

## Notes

This is a learning project. The sample HR assistant must not be treated as an authoritative source for real employment decisions. A production RAG application needs access controls, document versioning, evaluation, observability, and careful handling of confidential data.
