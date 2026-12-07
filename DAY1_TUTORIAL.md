# RAG in Action — Day 1

## RAG fundamentals and document processing

This tutorial is for someone who knows basic Python and has a basic awareness of large language models (LLMs). Day 1 starts with the three small HR assistant examples in this repository so that you understand system prompts, LLM calls, and conversation history before working with documents. By the end, you will understand the RAG architecture and will have loaded documents, split them into chunks, generated embeddings, and stored those embeddings in a local vector database.

The examples use the HR policy documents in this repository.

## 1. First understand LLMs and system prompts

Before adding retrieval, start with the repository's three assistant examples. They show the problem that RAG will eventually solve: an LLM can follow instructions and remember a conversation, but it does not automatically have access to your organization's documents.

### 1.1 A system prompt and one LLM call

Open [`hr_agent.py`](hr_agent.py). It creates a `ChatOllama` LLM and sends it a prompt containing:

- a **system prompt**, which defines the assistant's role, behavior, and boundaries; and
- the employee's **question**, which is the current user input.

The important call is:

```python
response = llm.invoke(prompt)
```

The system prompt tells the model that it is an HR assistant and that it must not invent policies. However, this example explicitly says that the assistant has no access to company documents. It can answer general questions, but it cannot reliably answer questions about the actual HR policies in `documents/`.

Before running the examples, install Ollama and download the model used by the
code. In one terminal, start Ollama on the configured port:

```bash
curl -fsSL https://ollama.com/install.sh | sh
export OLLAMA_HOST=127.0.0.1:11435
ollama serve
```

Keep that terminal running. In a second terminal, pull the model:

```bash
export OLLAMA_HOST=127.0.0.1:11435
ollama pull qwen3:8b
```

Then, from the repository root, run the example:

```bash
export OLLAMA_HOST=127.0.0.1:11435
python hr_agent.py
```

Try a general question and a question about one of the repository's policies. Observe that the model has no grounded policy context yet. Type `exit` to stop.

### 1.2 Add conversation memory in Python

Open [`hr_agent_memory.py`](hr_agent_memory.py). It keeps previous messages in the `conversation_memory` list and sends them again with every new question:

```text
system prompt + previous messages + new employee question → LLM
```

This allows follow-up questions such as “Can you explain that?” because the earlier exchange is included in the next request. This is **conversation memory**, not document retrieval. The list disappears when the program stops.

### 1.3 Persist conversation memory in SQLite

Open [`hr_agent_db_memory.py`](hr_agent_db_memory.py). It stores the conversation in the SQLite database `hr_database` (relative to the directory where the script is run) and reloads the messages for each question. This means the conversation can survive a program restart.

The three examples demonstrate the progression:

| Example | What it teaches | Limitation |
| --- | --- | --- |
| [`hr_agent.py`](hr_agent.py) | System prompt, user question, and one LLM call | No memory and no document knowledge |
| [`hr_agent_memory.py`](hr_agent_memory.py) | Conversation history in a Python list | Memory is lost when the process stops |
| [`hr_agent_db_memory.py`](hr_agent_db_memory.py) | Persistent history using SQLite | Conversation history is not the same as policy retrieval |

### 1.4 What a system prompt can and cannot do

A system prompt can define behavior, response style, and instructions such as “say that the information is unavailable when you do not know.” It cannot insert the contents of a policy document into the model. To answer from private or changing documents, the application must load and retrieve relevant content. That is where RAG begins.

After trying the examples, continue with the RAG architecture below.

## 2. What are we building?

An LLM is good at generating language, but it does not automatically know your private or newly updated documents. Retrieval-Augmented Generation (RAG) gives the LLM relevant information at question time:

```text
documents → text extraction → chunks → embeddings → vector database
                                                       ↓
user question → question embedding → similarity search → relevant chunks
                                                               ↓
                                             context + question → LLM answer
```

### General RAG stages

Before looking at our HR example, learn the general stages that appear in most RAG systems:

```mermaid
flowchart LR
    S[1. Knowledge sources] --> I[2. Ingest and clean]
    I --> C[3. Chunk content]
    C --> E[4. Embed and index]
    E --> R[5. Retrieve relevant context]
    R --> A[6. Augment the prompt]
    A --> G[7. Generate an answer]
    G --> T[8. Evaluate and improve]
    T -. improve sources,<br/>chunks, or retrieval .-> I

    classDef source fill:#e8f1ff,stroke:#356ae6,color:#111;
    classDef process fill:#eaf7ea,stroke:#2e8b57,color:#111;
    classDef result fill:#fff4d6,stroke:#c58a00,color:#111;
    class S source;
    class I,C,E,R,A process;
    class G,T result;
```

The first four stages prepare a searchable knowledge base. The next three use that knowledge to answer a question. The final stage evaluates the result and feeds improvements back into the pipeline.

1. **Knowledge sources:** trusted PDFs, Word files, web pages, databases, or other source material.
2. **Ingest and clean:** load the sources, extract text, remove unusable content, and preserve metadata.
3. **Chunk content:** divide long text into meaningful, searchable sections.
4. **Embed and index:** convert chunks into vectors and store them with their original text and metadata.
5. **Retrieve relevant context:** search the index using the user's question.
6. **Augment the prompt:** combine the question, retrieved context, and application instructions.
7. **Generate an answer:** ask the LLM to answer using the supplied context.
8. **Evaluate and improve:** check relevance, groundedness, completeness, citations, latency, and cost.

### RAG application flow for this project

Here is the pictorial view of the HR policy RAG application we are building:

```mermaid
flowchart TB
    subgraph BUILD["1. Build the knowledge base - once per document update"]
        direction LR
        DOCS[1. Policy files<br/>TXT / PDF / DOCX] --> LOAD[2. Load text]
        LOAD --> SPLIT[3. Split into chunks]
        SPLIT --> EMBED[4. Create embeddings]
        EMBED --> STORE[(5. Chroma vector store)]
    end

    subgraph ASK["2. Answer a question - for every employee question"]
        direction LR
        QUESTION[6. Employee question] --> SEARCH[7. Find similar chunks]
        SEARCH --> CONTEXT[8. Retrieved context]
        CONTEXT --> PROMPT[9. Build prompt]
        QUESTION --> PROMPT
        PROMPT --> MODEL[10. LLM]
        MODEL --> OUT[11. Answer + sources]
    end

    STORE --> SEARCH

    classDef source fill:#e8f1ff,stroke:#356ae6,color:#111;
    classDef step fill:#eaf7ea,stroke:#2e8b57,color:#111;
    classDef output fill:#fff4d6,stroke:#c58a00,color:#111;
    class DOCS,QUESTION,CONTEXT source;
    class LOAD,SPLIT,EMBED,STORE,SEARCH,PROMPT,MODEL step;
    class OUT output;
```

Read from left to right inside each lane. The top lane runs when documents are added or updated. The bottom lane runs for every employee question. Day 1 builds the top lane and tests retrieval; Day 2 completes the prompt and LLM flow; Day 3 improves retrieval, adds citations and evaluation, and exposes the flow through FastAPI.

RAG has two stages:

1. **Indexing:** prepare documents and store searchable representations.
2. **Retrieval and generation:** find relevant chunks and give them to the LLM as context.

Day 1 focuses on the indexing stage. Generation is covered in the next lesson.

### The complete RAG lifecycle

The workshop divides the RAG lifecycle into these connected stages:

1. **Prepare:** collect trusted source documents and extract readable text.
2. **Index:** split text into chunks, create an embedding for each chunk, and store the chunks, vectors, and metadata.
3. **Retrieve:** embed a user's question and search the vector store for the most relevant chunks.
4. **Augment:** place the retrieved chunks into a prompt together with the user's question and instructions for the LLM.
5. **Generate and evaluate:** let the LLM answer from the supplied context, cite the sources where possible, and test whether the answer is supported.

The first three-day learning path follows this lifecycle:

| Day | Focus | Lifecycle stages | Expected result |
| --- | --- | --- | --- |
| Day 1 | Foundations and document processing | Prepare and Index | A searchable local vector store built from policy documents |
| Day 2 | Building a RAG application | Retrieve, Augment, and Generate | A question-answering application that uses retrieved context |
| Day 3 | Advanced RAG and deployment | Evaluate and improve every stage | A more reliable, source-aware REST application |

This order is deliberate. A model cannot retrieve useful context from documents that were loaded incorrectly or split poorly, and an LLM cannot produce a grounded answer if retrieval returns irrelevant chunks.

## 3. RAG, LLMs, and fine-tuning

An LLM is a model trained to predict and generate text. It can answer general questions, summarize, classify, and follow instructions. Its knowledge may be incomplete, stale, or unrelated to your organization's private data.

RAG retrieves facts from a source collection and includes them in the prompt sent to the LLM. This makes the answer more grounded and lets you update the source documents without retraining the model.

Fine-tuning changes model behavior or teaches a model a pattern, style, or specialized task. It is usually not the first choice for frequently changing factual documents.

| Need | Usually consider |
| --- | --- |
| Current facts from private documents | RAG |
| Consistent style, format, or task behavior | Fine-tuning |
| Both current facts and specialized behavior | RAG plus fine-tuning may be appropriate |

RAG does not guarantee truth. Retrieval quality, chunking, source quality, and the model's use of context all need to be evaluated.

## 4. Embeddings and vector databases

An **embedding** is a list of numbers representing the meaning of text. Texts with similar meanings tend to have embeddings that are close together according to a distance measure such as cosine similarity.

A **vector database** stores embeddings and the original text (plus metadata). At question time it compares the question embedding with stored document embeddings and returns the closest matches.

For example, the question `How many days of annual leave do employees receive?` should retrieve a chunk about annual leave even when the chunk does not use exactly the same words.

Important distinction:

- The vector is used for semantic search.
- The original chunk is what the future LLM needs as readable context.
- Metadata such as filename, page number, and section helps trace and filter results.

## 5. Set up the Day 1 lab

From the repository root, create a virtual environment and install the packages:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install langchain-community langchain-text-splitters \
    langchain-huggingface langchain-chroma chromadb pypdf python-docx \
    sentence-transformers
```

The existing `documents/` directory contains text files. You can add `.pdf` and `.docx` files later to exercise the other loaders.

## 6. Load text, PDF, and Word documents

Different file types need different loaders because the text is stored differently. The following example loads all three supported types and keeps the filename in metadata.

```python
# day1_load_and_index.py
from pathlib import Path

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
)

DOCUMENT_FOLDER = Path(__file__).parent / "documents"

loaders = [
    DirectoryLoader(
        str(DOCUMENT_FOLDER),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    ),
    DirectoryLoader(
        str(DOCUMENT_FOLDER),
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    ),
    DirectoryLoader(
        str(DOCUMENT_FOLDER),
        glob="**/*.docx",
        loader_cls=UnstructuredWordDocumentLoader,
        show_progress=True,
    ),
]

documents = []
for loader in loaders:
    documents.extend(loader.load())

print(f"Loaded {len(documents)} document pages/files")
for document in documents[:3]:
    print(document.metadata)
    print(document.page_content[:120].replace("\n", " "))
```

For a scanned PDF, a normal PDF loader may return little or no text. That requires an OCR step, which is outside this Day 1 lab.

## 7. Split documents into useful chunks

LLM context windows are limited, and retrieving an entire long document is noisy. A text splitter creates smaller overlapping pieces. The overlap helps preserve meaning when a sentence or paragraph crosses a chunk boundary.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=75,
    separators=["\n\n", "\n", ". ", " ", ""],
)

chunks = splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks")

for number, chunk in enumerate(chunks[:3], start=1):
    print(f"Chunk {number}: {len(chunk.page_content)} characters")
    print(chunk.page_content[:200])
    print(chunk.metadata)
```

There is no universal best chunk size. Start with a size that keeps one policy section together, then measure retrieval quality. The repository's [`chunking.py`](chunking.py) is the first simple version of this exercise; this lesson extends it to multiple file types and preserves metadata.

## 8. Generate embeddings and store them in Chroma

This example uses a local Hugging Face embedding model, so the lab does not require an API key. The first run may download the model.

```python
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="hr-policies-day1",
    persist_directory=".chroma/day1",
)

print("Stored the chunks in .chroma/day1")
```

At this point the Day 1 indexing pipeline is complete:

```text
files → loaders → Document objects → chunks → embeddings → Chroma
```

The `persist_directory` makes the local collection reusable between runs. Do not commit `.chroma/` or downloaded model caches to Git.

## 9. Test retrieval before adding an LLM

Retrieval should be tested independently from answer generation. This makes it clear whether a poor answer came from missing context or from the LLM.

```python
question = "What is the process for requesting annual leave?"
results = vector_store.similarity_search_with_score(question, k=3)

for rank, (document, score) in enumerate(results, start=1):
    print(f"\nResult {rank} | distance={score:.4f}")
    print(f"Source: {document.metadata.get('source')}")
    print(document.page_content)
```

Ask at least three questions and inspect the returned chunks. A useful result should contain the answer or the policy section needed to answer it. If it does not, check the source documents, chunk size, embedding model, and question wording before changing the LLM.

## 10. Day 1 checklist

- [ ] Explain what an LLM does and why RAG is useful.
- [ ] Explain when RAG is a better fit than fine-tuning.
- [ ] Draw the indexing and retrieval parts of the RAG architecture.
- [ ] Explain embeddings in plain language.
- [ ] Load `.txt`, `.pdf`, and `.docx` files.
- [ ] Split loaded documents into overlapping chunks.
- [ ] Preserve source metadata.
- [ ] Generate embeddings with a local embedding model.
- [ ] Store chunks and embeddings in a local vector database.
- [ ] Run similarity search and inspect the retrieved sources.

## 11. Reflection questions

1. What information would be lost if the chunk overlap were zero?
2. Why should the source filename be stored as metadata?
3. What could cause a relevant policy not to be retrieved?
4. Why is retrieval testing useful before connecting an LLM?
5. Would changing a policy require fine-tuning the model in this design?

## Three-day completion map

### Day 1 — Foundations and document processing

Day 1 answers: **What is RAG, and how do documents become searchable?**

- Understand LLMs, system prompts, and conversation memory using the three HR assistant examples.
- Define RAG and compare it with fine-tuning.
- Understand the RAG architecture and lifecycle.
- Load text, PDF, and Word files.
- Extract text and preserve source metadata.
- Split documents into overlapping chunks.
- Generate embeddings and store them in Chroma.
- Test similarity search without involving an LLM.

**Day 1 deliverable:** a local, searchable document index.

### Day 2 — Build a basic RAG application

Day 2 answers: **How does an application retrieve context and use it to answer a question?**

- Reuse the Day 1 vector store.
- Create a retriever that returns the relevant chunks for a question.
- Learn how `k` controls the number of retrieved results.
- Create a prompt template containing the question and retrieved context.
- Connect the prompt to a local or hosted LLM.
- Build a simple retrieval chain with LangChain.
- Test factual, ambiguous, and out-of-scope questions.
- Compare an answer with context against an answer without context.

**Day 2 deliverable:** a working command-line RAG assistant that answers from the policy documents.

### Day 3 — Improve, evaluate, and deploy RAG

Day 3 answers: **How do we make RAG more reliable and expose it as an application?**

- Tune Top-K retrieval and inspect the precision of returned chunks.
- Compare similarity search with Maximum Marginal Relevance (MMR) to reduce repetitive results.
- Filter results using metadata such as filename, document type, section, or date.
- Add conversation memory without allowing unrelated history to pollute retrieval.
- Add source citations so users can inspect supporting documents.
- Evaluate answers for relevance, groundedness, completeness, and refusal when context is missing.
- Wrap document processing, retrieval, and generation in a FastAPI REST API.
- Test the API using Postman or equivalent HTTP tools.
- Combine the pieces into an end-to-end application.

**Day 3 deliverable:** an evaluated, source-aware RAG API with a documented test set.

## Next lesson

Day 2 will use this persisted vector store to build a complete RAG chain with a retriever, prompt template, LLM, and source-aware answer.
