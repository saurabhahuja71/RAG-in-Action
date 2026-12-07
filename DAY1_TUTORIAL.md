# RAG in Action — Day 1

## RAG fundamentals and document processing

This tutorial is for someone who knows basic Python and has a basic awareness of large language models (LLMs). By the end, you will understand the RAG architecture and will have loaded documents, split them into chunks, generated embeddings, and stored those embeddings in a local vector database.

The examples use the HR policy documents in this repository.

## 1. What are we building?

An LLM is good at generating language, but it does not automatically know your private or newly updated documents. Retrieval-Augmented Generation (RAG) gives the LLM relevant information at question time:

```text
documents → text extraction → chunks → embeddings → vector database
                                                       ↓
user question → question embedding → similarity search → relevant chunks
                                                               ↓
                                             context + question → LLM answer
```

RAG has two stages:

1. **Indexing:** prepare documents and store searchable representations.
2. **Retrieval and generation:** find relevant chunks and give them to the LLM as context.

Day 1 focuses on the indexing stage. Generation is covered in the next lesson.

## 2. RAG, LLMs, and fine-tuning

An LLM is a model trained to predict and generate text. It can answer general questions, summarize, classify, and follow instructions. Its knowledge may be incomplete, stale, or unrelated to your organization's private data.

RAG retrieves facts from a source collection and includes them in the prompt sent to the LLM. This makes the answer more grounded and lets you update the source documents without retraining the model.

Fine-tuning changes model behavior or teaches a model a pattern, style, or specialized task. It is usually not the first choice for frequently changing factual documents.

| Need | Usually consider |
| --- | --- |
| Current facts from private documents | RAG |
| Consistent style, format, or task behavior | Fine-tuning |
| Both current facts and specialized behavior | RAG plus fine-tuning may be appropriate |

RAG does not guarantee truth. Retrieval quality, chunking, source quality, and the model's use of context all need to be evaluated.

## 3. Embeddings and vector databases

An **embedding** is a list of numbers representing the meaning of text. Texts with similar meanings tend to have embeddings that are close together according to a distance measure such as cosine similarity.

A **vector database** stores embeddings and the original text (plus metadata). At question time it compares the question embedding with stored document embeddings and returns the closest matches.

For example, the question `How many days of annual leave do employees receive?` should retrieve a chunk about annual leave even when the chunk does not use exactly the same words.

Important distinction:

- The vector is used for semantic search.
- The original chunk is what the future LLM needs as readable context.
- Metadata such as filename, page number, and section helps trace and filter results.

## 4. Set up the Day 1 lab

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

## 5. Load text, PDF, and Word documents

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

## 6. Split documents into useful chunks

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

## 7. Generate embeddings and store them in Chroma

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

## 8. Test retrieval before adding an LLM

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

## 9. Day 1 checklist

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

## 10. Reflection questions

1. What information would be lost if the chunk overlap were zero?
2. Why should the source filename be stored as metadata?
3. What could cause a relevant policy not to be retrieved?
4. Why is retrieval testing useful before connecting an LLM?
5. Would changing a policy require fine-tuning the model in this design?

## Next lesson

Day 2 will use this persisted vector store to build a complete RAG chain with a retriever, prompt template, LLM, and source-aware answer.
