# RAG in Action — Day 2

## Chunking strategies and the retrieval pipeline

Day 1 prepared documents and introduced embeddings and vector stores. Day 2
starts with a smaller but important question: how should a document be divided
before it is embedded and retrieved?

You will compare three approaches in this repository:

1. character-based chunks with `RecursiveCharacterTextSplitter`;
2. heading-aware chunks with `MarkdownHeaderTextSplitter`; and
3. token-based chunks with `TokenTextSplitter`.

The chunking scripts are deliberately small. Run them, inspect their output, and
change one setting at a time before moving on to retrieval and generation.

```text
document → chunks → embeddings → vector store → retriever → prompt → LLM answer
```

## 1. Prerequisites

From the repository root, activate the virtual environment created in Day 1 and
install the shared dependencies:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\\Scripts\\activate` instead.

The examples read the text files in `documents/`. No Ollama model is needed for
the first chunking exercises. Ollama is required later when Day 2 adds answer
generation; use the configured `OLLAMA_HOST` and `qwen3:8b` model from the
README.

The embedding model shown in the Day 2 screenshot is a Python
`sentence-transformers` model. Do not try to install it with `ollama pull`:

```python
from sentence_transformers import SentenceTransformer

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
```

`all-MiniLM-L6-v2` is downloaded from Hugging Face when Python first loads it
and produces 384-dimensional embeddings. `ollama pull` is only for Ollama model
names, such as the `qwen3:8b` language model used to generate answers.

## 2. Why chunk documents?

Embedding an entire long document as one vector makes it difficult to retrieve a
small, precise passage. Very small fragments can lose the context needed to
understand a policy. Chunking is the compromise between retrieval precision and
enough surrounding context.

Important decisions include:

- **chunk size:** how much text is placed in one chunk;
- **chunk overlap:** how much neighboring context is repeated;
- **boundaries:** whether a chunk ends at a character, sentence, paragraph, or
  heading boundary; and
- **metadata:** the source and section information retained for citations and
  filtering.

There is no universally correct chunk size. The best choice depends on the
document structure, embedding model, retriever, and questions users ask.

## 3. Character-based chunking

Run the introductory example:

```bash
python chunking.py
```

Open [chunking.py](chunking.py). It reads every `.txt` file in `documents/` and
uses a `RecursiveCharacterTextSplitter` with a 300-character target and a
50-character overlap. It prints each chunk and its length.

The script currently uses `separators=[""]`, which makes the exercise split at
the character level. That is useful for seeing the mechanics, but it can break
words and sentences. A more natural experiment is:

```python
separators=["\n\n", "\n", " ", ""]
```

Compare the output before and after this change. Ask whether words and sentences
remain intact, whether each chunk contains enough policy context, and whether
the overlap repeats useful context or mostly duplicates noise.

## 4. Heading-aware chunking

Run:

```bash
python chunking_headers.py
```

The source files use numbered section titles rather than Markdown headings. The
script converts lines such as `1. Annual Leave` into `# 1. Annual Leave` with a
regular expression. `MarkdownHeaderTextSplitter` can then use those headings as
boundaries and returns LangChain `Document` objects.

Unlike the first script, each result has a `page_content` field and metadata. The
example prints the content length with `len(chunk.page_content)`. Heading-aware
splitting is useful when section names carry meaning and makes results easier to
explain. A very long section may still need a second pass with a character or
token splitter.

The conversion is a convenience for these sample files. In production, preserve
the original document structure where possible and avoid inventing headings that
are not supported by the source.

## 5. Token-based chunking

Run:

```bash
python chunking_token.py
```

This example uses 100-token chunks with 20 tokens of overlap and the
`cl100k_base` tokenizer. It prints the token count for each result rather than
the number of Python characters.

Tokens are the units consumed by language models, so token-based limits are
useful when the final prompt must fit within a model's context window. A token is
not the same as a word or character: punctuation, whitespace, and parts of words
can each affect the count. The tokenizer is provided by `tiktoken`.

## 6. Compare the strategies

Run all three scripts and inspect a few chunks from the same source file:

| Strategy | Boundary awareness | Output type | Useful when |
| --- | --- | --- | --- |
| Character | Low, depending on separators | Strings | Fast experiments and unstructured text |
| Heading | High for structured documents | LangChain documents | Policies, manuals, and sectioned notes |
| Token | Model-context aware | Strings | Prompt and context-window budgeting |

For each strategy, ask:

1. Does the chunk stand on its own without the previous chunk?
2. Does it contain one coherent topic?
3. Can you identify the source section later?
4. Would a user question likely match it semantically?

These checks are more useful than choosing a strategy by chunk count alone.

## 7. Chunking and retrieval

Chunking is part of indexing, not a replacement for retrieval. A typical flow
for the HR policies is:

```text
load documents
    ↓
split into chunks and preserve source metadata
    ↓
embed each chunk
    ↓
store text, vectors, and metadata
    ↓
embed the employee question
    ↓
retrieve the most similar chunks
```

The retriever should return the original readable chunk, not only its vector. The
future prompt will contain the retrieved text and the employee's question.
Metadata such as filename and section lets the application show sources and
debug poor retrieval.

If a question is answered incorrectly, inspect the retrieved chunks before
changing the LLM prompt. The problem may be a missing document, poor boundary,
overly small chunk, insufficient overlap, or unsuitable retrieval setting.

## 8. Store embeddings in Chroma

The next example connects chunking and embeddings to a persistent vector
database. Run:

```bash
python chunking_vector_db.py
```

Open [chunking_vector_db.py](chunking_vector_db.py). For every text document it:

1. creates 300-character chunks with 50-character overlap;
2. generates 384-dimensional `all-MiniLM-L6-v2` embeddings;
3. stores the chunk text, embedding, and source metadata in Chroma; and
4. prints each chunk and its embedding for inspection.

The database is persisted locally in `chroma_hr_db/`. It is intentionally a
generated artifact and should not be committed. The collection stores readable
documents alongside vectors so later retrieval can return context for the LLM.
The metadata records the source filename and chunk number, which will support
source display and debugging in the next part of Day 2.

The script uses deterministic IDs such as `leave_policy.txt_chunk_1`. If you run
it again against an existing collection, Chroma may reject IDs that already
exist. For a clean experiment, remove the local `chroma_hr_db/` directory and
run the script again, or change the collection/ID strategy when building an
update pipeline.

After indexing, the data flow is:

```text
policy files → chunks → SentenceTransformer → Chroma collection
                                               ↓
                                      future similarity search
```

## 9. Exercises

Try these changes one at a time:

1. Change the character splitter to `chunk_size=200` and
   `chunk_overlap=40`.
2. Restore recursive separators and compare them with `separators=[""]`.
3. Add another heading level to `headers_to_split_on` and inspect the metadata.
4. Change token chunks to 150 tokens with 30-token overlap.
5. Print the number of chunks generated per source file.

For every experiment, record what improved and what became worse. A larger chunk
can improve context while reducing retrieval precision; a smaller chunk can
improve precision while losing a qualification stated nearby.

## 10. Day 2 checkpoint

You are ready for the next Day 2 section when you can:

- explain the difference between characters, tokens, and LangChain documents;
- describe why overlap is used;
- select a strategy for a structured policy document;
- preserve source and section information for later citations; and
- inspect retrieved text before blaming the language model.

The next section of Day 2 will build a retriever, place retrieved chunks in a
prompt template, and use Ollama to generate a grounded answer.
