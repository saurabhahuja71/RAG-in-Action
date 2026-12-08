from pathlib import Path

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


DOCUMENT_FOLDER = Path(__file__).parent / "documents"

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    separators=[""],
    length_function=len,
)

# all-MiniLM-L6-v2 produces 384-dimensional local embeddings.
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

all_document_chunks = {}
all_document_embeddings = {}

for file_path in DOCUMENT_FOLDER.glob("*.txt"):
    print("Document:", file_path.name)

    document_text = file_path.read_text(encoding="utf-8")
    chunks = splitter.split_text(document_text)
    embeddings = embedding_model.encode(chunks)

    all_document_chunks[file_path.name] = chunks
    all_document_embeddings[file_path.name] = embeddings

    print(f"chunks: {len(chunks)}")
    print(f"embedding dimensions: {len(embeddings[0]) if len(embeddings) else 0}")

    for index, chunk in enumerate(chunks):
        print("-" * 60)
        print(f"chunk number: {index + 1}")
        print("-" * 60)
        print(chunk)
        print("chunk length:", len(chunk))
