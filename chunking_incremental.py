from hashlib import sha256
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).parent
DOCUMENT_FOLDER = BASE_DIR / "documents"
DB_PATH = BASE_DIR / "chroma_incremental_db"

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    separators=[""],
    length_function=len,
)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path=str(DB_PATH))
collection = chroma_client.get_or_create_collection(
    name="hr_incremental_documents"
)


def chunk_hash(chunk: str) -> str:
    """Return a stable SHA-256 hash for a chunk's text."""
    return sha256(chunk.encode("utf-8")).hexdigest()


for file_path in DOCUMENT_FOLDER.glob("*.txt"):
    print("Document:", file_path.name)

    old = collection.get(
        where={"source": file_path.name},
        include=["metadatas"],
    )
    old_by_index = {
        metadata["chunk_index"]: (chunk_id, metadata["chunk_hash"])
        for chunk_id, metadata in zip(old["ids"], old["metadatas"])
    }

    text = file_path.read_text(encoding="utf-8")
    chunks = splitter.split_text(text)
    active_ids = set()
    changed_chunks = []

    for index, chunk in enumerate(chunks):
        digest = chunk_hash(chunk)
        chunk_id = f"{file_path.name}:{index}:{digest}"
        active_ids.add(chunk_id)

        previous = old_by_index.get(index)
        if previous and previous[1] == digest:
            print(f"  chunk {index + 1}: unchanged, skipped")
            continue

        if previous:
            collection.delete(ids=[previous[0]])

        changed_chunks.append((chunk_id, index, chunk, digest))

    if changed_chunks:
        texts = [item[2] for item in changed_chunks]
        embeddings = embedding_model.encode(texts).tolist()

        collection.add(
            ids=[item[0] for item in changed_chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {
                    "source": file_path.name,
                    "chunk_index": item[1],
                    "chunk_hash": item[3],
                }
                for item in changed_chunks
            ],
        )

    stale_ids = [
        chunk_id
        for index, (chunk_id, _) in old_by_index.items()
        if index >= len(chunks) or chunk_id not in active_ids
    ]
    if stale_ids:
        collection.delete(ids=stale_ids)

    print(f"  changed or added: {len(changed_chunks)}")
    print(f"  total chunks: {len(chunks)}")

