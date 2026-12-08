# documents -- 3
# RAG -- chunking
# embeddings  -- vectors -- embedding model 
# vectors -- db -- 

from langchain_text_splitters import RecursiveCharacterTextSplitter  # characters
from pathlib import Path # cloud, server  # place
from sentence_transformers import SentenceTransformer  # call the emdedding model 
import chromadb   # database -- vectors -- 

#path of the documents

DOCUMENT_FOLDER =Path(__file__).parent/"documents"

# chunking
splitter = RecursiveCharacterTextSplitter(

            chunk_size = 300, # 300 characters
            chunk_overlap =50, # 50 characters
            separators=[""],      # ""," ","\n","\\n"    
            length_function=len        

                                       # 250 characters
)

# embedding model 
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")  # 384 dimensions

# db-chromdb 
# creating db --- collections
 
chroma_client = chromadb.PersistentClient(                       # permanent storage
    path = str(Path(__file__).parent/"chroma_hr_db")
)

collection = chroma_client.get_or_create_collection(
    name="hr_db_documents"
)

all_document_chunk={}
all_document_embeddings={}
# splitter -- all the documents 
for file_path in DOCUMENT_FOLDER.glob("*.txt"):

    print("Document:",file_path.name)

    document_text = file_path.read_text(encoding="utf8")

    chunks = splitter.split_text(document_text)  #chunking

    embeddings = embedding_model.encode(chunks) # embeddings

    all_document_chunk[file_path.name]=chunks
    all_document_embeddings[file_path.name]=embeddings

    collection.add(
        ids=[
            f"{file_path.name}_chunk_{i+1}"    
             for i in range(len(chunks))
        ],
        documents = chunks,
        embeddings = embeddings.tolist(),
        metadatas=[
           {
               "source":file_path.name,
               "chunk_name":i+1
           }
           for i in range (len(chunks))
       ]
    )

    for index, chunk in enumerate(chunks):
        print("-" *60)
        print(f"chunk number:{index+1}")
        print("-" *60)
        print(chunk)
        print(embeddings[index])
        print("chunk length", len(chunk))
