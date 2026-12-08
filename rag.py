# imports
# read the data from -- leave_policy.txt, chunking, vector, storing in db ,accept question from agent ---- convert question into embeddings 
# find the perfect match and then give the result back to agent 
# python -- 2 fucntions -- 1 function -- c, e, db --- once 
#          -- 2 -- question --- e, back to the agent 

#imports
from langchain_text_splitters import RecursiveCharacterTextSplitter  # characters
from pathlib import Path # cloud, server  # place
from sentence_transformers import SentenceTransformer  # call the emdedding model 
import chromadb   # database -- vectors -- 

#path of the documents

BASE_DIR = Path(__file__).parent

DOCUMENT_PATH = BASE_DIR/"documents"/"leave_policy.txt"

DB_PATH = BASE_DIR/"chroma_db1"

# chunking
splitter = RecursiveCharacterTextSplitter(

            chunk_size = 300, # 300 characters
            chunk_overlap =50, # 50 characters
            separators=[""],      # ""," ","\n","\\n"    
            length_function=len                                   
)

embedding_model=None
collection = None

def initialize_rag():  
    global embedding_model, collection

    embedding_model = SentenceTransformer("all-MiniLM-L6-V2")  # 384 dimensions
 
    chroma_client = chromadb.PersistentClient(                       # permanent storage
        path = str(DB_PATH)
    )

    collection = chroma_client.get_or_create_collection(
        name="leave_policy_semantic"
    )

    if collection.count()==0:
        document_text = DOCUMENT_PATH.read_text(encoding="utf8")

        chunks = splitter.split_text(document_text)  #chunking

        embeddings = embedding_model.encode(chunks) # embeddings

        collection.add(
            ids=[
              f"{DOCUMENT_PATH.name}_chunk_{i+1}"    
              for i in range(len(chunks))
            ],
            documents = chunks,
            embeddings = embeddings.tolist(),
            metadatas=[
           {
               "source":DOCUMENT_PATH.name,
               "chunk_name":i+1
           }
           for i in range (len(chunks))
       ]
    )
        print("RAG document is successfully uploded")

    else:
       print("RAG document is alredy there")


def retrieve_leave_policy(question: str):
    initialize_rag()

    question_embedding = embedding_model.encode(question)  # vector rep of question 

    # prepare search paramteres---search in db 
    search_paramaters ={
       "query_embeddings":[
           question_embedding.tolist()
       ],
       "n_results":1
    }

    results = collection.query(**search_paramaters)  # ** -- dict unpacking  --- key , values 

    retrieved_chunks = results["documents"][0]

    if not retrieved_chunks :
        return " Requested leave information not found "

    return(retrieved_chunks)