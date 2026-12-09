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
from langchain_community.document_loaders import PyPDFLoader
# pip install langchain-community pypdf
#

#path of the documents

BASE_DIR = Path(__file__).parent

DOCUMENT_PATH = BASE_DIR/"documents"/"employee_travel_expense.pdf"

DB_PATH = BASE_DIR/"chroma_travel_db1"

# chunking
splitter = RecursiveCharacterTextSplitter(

            chunk_size = 900, # 300 characters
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
        name="travel_expense_semantic"
    )

    if collection.count()==0:
        #document_text = DOCUMENT_PATH.read_text(encoding="utf8")

        loader = PyPDFLoader(str(DOCUMENT_PATH))  # it reads the pdf

        pages = loader.load()  # load all the pages in variable pages

        for page_number , page in enumerate(pages):

            page_text = page.page_content  # read the content of that page

            chunks = splitter.split_text(page_text)  #chunking

            embeddings = embedding_model.encode(chunks) # embeddings

            collection.add(
            ids=[
              f"{DOCUMENT_PATH.name}_page_{page_number+1}_chunk_{i+1}"
              for i in range(len(chunks))
            ],
            documents = chunks,
            embeddings = embeddings.tolist(),
            metadatas=[
           {
               "source":DOCUMENT_PATH.name,
               "page_number":page_number+1
           }
           for _ in chunks
       ]
    )
        print("RAG document is successfully uploded")

    else:
       print("RAG document is alredy there")

#DeepEva
def retrieve_expense_policy(question: str):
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