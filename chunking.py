from langchain_text_splitters import RecursiveCharacterTextSplitter  # characters
from pathlib import Path # cloud, server  # place

#path of the documents

DOCUMENT_FOLDER =Path(__file__).parent/"documents"

# chunking
splitter = RecursiveCharacterTextSplitter(

            chunk_size = 300,
            chunk_overlap =50,
            separators=[""],      # ""," ","\n","\\n"    
            length_function=len        

                                       # 250 characters
)

all_document_chunk={}
# splitter -- all the documents 
for file_path in DOCUMENT_FOLDER.glob("*.txt"):

    print("Document:",file_path.name)

    document_text = file_path.read_text(encoding="utf8")

    chunks = splitter.split_text(document_text)  # embeding 

    all_document_chunk[file_path.name]=chunks

    for index, chunk in enumerate(chunks):
        print("-" *60)
        print(f"chunk number:{index+1}")
        print("-" *60)
        print(chunk)
        print("chunk length", len(chunk))