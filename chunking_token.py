from langchain_text_splitters import TokenTextSplitter  # characters
from pathlib import Path # cloud, server  # place

#path of the documents

DOCUMENT_FOLDER =Path(__file__).parent/"documents"

# chunking
splitter = TokenTextSplitter(

            chunk_size = 100, # 100 tokens
            chunk_overlap = 20, # 20 tokens
            encoding_name="cl100k_base"    # tokenization rules -- 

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
        print("chunk length", len(splitter._tokenizer.encode(chunk)))