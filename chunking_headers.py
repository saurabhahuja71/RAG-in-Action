# Mark
#     # , ##, ###

from langchain_text_splitters import MarkdownHeaderTextSplitter  # characters
from pathlib import Path # cloud, server  # place
import re # regular expressions

#path of the documents

DOCUMENT_FOLDER =Path(__file__).parent/"documents"

headers_to_split_on=[
    ("#","Section")   #  # --- split it on basis of Hash , section --- heading of the text 
]

# chunking
splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on = headers_to_split_on,
    strip_headers= False
)
	
all_document_chunk={}
# splitter -- all the documents 
for file_path in DOCUMENT_FOLDER.glob("*.txt"):

    print("Document:",file_path.name)

    document_text = file_path.read_text(encoding="utf8")

    #r(text which you want to add # -- identification, replacement , file on which you wanted to do all these things)

    document_text= re.sub(r"(?m)^(\d+\.\s+.+)$",   # ?m --- multiline mode --- d,^ --start, $ -- end ,\d -- only digits --- D, m,
                          r"# \1", 
                          document_text)

    chunks = splitter.split_text(document_text)  # embeding 

    all_document_chunk[file_path.name]=chunks

    for index, chunk in enumerate(chunks):
        print("-" *60)
        print(f"chunk number:{index+1}")
        print("-" *60)
        print(chunk)
        print("chunk length", len(chunk.page_content))