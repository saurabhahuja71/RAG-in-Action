# IDE--VS code, Programming langugae -- Python, llm---ollama, Pythonframwork -- langchain

# imports
from langchain_ollama import ChatOllama # will help you to get llm into you code

# intilizaing the llm
#llm --variable
llm = ChatOllama(
    model= "qwen3:8b",  # qwen3:8b --ollama
    temperature=0,   # 0-1, 0-2, 0 -- standard output --no creativty , 1-- creative output , 0.1,0.2,0.3, ....
    base_url="http://127.0.0.1:11435",
    client_kwargs={"trust_env": False},  # Ollama is local; do not send it through the corporate proxy.
)

# optional , system_prompt -- varaible 
system_prompt ="""               

You are an HR AI Assitant for ABC technologies.

1. Answer employee HR-related questions.
2. Help employees understand HR policies.
3. Be polite and professional.
4. Give simple and clear answers.
5. Never invent company policies.
6. If you do not know an answer, clearly say
   that the information is unavailable.

You do not have access to company documents
or employee databases yet.


"""

# code of ai agent  

# run --- keep ypu asking -- bye, quit, exit
while True:

    question = input("\nEmployee:")  # allows to enter some input --question --what is hr?   Employee:what is HR? bYe, QUIT, exIT 
    # question -- variable name
    
    if question.lower() in ["exit","bye","quit"]:
        print("HR Assistant: Goodbye")
        break

    # prompt -- variable 
    prompt =f"""
    {system_prompt}
       
    Employee Question:{question}
    """

    response = llm.invoke(prompt)  # 
    # response -- variable
    print("\n HR Assistant", response.content) # 



   
    
    
