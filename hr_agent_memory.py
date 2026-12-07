# IDE--VS code, Programming langugae -- Python, llm---ollama, Pythonframwork -- langchain

# imports
from langchain_ollama import ChatOllama # will help you to get llm into you code

# intilizaing the llm
#llm --variable
llm = ChatOllama(
    model= "qwen3:8b",  # qwen3:8b --ollama
    temperature=0 ,  # 0-1, 0-2, 0 -- standard output --no creativty , 1-- creative output , 0.1,0.2,0.3, ....
    base_url="http://127.0.0.1:11435",
    client_kwargs={"trust_env": False},
)

# conversational memory 
conversation_memory=[] # list -- empty list , conversation_memory - name of the list 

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
        print("HR Assitant: Goodbye")
        break

    messages =[
        ("system",system_prompt)
    ]

    messages.extend(conversation_memory)

    messages.append((
        "human",question
    ))
    
    response = llm.invoke(messages)  # 
    # response -- variable

    answers = response.content
    print("\n HR Asisitant",answers ) # 

    conversation_memory.append((
        "human",question
    ))

    conversation_memory.append((
        "assistant",answers                # 
    ))

# created list 
# llm.invoke -- system prompt, question, conversation_mempry
# adding in the list 
# 