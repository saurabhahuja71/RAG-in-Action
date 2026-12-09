
from langchain_ollama import ChatOllama # will help you to get llm into you code
from langchain_core.tools import tool
from rag import retrieve_leave_policy
from langchain_core.messages import(
    SystemMessage,
    HumanMessage,
    ToolMessage
)

llm = ChatOllama(
    model= "qwen3:8b",  # qwen3:8b --ollama
    temperature=0,   # 0-1, 0-2, 0 -- standard output --no creativty , 1-- creative output , 0.1,0.2,0.3, ....
    base_url="http://127.0.0.1:11435",
    client_kwargs={"trust_env": False},  # Ollama is local; do not send it through the corporate proxy.
)

@tool
def get_leave_policy(question:str) -> str :
    """
    searches the HR leave policy.

    Args: question -- complete user question

    """
    result = retrieve_leave_policy(question)
    return result 

tools =[get_leave_policy] 

llm_with_tools = llm.bind_tools(tools)    # created the tool , binded the tool with llm 

messages=[
       SystemMessage(
           content="""
           
             You are an HR AI Assitant for ABC technologies.
             Answer employee questions using HR leave policy information retrieved through
             tool get_leave_policy 

             Whenever an employee ask about leave call get_leave_policy 

            Do not invent any leave policy by yourself .        
           """          
       )
]

while True:

    question = input("\nEmployee:")  # allows to enter some input --question --what is hr?   Employee:what is HR? bYe, QUIT, exIT 
    # question -- variable name
    
    if question.lower() in ["exit","bye","quit"]:
        print("HR Assitant: Goodbye")
        break

    messages.append(
        HumanMessage(
            content=question 
        )
    )    

    response = llm_with_tools.invoke(messages)   # t1,t2,t3,t4,t5 
    # response -- tool_name[t1,t2,t3], args["question"], type, metadata
    print(response)
    messages.append(response)

    if response.tool_calls:

        for tool_call in response.tool_calls:

            print("tool name", tool_call["name"])
            print("tool args", tool_call["args"])

            tool_result = get_leave_policy.invoke({
                "question":question
            }
            )

            print("RAG result", tool_result)

            messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call["id"]
                )
            )

            final_response = llm_with_tools.invoke(messages)  
            print("\n HR Asisitant", final_response.content) 

    else:
       
  
        print("\n HR Asisitant", response.content) 


        # what is AI
        # how many casual leaves can i have ? 
        # sematic search -- medical leaves /personal offs i can have 