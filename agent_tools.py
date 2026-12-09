
from langchain_ollama import ChatOllama # will help you to get llm into you code
from langchain_core.tools import tool
from rag import retrieve_leave_policy
from rag_pdf import retrieve_expense_policy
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

@tool
def get_travel_expense_policy(question:str) -> str :
    """
    searches the employee expense and travel policy in pdf

    use this tool for question related to travel approval, hotel expense,
    flight booking etc.

    Args: question -- complete user question

    """
    result = retrieve_expense_policy(question)
    return result


tools =[get_leave_policy,
        get_travel_expense_policy
        ]

llm_with_tools = llm.bind_tools(tools)    # created the tool , binded the tool with llm

tool_dictionary={
      "get_leave_policy":get_leave_policy,                                    # key(name):values(actual tool)
      "get_travel_expense_policy": get_travel_expense_policy

}

messages=[
       SystemMessage(
           content="""

             You are an HR AI Assitant for ABC technologies.

             you have acces two tools

             1. get_leave_policy
             Answer employee questions using HR leave policy information retrieved through
             tool get_leave_policy

             2. get_travel_expense_policy
             searches employee travel and expense information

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
    # response -- tool_name[t1,t2,t3], args["question"], type, metadata tool_name[get_leave _policy)]
    print(response)
    messages.append(response)

    if response.tool_calls:

        for tool_call in response.tool_calls:

            print("tool name", tool_call["name"])
            print("tool args", tool_call["args"])

            tool_name = tool_call["name"]

            # tool dictionary --- key , values
            #                    get_levae_policy:object

            selected_tool = tool_dictionary.get(tool_name)

            tool_result = selected_tool.invoke(
                tool_call["args"]

            )

            print("RAG result", tool_result)

            messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call["id"]
                )
            )

            final_response = llm_with_tools.invoke(messages)
            print("\n HR Assistant", final_response.content)

    else:


        print("\n HR Assistant", response.content)


        # what is AI
        # how many casual leaves can i have ?
        # sematic search -- medical leaves /personal offs i can have