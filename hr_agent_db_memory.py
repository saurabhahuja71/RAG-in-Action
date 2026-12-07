# IDE--VS code, Programming langugae -- Python, llm---ollama, Pythonframwork -- langchain

# imports
from langchain_ollama import ChatOllama # will help you to get llm into you code
# sql, 
import sqlite3

# intilizaing the llm
#llm --variable
llm = ChatOllama(
    model= "qwen3:8b",  # qwen3:8b --ollama
    temperature=0,   # 0-1, 0-2, 0 -- standard output --no creativty , 1-- creative output , 0.1,0.2,0.3, ....
    base_url="http://127.0.0.1:11435",
    client_kwargs={"trust_env": False},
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

"""

# connection to the database
# Oracle cloud --- username and password

conn = sqlite3.connect("hr_database")  # if this hr_database -- is their -- open , not -- it will create 1 for you 
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS chat_histories(
     id INTEGER PRIMARY KEY AUTOINCREMENT,
     role TEXT,
     message TEXT

) 
""")

conn.commit()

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

    cursor.execute("""
    SELECT role, message FROM chat_histories
    ORDER BY id

    """)

    rows = cursor.fetchall()

    for role, message in rows:
        messages.append((role, message))  # appended frmt he dataabse

    
    messages.append((
            "human",question
        ))
        
    response = llm.invoke(messages)  #  system prompt, question , data from table (permanent data)
        # response -- variable
    
    answers = response.content
    print("\n HR Asisitant",answers ) # 

    # saving the data into the table

    cursor.execute("""
    INSERT  INTO chat_histories(role, message)
    VALUES(?,?)
    """,("human",question))

    cursor.execute("""
        INSERT  INTO chat_histories(role, message)
        VALUES(?,?)
        """,("assistant",answers))

    conn.commit()