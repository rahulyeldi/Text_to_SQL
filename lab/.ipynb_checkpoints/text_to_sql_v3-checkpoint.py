#!/usr/bin/env python
# coding: utf-8

# ## Imports

# In[ ]:


import warnings
warnings.filterwarnings("ignore")


# In[ ]:


import os
import getpass
from rich import print
from langchain_google_vertexai import VertexAI, VertexAIEmbeddings
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from langchain.chat_models import init_chat_model
from langchain_google_vertexai import VertexAIEmbeddings
from typing import TypedDict, Annotated, List, Literal
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages


# ## Datasets
# - Chinook: A database about a musics
# - Sakila: A database about a DVD rental store
# - Employee: A human resources database

# In[ ]:


from langchain_community.utilities import SQLDatabase

db1 = SQLDatabase.from_uri("sqlite:///../data/Chinook.db")

print(f"Dialect: {db1.dialect}")
print(f"Available tables: {db1.get_usable_table_names()}")


# In[ ]:


from langchain_community.utilities import SQLDatabase

db2 = SQLDatabase.from_uri("sqlite:///../data/employee.db")

print(f"Dialect: {db2.dialect}")
print(f"Available tables: {db2.get_usable_table_names()}")


# In[ ]:


from langchain_community.utilities import SQLDatabase

db3 = SQLDatabase.from_uri("sqlite:///../data/sakila.db")

print(f"Dialect: {db3.dialect}")
print(f"Available tables: {db3.get_usable_table_names()}")


# In[ ]:


# Check Schema of Table
print(db1.run("PRAGMA table_info(Artist);"))


# In[ ]:


print(db3.get_table_info())


# ## Initialize the LLM and Embedding Model

# In[ ]:


project_id = "vf-grp-gbissdbx-dev-1"
location = "europe-west1"
llm_model = "gemini-2.5-flash"
embedding_model = "gemini-embedding-001"

llm = init_chat_model(
    model=llm_model,
)

embeddings = VertexAIEmbeddings(
    model_name=embedding_model,
    project=project_id,     
    location=location,
)


# ## Database Setup

# In[ ]:


db_uris = {
    "chinook": "sqlite:///../data/Chinook.db",
    "sakila": "sqlite:///../data/sakila.db",
    "employee": "sqlite:///../data/employee.db",
}

db_descriptions = {
    "chinook": "A database about a music store, with tables for artists, albums, tracks, invoices, and customers. Use for questions about music.",
    "sakila": "A database about a DVD rental store, with tables for films, actors, stores, and rentals. Use for questions about movies.",
    "employee": "A human resources database with tables for employees, departments, job titles, and salaries. Use for questions about employee roles, departments, and pay.",
}

print("Connecting to databases")
dbs = {}
for name, uri in db_uris.items():
    db = SQLDatabase.from_uri(uri)
    dbs[name] = {"db": db, "description": db_descriptions[name]}
print("Database connections established :)")


# In[ ]:


print(dbs)


# ## RAG Setup

# In[ ]:


from langchain_community.vectorstores import FAISS

print("Setting up RAG retriever for database routing...")
documents = []
metadatas = []
for name, db_info in dbs.items():
    doc_content = (
        f"Database Name: {name}\n"
        f"Description: {db_info['description']}\n"
        f"Schema:\n{db_info['db'].get_table_info()}"
    )
    documents.append(doc_content)
    metadatas.append({"db_name": name})

vector_store = FAISS.from_texts(documents, embeddings, metadatas=metadatas)
retriever = vector_store.as_retriever()
print("RAG retriever is ready.")


# ### EDA of RAG

# In[ ]:


print(documents[0])


# In[ ]:


print(metadatas)


# In[ ]:


# Score represents the distance between the query vector and the document vector.
results = vector_store.similarity_search_with_score(
    " Which genre on average has the longest tracks?",
    k=5
)
print(results)


# In[ ]:


similar_docs = retriever.invoke(" Which genre on average has the longest tracks?")
print(similar_docs)


# In[ ]:


db_name = similar_docs[0].metadata['db_name']
db_name


# ## Graph State and Node Definitions

# In[ ]:


class MultiDBState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    db: SQLDatabase
    toolkit: SQLDatabaseToolkit

# Node Functions

def choose_database_node(state: MultiDBState) -> dict:
    question = state['messages'][-1].content
    similar_docs = retriever.invoke(question)
    db_name = similar_docs[0].metadata['db_name']
    
    selected_db_info = dbs[db_name]
    db = selected_db_info["db"]
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    
    message_content = f"Using database: {db_name}"
    return {"db": db, "toolkit": toolkit, "messages": [AIMessage(content=message_content)]}

def call_get_schema_node(state: MultiDBState) -> dict:
    toolkit = state['toolkit']
    list_tables_tool = next(tool for tool in toolkit.get_tools() if tool.name == "sql_db_list_tables")
    get_schema_tool = next(tool for tool in toolkit.get_tools() if tool.name == "sql_db_schema")
    
    table_list = list_tables_tool.invoke({})
    
    system_prompt = (
        f"You are a helpful assistant. Based on the user's question, select the most relevant tables to see the schema for from the following list: {table_list}. "
        "Your response must be a tool call to 'sql_db_schema'."
    )
    
    messages_for_llm = [
        {"role": "system", "content": system_prompt},
        state["messages"][0], # Original user question
    ]
    
    llm_with_tools = llm.bind_tools([get_schema_tool], tool_choice="any")
    response = llm_with_tools.invoke(messages_for_llm)
    return {"messages": [response]}

def get_schema_node(state: MultiDBState) -> dict:
    toolkit = state['toolkit']
    get_schema_tool = next(tool for tool in toolkit.get_tools() if tool.name == "sql_db_schema")
    tool_call = state['messages'][-1].tool_calls[0]
    output = get_schema_tool.invoke(tool_call['args'])
    return {"messages": [ToolMessage(content=str(output), tool_call_id=tool_call['id'])]}

def generate_query_node(state: MultiDBState) -> dict:
    # This node is the "brain" of the agent. It decides whether to query again or to answer.
    db = state['db']
    generate_query_system_prompt = """You are a master SQL agent. Your job is to answer a user's question by interacting with a database.
- Review the conversation history.
- If the last message contains SQL query results, analyze them. If they are sufficient to answer the user's question, provide a final, natural language answer.
- Otherwise, generate a syntactically correct {dialect} query to get the information needed to answer the question.
- Never query for all the columns from a specific table, only ask for the relevant columns given the question.
- DO NOT make any DML statements (INSERT, UPDATE, DELETE, DROP etc.) to the database.
- Your response must be either a final natural language answer OR a tool call to `sql_db_query`.""".format(
        dialect=db.dialect
    )
    system_message = {"role": "system", "content": generate_query_system_prompt}
    
    toolkit = state['toolkit']
    run_query_tool = next(tool for tool in toolkit.get_tools() if tool.name == "sql_db_query")
    llm_with_tools = llm.bind_tools([run_query_tool])
    response = llm_with_tools.invoke([system_message] + state["messages"])
    return {"messages": [response]}

def check_query_node(state: MultiDBState) -> dict:
    db = state['db']
    check_query_system_prompt = """You are a SQL expert. Double check the {dialect} query for common mistakes. If there are mistakes, rewrite it. Otherwise, reproduce the original query.
Your response MUST be a tool call to execute the query.""".format(dialect=db.dialect)
    system_message = {"role": "system", "content": check_query_system_prompt}
    
    last_message = state["messages"][-1]
    tool_call = last_message.tool_calls[0]
    user_message = {"role": "user", "content": tool_call["args"]["query"]}
    
    toolkit = state['toolkit']
    run_query_tool = next(tool for tool in toolkit.get_tools() if tool.name == "sql_db_query")
    llm_with_tools = llm.bind_tools([run_query_tool], tool_choice="any")
    response = llm_with_tools.invoke([system_message, user_message])
    response.id = last_message.id
    return {"messages": [response]}

def run_query_node(state: MultiDBState) -> dict:
    toolkit = state['toolkit']
    run_query_tool = next(tool for tool in toolkit.get_tools() if tool.name == "sql_db_query")
    tool_call = state['messages'][-1].tool_calls[0]
    output = run_query_tool.invoke(tool_call['args'])
    return {"messages": [ToolMessage(content=str(output), tool_call_id=tool_call['id'])]}

# Conditional Edge
def should_continue(state: MultiDBState) -> Literal[END, "check_query"]:
    return "check_query" if state["messages"][-1].tool_calls else END


# ## Build and Compile Graph

# In[ ]:


print("Building and compiling the agent graph...")
builder = StateGraph(MultiDBState)
# Nodes
builder.add_node("choose_database", choose_database_node)
builder.add_node("call_get_schema", call_get_schema_node)
builder.add_node("get_schema", get_schema_node)
builder.add_node("generate_query", generate_query_node)
builder.add_node("check_query", check_query_node)
builder.add_node("run_query", run_query_node)

# Edges
builder.add_edge(START, "choose_database")
builder.add_edge("choose_database", "call_get_schema")
builder.add_edge("call_get_schema", "get_schema")
builder.add_edge("get_schema", "generate_query")
builder.add_conditional_edges("generate_query", should_continue)
builder.add_edge("check_query", "run_query")
builder.add_edge("run_query", "generate_query") # The loop

multi_db_agent = builder.compile()
print("Agent compiled successfully.")


# ## Visualize Graph

# In[ ]:


from IPython.display import Image, display
from langchain_core.runnables.graph import MermaidDrawMethod
try:
    img = multi_db_agent.get_graph().draw_mermaid_png(draw_method=MermaidDrawMethod.API)
    # Save the image to ../data folder
    file_path = "../data/agent_graph.png"
    with open(file_path, "wb") as f:
        f.write(img)
    print(f"Graph visualization successful.\nSaved to {file_path}")
except Exception as e:
    print(f"Could not display graph: {e}")


# In[ ]:


# Use only if above method is not working and paste this code to https://mermaid.live/ to display graph
mermaid_code = multi_db_agent.get_graph().draw_mermaid()
print(mermaid_code)


# ## Sample Questions

# ### Chinook

# 1. List all album titles by the artist `AC/DC`.
# 2. How many tracks belong to the `Rock` genre?
# 3. Which customer spent the most money overall?
# 4. List all playlists that contain tracks from the `Jazz` genre.
# 5. Find the average track length for each genre.
# 6. Show the top 5 most purchased tracks and their purchase counts.
# 7. For each customer, calculate the total amount spent and rank them.
# 8. Which genre on average has the longest tracks?

# ### Sakila

# 1. List all films in the `Action` category.
# 2. Find the top 10 actors who appear in the most films.
# 3. Which customer has rented the most movies?
# 4. Find the average rental duration for each film category.
# 5. Which film has generated the highest revenue?
# 6. List all customers who have never rented a movie.
# 7. Find the most popular film category based on rental count.
# 8. Which staff member processed the most rentals?

# ### Employee

# 1. List all employees who work in the `Sales` department.
# 2. Find the current manager of the `Finance` department.
# 3. How many employees have the title `Senior Engineer`?
# 4. Show the average salary for each department.
# 5. Which department has the highest total salary expense?
# 6. Find employees who have worked in more than one department.
# 7. List all employees hired before 1995 and their current department.
# 8. For each title, calculate the average salary and number of employees.

# ## Text_to_SQL v3

# In[ ]:


from rich.console import Console
from rich.panel import Panel
console = Console()

def sql_agent(question: str, agent) -> str:
    console.rule("[black]Running Question[/black] 🤔", style="black")
    console.print(f"[black]{question} [/black]\n")

    final_answer = None
    exclude_keys = {"db", "__gemini_function_call_thought_signatures__", "toolkit"}

    for step in agent.stream({"messages": [HumanMessage(content=question)]}):
        for state, data in step.items():
            last_msg = data.get("messages", [])[-1] if "messages" in data else None
            content = last_msg.content.strip() if (last_msg and last_msg.content.strip()) else "NA"

            # Build details (no "State:" inside box)
            details = f"[black]Message Content:[/black]\n[green]{content}[/green]\n\n"

            # Additional kwargs
            if last_msg:
                for k, v in last_msg.additional_kwargs.items():
                    if k not in exclude_keys:
                        details += f"[black]{k}:[/black] [green]{v}[/green]\n"

            # Other metadata
            for k, v in data.items():
                if k != "messages" and k not in exclude_keys:
                    details += f"[black]{k}:[/black] [green]{v}[/green]\n"

            # Panel title = current state only
            console.print(Panel.fit(details, title=f"[black]{state}[/black]", style="black"))

            if state == "generate_query" and last_msg:
                final_answer = content

    console.rule("[bold black]Final Answer[/bold black] 😊", style="black")
    console.print(Panel.fit(f"[green]{final_answer or 'NA'}[/green]", style="black"))
    return final_answer


# In[ ]:


# Example usage
question = "Which was released recently?"
answer = sql_agent(question, multi_db_agent)


# ## Archive

# ### Chinook

# In[ ]:


question = "Which genre on average has the longest tracks?"
print(f"Running question: '{question}'")

for step in multi_db_agent.stream({"messages": [HumanMessage(content=question)]}):
    for key, value in step.items():
        print(f"Current State: '{key}'")
        value["messages"][-1].pretty_print()


# ### Sakila

# In[ ]:


question = "Which actor has appeared in the most films?"
print(f"Running question: '{question}'")

for step in multi_db_agent.stream({"messages": [HumanMessage(content=question)]}):
    for key, value in step.items():
        print(f"Current State: '{key}'")
        value["messages"][-1].pretty_print()


# ### Employee

# In[ ]:


question = "Which employee has the highest salary and what is their department?"
print(f"Running question: '{question}'")

for step in multi_db_agent.stream({"messages": [HumanMessage(content=question)]}):
    for key, value in step.items():
        print(f"Current State: '{key}'")
        value["messages"][-1].pretty_print()


# ### To validate manually

# In[ ]:


# Validate manually
query = """
SELECT T1.first_name, T1.last_name, T3.dept_name, T2.amount 
FROM employee AS T1 JOIN salary AS T2 ON T1.emp_no = T2.emp_no 
JOIN dept_emp AS T4 ON T1.emp_no = T4.emp_no 
JOIN department AS T3 ON T4.dept_no = T3.dept_no 
ORDER BY T2.amount 
DESC LIMIT 1
"""

print(f"Sample output: {db2.run(query)}")

