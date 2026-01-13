
# ## Imports

import warnings
warnings.filterwarnings("ignore")

import os
import getpass
from rich import print
from rich.console import Console
from rich.panel import Panel

# LangChain & Google Imports
from langchain_google_vertexai import VertexAI, VertexAIEmbeddings
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, ToolMessage
from typing import TypedDict, Annotated, List, Literal

# LangGraph Imports
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages

# RAG Imports
from langchain_community.vectorstores import FAISS


# ## Configuration

# Ensure your environment is authenticated via `gcloud auth application-default login`
project_id = "vf-grp-gbissdbx-dev-1"
location = "europe-west1"

# Define BigQuery Dataset IDs (Assumes these datasets exist in your BQ project)
# You must create these datasets in BigQuery and upload the corresponding data
DATASETS = {
    "chinook": "chinook_rahul_yeldi",   # Replace with your actual BQ dataset name for Chinook
    "employee": "employee_rahul_yeldi", # Replace with your actual BQ dataset name for Employee
    "sakila": "sakila_rahul_yeldi"      # Replace with your actual BQ dataset name for Sakila
}


# ## Database Setup (BigQuery)

def get_bq_uri(dataset_id):
    """Constructs the SQLAlchemy connection string for BigQuery."""
    return f"bigquery://{project_id}/{dataset_id}"


print("Connecting to BigQuery Datasets...")

# Initialize DB objects (Replacing the manual SQLite loading)
try:
    db1 = SQLDatabase.from_uri(get_bq_uri(DATASETS["chinook"]))
    print(f"Chinook - Dialect: {db1.dialect}")
    print(f"Chinook - Available tables: {db1.get_usable_table_names()}")

    db2 = SQLDatabase.from_uri(get_bq_uri(DATASETS["employee"]))
    print(f"Employee - Dialect: {db2.dialect}")
    print(f"Employee - Available tables: {db2.get_usable_table_names()}")

    db3 = SQLDatabase.from_uri(get_bq_uri(DATASETS["sakila"]))
    print(f"Sakila - Dialect: {db3.dialect}")
    print(f"Sakila - Available tables: {db3.get_usable_table_names()}")
except Exception as e:
    print(f"[red]Error connecting to BigQuery:[/red]")
    print("Please ensure you have installed 'sqlalchemy-bigquery' and authenticated via gcloud.")


# Example
# db1.run("SELECT * FROM `Artist` LIMIT 1;")


# Get table info
# print(db1.get_table_info())


# ## Initialize the LLM and Embedding Model

llm_model = "gemini-2.5-flash"
embedding_model = "gemini-embedding-001"

llm = init_chat_model(
    model=llm_model,
    project=project_id,
    location=location
)

embeddings = VertexAIEmbeddings(
    model_name=embedding_model,
    project=project_id,    
    location=location,
)


# ## Database Registry Setup

# Map names to BigQuery URIs
db_uris = {
    "chinook": get_bq_uri(DATASETS["chinook"]),
    "sakila": get_bq_uri(DATASETS["sakila"]),
    "employee": get_bq_uri(DATASETS["employee"]),
}

db_descriptions = {
    "chinook": "A database about a music store, with tables for 'Album', 'Artist', 'Customer', 'Employee', 'Genre', 'Invoice', 'InvoiceLine', 'MediaType', 'Playlist', 'PlaylistTrack', 'Track'.",
    "sakila": "A database about a DVD rental store, with tables for 'actor', 'address', 'category', 'city', 'country', 'customer', 'film', 'film_actor', 'film_category', 'film_text', 'inventory', 'language', 'payment', 'rental', 'staff', 'store'.",
    "employee": "A human resources database with tables for 'department', 'dept_emp', 'dept_manager', 'employee', 'expected_value', 'found_value', 'salary', 'tchecksum', 'title'.",
}

print("Registering databases for Agent...")
dbs = {}
for name, uri in db_uris.items():
    # We re-initialize here to ensure the dictionary has fresh connections
    # In production, you might reuse db1, db2, db3 objects created above
    db = SQLDatabase.from_uri(uri)
    dbs[name] = {"db": db, "description": db_descriptions[name]}
print("Database connections established :)")


print(dbs)


# ## RAG Setup

print("Setting up RAG retriever for database routing...")
documents = []
metadatas = []

for name, db_info in dbs.items():
    # Note: get_table_info() can be expensive on BigQuery if tables are massive.
    # It fetches CREATE TABLE statements or schema descriptions.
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

print(documents[0])


print(metadatas)


# Score represents the distance between the query vector and the document vector.
results = vector_store.similarity_search_with_score(
    "How many employees are there in company?",
    k=1
)
print(results)


similar_docs = retriever.invoke("How many employees are there in company?")
print(similar_docs)


db_name = similar_docs[0].metadata['db_name']
db_name


# ## Graph State and Node Definitions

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
    
    # Invoke tool to get list of tables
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
    
    # Updated prompt to be BigQuery aware (though dialect injection handles most of it)
    generate_query_system_prompt = """You are a master SQL agent working with Google BigQuery. Your job is to answer a user's question by interacting with a database.
- The dialect is: {dialect}
- Review the conversation history.
- If the last message contains SQL query results, analyze them. If they are sufficient to answer the user's question, provide a final, natural language answer.
- Otherwise, generate a syntactically correct {dialect} query to get the information needed to answer the question.
- Use standard SQL syntax (e.g., use backticks ` for table identifiers if they contain special characters).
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
    check_query_system_prompt = """You are a SQL expert. Double check the {dialect} query for common mistakes. 
If there are mistakes, rewrite it. Otherwise, reproduce the original query.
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

from langchain_core.runnables.graph import MermaidDrawMethod
try:
    img = multi_db_agent.get_graph().draw_mermaid_png(draw_method=MermaidDrawMethod.API)
    # Save the image to ../data folder (Ensure folder exists)
    # if not os.path.exists("../data"):
    #     os.makedirs("../data")
    file_path = "../data/agent_graph.png"
    with open(file_path, "wb") as f:
        f.write(img)
    print(f"Graph visualization successful.\nSaved to {file_path}")
except Exception as e:
    print(f"Could not display graph: {e}")


# ## Text_to_SQL using BigQuery

from rich.console import Console
from rich.panel import Panel
console = Console()
def sql_agent(question: str, agent) -> str:
    console.rule("[black]Running Question[/black] 🤔", style="black")
    console.print(f"[black]Question: {question}[/black]\n")

    final_answer = None
    exclude_keys = {"db", "__gemini_function_call_thought_signatures__", "toolkit", "thought_signature"}

    for step in agent.stream({"messages": [HumanMessage(content=question)]}):
        for state, data in step.items():
            last_msg = data.get("messages", [])[-1] if "messages" in data else None
            
            # --- FIX START: Handle content types safely ---
            content = "NA"
            if last_msg and last_msg.content:
                if isinstance(last_msg.content, str):
                    content = last_msg.content.strip()
                elif isinstance(last_msg.content, list):
                    # If content is a list, convert to string or join text parts
                    text_parts = [
                            item.get("text", "") 
                            for item in last_msg.content 
                            if isinstance(item, dict) and "text" in item
                    ]
                    content = "".join(text_parts).strip()
            # --- FIX END ---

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


# Example usage
# Ensure you have a table in your BQ datasets that matches the query context
question = "How many employees are in company?"
answer = sql_agent(question, multi_db_agent)


# ## Validate Manually

# Validate manually
db_employee = SQLDatabase.from_uri(get_bq_uri(DATASETS["employee"]))

query = """
SELECT count(emp_no) FROM employee
"""

print(f"Sample output: {db_employee.run(query)}")


# ## Archive

question = "Which genre on average has the longest tracks?"
print(f"Running question: '{question}'")

for step in multi_db_agent.stream({"messages": [HumanMessage(content=question)]}):
    for key, value in step.items():
        print(f"Current State: '{key}'")
        value["messages"][-1].pretty_print()

