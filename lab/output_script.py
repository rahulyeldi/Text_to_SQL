
# ### Imports
import warnings
warnings.filterwarnings("ignore")

import os
import getpass
import sqlite3
import traceback
from rich import print
from rich.console import Console
from rich.panel import Panel
from rich.status import Status
from rich.syntax import Syntax

# LangChain & Google Imports
from langchain_google_vertexai import ChatVertexAI, VertexAI, VertexAIEmbeddings
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, ToolMessage, SystemMessage
from typing import TypedDict, Annotated, List, Literal

# LangGraph Imports
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver

# RAG Imports
from langchain_community.vectorstores import FAISS


# ### Configuration
# Ensure your environment is authenticated via `gcloud auth application-default login`
project_id = "vf-grp-gbissdbx-dev-1"
location = "europe-west1"

# Define BigQuery Dataset IDs
DATASETS = {
    "chinook": "chinook_rahul_yeldi",
    "employee": "employee_rahul_yeldi",
    "sakila": "sakila_rahul_yeldi"
}


# ## Database Setup (BigQuery)
def get_bq_uri(dataset_id):
    """Constructs the SQLAlchemy connection string for BigQuery."""
    return f"bigquery://{project_id}/{dataset_id}"


# print("Connecting to BigQuery Datasets...")
# try:
#     db1 = SQLDatabase.from_uri(get_bq_uri(DATASETS["chinook"]))
#     print(f"Chinook - Dialect: {db1.dialect}")
#     print(f"Chinook - Available tables: {db1.get_usable_table_names()}")

#     db2 = SQLDatabase.from_uri(get_bq_uri(DATASETS["employee"]))
#     print(f"Employee - Dialect: {db2.dialect}")
#     print(f"Employee - Available tables: {db2.get_usable_table_names()}")

#     db3 = SQLDatabase.from_uri(get_bq_uri(DATASETS["sakila"]))
#     print(f"Sakila - Dialect: {db3.dialect}")
#     print(f"Sakila - Available tables: {db3.get_usable_table_names()}")
# except Exception as e:
#     print(f"[red]Error connecting to BigQuery: {}[/red]")
#     print("Please ensure you have installed 'sqlalchemy-bigquery' and authenticated via gcloud.")


# ## Initialize the LLM and Embedding Model
llm_model = "gemini-2.5-flash"
embedding_model = "text-embedding-004"

llm = ChatVertexAI(
    model_name=llm_model,
    project=project_id,
    location=location
)

embeddings = VertexAIEmbeddings(
    model_name=embedding_model,
    project=project_id,
    location=location,
)


# ## Database Registry Setup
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
    db = SQLDatabase.from_uri(uri)
    dbs[name] = {"db": db, "description": db_descriptions[name]}
print("Database connections established :)")


print("Setting up RAG retriever for database routing...")
documents = []
metadatas = []

for name, db_info in dbs.items():
    # Note: get_table_info() can be expensive on BigQuery as it queries INFORMATION_SCHEMA.
    # However, it provides much richer context for routing.
    doc_content = (
        f"Database Name: {name}\n"
        f"Description: {db_info['description']}\n"
        f"Schema:\n{db_info['db'].get_table_info()}"
    )
    documents.append(doc_content)
    metadatas.append({"db_name": name})

vector_store = FAISS.from_texts(documents, embeddings, metadatas=metadatas)
retriever = vector_store.as_retriever(search_kwargs={"k": 2}) # Retrieve the top 2 most relevant DBs
print("RAG retriever is ready.")


# ## Graph State and Node Definitions
class MultiDBState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    db_name: str


# --- Node Functions with Original Prompts Restored ---

def route_to_database(state: MultiDBState) -> dict:
    """
    Uses a RAG retriever to find potentially relevant databases and then
    uses an LLM to make the final routing decision from that smaller subset.
    """
    print("--- (1) Executing RAG-based Database Router ---")
    last_human_message = ""
    for msg in reversed(state['messages']):
        if isinstance(msg, HumanMessage):
            last_human_message = msg.content
            break
    if not last_human_message:
        raise ValueError("No human message found in state to route.")

    retrieved_docs = retriever.invoke(last_human_message)
    retrieved_schemas_text = "\n\n---\n\n".join([doc.page_content for doc in retrieved_docs])

    for _ in range(3):
        pruned_history = [msg for msg in state['messages'] if isinstance(msg, (HumanMessage, AIMessage)) and not (isinstance(msg, AIMessage) and msg.tool_calls)]
        
        # Original prompt adapted for RAG context
        router_system_prompt = f"""You are an expert database router. Your job is to select the single most appropriate database to answer the user's last question based on the provided conversation history and the following retrieved database summaries.

        **Retrieved Database Summaries (most relevant first):**
        ---
        {retrieved_schemas_text}
        ---

        Review the conversation below. The user's most recent message is the most important.
        Your response MUST be only the name of the chosen database from the retrieved list (e.g., 'chinook', 'sakila', or 'employee'). Do not provide any explanation or other text."""

        routing_messages = [SystemMessage(content=router_system_prompt)] + pruned_history
        route_response = llm.invoke(routing_messages)
        db_name = route_response.content.strip()

        if db_name in dbs:
            print(f"RAG Router selected: [bold green]{db_name}[/bold green]")
            return {"db_name": db_name}
        print(f"WARNING: Router LLM returned an invalid database name ('{db_name}'). Retrying...")
    raise ValueError(f"Router LLM failed to choose a valid database after multiple retries.")


def call_get_schema_node(state: MultiDBState) -> dict:
    db_name = state.get('db_name')
    if not db_name:
        raise ValueError("Database has not been selected yet.")
    selected_db_info = dbs[db_name]
    db = selected_db_info["db"]
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    list_tables_tool = next(tool for tool in toolkit.get_tools() if tool.name == "sql_db_list_tables")
    get_schema_tool = next(tool for tool in toolkit.get_tools() if tool.name == "sql_db_schema")
    table_list = list_tables_tool.invoke({})
    
    # Original prompt restored
    system_prompt = (
        f"You are a helpful assistant. Based on the user's question and the conversation history, "
        f"select the most relevant tables to see the schema for from the following list: {table_list}. "
        "Your response must be a tool call to 'sql_db_schema'."
    )
    
    llm_with_tools = llm.bind_tools([get_schema_tool], tool_choice="any")
    messages_for_llm = [SystemMessage(content=system_prompt)] + state["messages"]
    response = llm_with_tools.invoke(messages_for_llm)
    return {"messages": [response]}


def get_schema_node(state: MultiDBState) -> dict:
    db_name = state['db_name']
    if not db_name:
        raise ValueError("Database has not been selected yet.")
    selected_db_info = dbs[db_name]
    db = selected_db_info["db"]
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    get_schema_tool = next(tool for tool in toolkit.get_tools() if tool.name == "sql_db_schema")
    tool_call = state['messages'][-1].tool_calls[0]
    output = get_schema_tool.invoke(tool_call['args'])
    return {"messages": [ToolMessage(content=str(output), tool_call_id=tool_call['id'])]}


def generate_query_node(state: MultiDBState) -> dict:
    db_name = state.get('db_name')
    if not db_name:
        raise ValueError("Database has not been selected yet.")
    selected_db_info = dbs[db_name]
    db = selected_db_info["db"]
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    
    # Original detailed prompt restored
    generate_query_system_prompt = f"""You are a master SQL agent working with Google BigQuery. Your job is to answer a user's question by interacting with a database.

**Instructions:**
1.  **Analyze the Goal:** Review the entire conversation, including previous queries and their results, to understand the user's current question.
2.  **Check for Final Answer:** If the results from the most recent query are sufficient to answer the user's question, provide a final, natural language answer.
3.  **Handle Empty/Failed Queries:** If a query returns an empty result (`[]`) or an error, and you have already queried the most relevant tables, **do not try another query**. Instead, conclude that the information is not available and provide a final answer stating that you could not find the requested information in the database.
4.  **Generate New Query:** If you believe a different query on a different table (or with different joins) could yield the answer, generate a new, syntactically correct BigQuery SQL query.
5.  **Query Best Practices:**
    - The SQL dialect is: {db.dialect}.
    - Use standard SQL syntax (e.g., use backticks ` for table and column identifiers).
    - Never query for all columns (`SELECT *`); only request the specific columns needed.
    - Do not make any DML statements (INSERT, UPDATE, DELETE, DROP etc.).

**Your Response:**
- Your response MUST be either a final natural language answer (if you are done) OR a single tool call to `sql_db_query` (if you need more information)."""

    system_message = SystemMessage(content=generate_query_system_prompt)
    run_query_tool = next(tool for tool in toolkit.get_tools() if tool.name == "sql_db_query")
    llm_with_tools = llm.bind_tools([run_query_tool])
    response = llm_with_tools.invoke([system_message] + state["messages"])
    return {"messages": [response]}


def check_query_node(state: MultiDBState) -> dict:
    db_name = state.get('db_name')
    if not db_name:
        raise ValueError("Database has not been selected yet.")
    selected_db_info = dbs[db_name]
    db = selected_db_info["db"]
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    # Original prompt restored
    check_query_system_prompt = f"""You are a SQL expert. Double check the BigQuery query for common mistakes.
If there are mistakes, rewrite it. Otherwise, reproduce the original query.
Your response MUST be a tool call to execute the query."""
    
    system_message = SystemMessage(content=check_query_system_prompt)
    last_message = state["messages"][-1]
    tool_call = last_message.tool_calls[0]
    user_message = HumanMessage(content=tool_call["args"]["query"])
    run_query_tool = next(tool for tool in toolkit.get_tools() if tool.name == "sql_db_query")
    llm_with_tools = llm.bind_tools([run_query_tool], tool_choice="any")
    response = llm_with_tools.invoke([system_message, user_message])
    response.id = last_message.id
    return {"messages": [response]}


def run_query_node(state: MultiDBState) -> dict:
    db_name = state.get('db_name')
    if not db_name:
        raise ValueError("Database has not been selected yet.")
    selected_db_info = dbs[db_name]
    db = selected_db_info["db"]
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    run_query_tool = next(tool for tool in toolkit.get_tools() if tool.name == "sql_db_query")
    tool_call = state['messages'][-1].tool_calls[0]
    output = run_query_tool.invoke(tool_call['args'])
    return {"messages": [ToolMessage(content=str(output), tool_call_id=tool_call['id'])]}


def should_continue(state: MultiDBState) -> Literal[END, "check_query"]:
    last_message = state["messages"][-1]
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return END
    if last_message.tool_calls[0]['name'] == 'sql_db_query':
        return "check_query"
    return END


# ## Build and Compile Graph
builder = StateGraph(MultiDBState)
builder.add_node("route_to_database", route_to_database)
builder.add_node("call_get_schema", call_get_schema_node)
builder.add_node("get_schema", get_schema_node)
builder.add_node("generate_query", generate_query_node)
builder.add_node("check_query", check_query_node)
builder.add_node("run_query", run_query_node)
builder.add_edge(START, "route_to_database")
builder.add_edge("route_to_database", "call_get_schema")
builder.add_edge("call_get_schema", "get_schema")
builder.add_edge("get_schema", "generate_query")
builder.add_conditional_edges("generate_query", should_continue)
builder.add_edge("check_query", "run_query")
builder.add_edge("run_query", "generate_query")


# ## Setup Persistent Memory
conn = sqlite3.connect("../data/memory/memory.sqlite", check_same_thread=False)
memory = SqliteSaver(conn=conn)
multi_db_agent = builder.compile(checkpointer=memory)
print("Agent compiled with full-schema RAG router, persistent memory, and detailed prompts.")


# Graph visualization (optional)
from langchain_core.runnables.graph import MermaidDrawMethod
try:
    img = multi_db_agent.get_graph().draw_mermaid_png(draw_method=MermaidDrawMethod.API)
    file_path = "agent_graph_with_memory.png"
    with open(file_path, "wb") as f:
        f.write(img)
    print(f"Graph visualization successful. Saved to {}")
except Exception as e:
    print(f"Could not display graph: {}")


# ## Interactive Chat with Session Management
def list_available_sessions(db_conn: sqlite3.Connection) -> list:
    """Uses the existing database connection to retrieve session IDs."""
    try:
        cursor = db_conn.cursor()
        cursor.execute("SELECT DISTINCT thread_id FROM checkpoints")
        sessions = [row[0] for row in cursor.fetchall()]
        return sessions
    except sqlite3.OperationalError:
        return []
    except Exception as e:
        print(f"An error occurred while listing sessions: {e}")
        return []


def run_interactive_chat(agent):
    console = Console()
    console.rule("[bold green]Starting Interactive SQL Agent[/bold green]")
    
    # Pass the global connection object to the listing function
    available_sessions = list_available_sessions(conn)
    conversation_id = None
    
    if not available_sessions:
        console.print("[yellow]No previous sessions found.[/yellow]")
    else:
        console.print("[bold]Available sessions:[/bold]")
        for i, session_id in enumerate(available_sessions):
            console.print(f"  {i + 1}. {session_id}")
    
    console.print("\nChoose a session number to continue, or enter a new name to start a new session.")
    choice = input("Your choice: ")
    try:
        choice_index = int(choice) - 1
        if 0 <= choice_index < len(available_sessions):
            conversation_id = available_sessions[choice_index]
            console.print(Panel(f"[green]Resuming session: {conversation_id}[/green]", expand=False))
        else:
            conversation_id = choice
            console.print(Panel(f"[yellow]Starting new session: {conversation_id}[/yellow]", expand=False))
    except ValueError:
        conversation_id = choice
        console.print(Panel(f"[yellow]Starting new session: {conversation_id}[/yellow]", expand=False))
    
    config = {"configurable": {"thread_id": conversation_id}}
    
    node_status_map = {
        "route_to_database": "1. Routing to Database",
        "call_get_schema": "2. Selecting Relevant Tables",
        "get_schema": "3. Reading Table Schemas",
        "generate_query": "4. Generating SQL Query",
        "check_query": "5. Validating SQL Query",
        "run_query": "6. Executing SQL Query",
        "__end__": "Finalizing Answer"
    }
    
    while True:
        try:
            question = input("\nYou: ")
            if question.lower() == 'exit':
                break
            
            inputs = {"messages": [HumanMessage(content=question)]}
            final_answer = None
            db_name_printed = False
            current_turn_messages = []
            
            with console.status("[bold blue]Processing...", spinner="dots") as status:
                for step in agent.stream(inputs, config=config):
                    node_name = list(step.keys())[0]
                    node_output = list(step.values())[0]
                    status_message = node_status_map.get(node_name, "Processing...")
                    status.update(f"[bold blue]{status_message}[/bold blue]")
                    
                    if node_name == "route_to_database" and not db_name_printed:
                        db_name = node_output.get("db_name")
                        if db_name:
                            # This print is now inside the node, so we can remove it here.
                            # console.print(Panel(f"[cyan]Selected:[/cyan] [bold]{}[/bold]", ...))
                            db_name_printed = True
                    
                    new_messages = node_output.get("messages", [])
                    if new_messages:
                        current_turn_messages.extend(new_messages)
                        last_msg = new_messages[-1]
                        
                        if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
                            tool_call = last_msg.tool_calls[0]
                            if tool_call['name'] == 'sql_db_schema':
                                tables = tool_call['args']['table_names']
                                console.print(Panel(f"[bold cyan]{tables}[/bold cyan]", title=f"[yellow]{node_status_map['call_get_schema']}[/yellow]", border_style="yellow"))
                            elif tool_call['name'] == 'sql_db_query':
                                query = tool_call['args']['query']
                                if node_name == 'generate_query':
                                    console.print(Panel(Syntax(query, "sql", theme="monokai", line_numbers=True, word_wrap=True),
                                                        title=f"[blue]{node_status_map['generate_query']}[/blue]",
                                                        border_style="blue"))
                                elif node_name == 'check_query':
                                    console.print(Panel(Syntax(query, "sql", theme="monokai", line_numbers=True, word_wrap=True),
                                                        title=f"[cyan]{node_status_map['check_query']}[/cyan]",
                                                        border_style="cyan"))
                        
                        elif isinstance(last_msg, ToolMessage):
                            calling_message = next((m for m in reversed(current_turn_messages[:-1]) if isinstance(m, AIMessage) and m.tool_calls and m.tool_calls[0]['id'] == last_msg.tool_call_id), None)
                            if calling_message:
                                called_tool_name = calling_message.tool_calls[0]['name']
                                content = str(last_msg.content)
                                if len(content) > 1500:
                                    content = content[:1500] + "\n... (result truncated)"
                                
                                if called_tool_name == 'sql_db_schema':
                                    console.print(Panel(content, title=f"[yellow]{node_status_map['get_schema']}[/yellow]", border_style="yellow"))
                                elif called_tool_name == 'sql_db_query':
                                    console.print(Panel(content, title=f"[magenta]{node_status_map['run_query']}[/magenta]", border_style="magenta"))
                        
                        elif isinstance(last_msg, AIMessage) and not last_msg.tool_calls:
                            final_answer = last_msg.content
            
            console.rule(f"[bold green]{node_status_map['__end__']}[/bold green]", style="green")
            if final_answer:
                if isinstance(final_answer, list) and final_answer and 'text' in final_answer[0]:
                     final_answer_text = final_answer[0]['text']
                else:
                     final_answer_text = str(final_answer)
                console.print(Panel(f"[green]{final_answer_text}[/green]"))
            else:
                console.print(Panel("[yellow]The agent finished without providing a final answer.[/yellow]"))
            # if final_answer:
            #     console.print(Panel(f"[green]{final_answer}[/green]", title="Agent Answer", border_style="green"))
            # else:
            #     console.print(Panel("[yellow]The agent finished without providing a final answer.[/yellow]"))
        
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Session interrupted. Exiting.[/yellow]")
            break
        except Exception as e:
            console.print(f"[bold red]An error occurred:[/bold red]")
            traceback.print_exc()


# Run the fully-featured interactive chat
try:
    run_interactive_chat(multi_db_agent)
finally:
    # It's good practice to close the connection when the application exits.
    conn.close()
    print("\nDatabase connection closed.")


