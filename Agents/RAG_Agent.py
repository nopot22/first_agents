from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv
import os
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage 
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode


llm = ChatOpenAI(
    base_url="http://localhost:1234/v1", # Example for GPT-OSS-20b
    api_key="not-needed",
    model="mistralai/mistral-nemo-instruct-2407", # The name of the model you are serving locally
     temperature=0 #minimize hallucinations, makes it more deterministic
)

#has to be compatabile with the llm
model_name = "BAAI/bge-small-en-v1.5"
model_kwargs = {"device": "cpu"} # Use "cuda" if you have a GPU
encode_kwargs = {"normalize_embeddings": True} # Recommended for BGE models

embeddings = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)

pdf_path = "Stock_Market_Performance_2024.pdf"

if not os.path.exists(pdf_path): #Safety measure if path doesn't exist
    raise FileNotFoundError(f"PDF file not found: {pdf_path}")

pdf_loader = PyPDFLoader(pdf_path) #loads the pdf

try: #checks if PDF is there
    pages = pdf_loader.load()
    print(f"PDF has been loaded and has {len(pages)} pages")
except Exception as e:
    print(f'Error loading PDF: {e}')
    raise

#Chunking Process
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

pages_split = text_splitter.split_documents(pages) #Apply to pages

persist_directory = r'H:\My Drive\VScode tester\LangGraph\Agents'
collection_name = 'stock_market'

if not os.path.exists(persist_directory):#if the persist_directory doesn't exist yet
    os.makedirs(persist_directory)

try:#Here is where the chroma database using our embeddings model
    vectorstore = Chroma.from_documents(
        documents=pages_split,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name
    )
    print(f"Created ChromaDB vector store!")

except Exception as e:
    print(f'Error setting up ChromaDB:P {str(e)}')
    raise

#Creating the retriever
retriever = vectorstore.as_retriever(
    search_types='similarity',
    search_kwargs={'k': 5} #K is the number of chunks to return
)

@tool
def retriever_tool(query: str) -> str:
    '''Tool searches and returns the information fromt he Stock Market performance 2024 document'''

    docs = retriever.invoke(query)

    if not docs:
        return 'I found no relevant information in the Stock Market Performance 2024 document.'
    
    results = []
    for i, doc in enumerate(docs):
        results.append(f'Document {i+1}:\n{doc.page_content}')
    
    return '\n\n'.join(results)

tools = [retriever_tool]

llm = llm.bind_tools(tools)

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

def should_continue(state: AgentState):
    '''Check if the last message contains tool calls'''
    result = state['messages'][-1] #get the last message
    # Corrected attribute from 'tools_calls' to 'tool_calls'
    return hasattr(result, 'tool_calls') and len(result.tool_calls) > 0

system_prompt = """
You are an intelligent AI assistant who answers questions about Stock Market Performance in 2024 based on the PDF document loaded into your knowledge base.
Use the retriever tool available to answer questions about the stock market performance data. You can make multiple calls if needed.
If you need to look up some information before asking a follow up question, you are allowed to do that!
Please always cite the specific parts of the documents you use in your answers.
"""

tools_dict = {our_tool.name: our_tool for our_tool in tools} #Creating a dictionary for our tools

#LLM Agent
def call_llm(state: AgentState):
    '''Function to call the LLM with the current state.'''
    messages = list(state['messages'])
    messages = [SystemMessage(content=system_prompt)] + messages
    message = llm.invoke(messages)
    return{'messages': [message]}

#Retriever Agent
def take_action(state: AgentState) -> AgentState:
    """Execute tool calls from the LLM's response."""

    tool_calls = state['messages'][-1].tool_calls
    results = []
    for t in tool_calls:
        print(f"Calling Tool: {t['name']} with query: {t['args'].get('query', 'No query provided')}")
        
        if not t['name'] in tools_dict: # Checks if a valid tool is present
            print(f"\nTool: {t['name']} does not exist.")
            result = "Incorrect Tool Name, Please Retry and Select tool from List of Available tools."
        
        else:
            result = tools_dict[t['name']].invoke(t['args'].get('query', ''))
            print(f"Result length: {len(str(result))}")
            

        # Appends the Tool Message
        results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))

    print("Tools Execution Complete. Back to the model!")
    return {'messages': results}

graph = StateGraph(AgentState)
graph.add_node('llm', call_llm)
graph.add_node('retriever_agent', take_action)

graph.add_conditional_edges(
    'llm',
    should_continue,
    {True: 'retriever_agent', False: END}
)
graph.add_edge('retriever_agent', 'llm')
graph.set_entry_point('llm')

rag_agent = graph.compile()

def running_agent():
    print("\n=== RAG AGENT===")
    
    while True:
        user_input = input("\nWhat is your question: ")
        if user_input.lower() in ['exit', 'quit']:
            break
            
        messages = [HumanMessage(content=user_input)] # converts back to a HumanMessage type

        result = rag_agent.invoke({"messages": messages})
        
        print("\n=== ANSWER ===")
        print(result['messages'][-1].content)


running_agent()