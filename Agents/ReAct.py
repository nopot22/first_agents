from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage #Foundational class for all message types in LangGraph
from langchain_core.messages import ToolMessage #Passes data back to LLM after it calls a tool such as the content and the tool_call_id
from langchain_core.messages import SystemMessage #Message for providing instructions to the LLM
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

load_dotenv()

#annotated - provides addtional context without affecting the type itself
#email = Annotated[str, 'This has to be a valid email format']
#print(email.__metadata__) # Prints out the annotation

#sequence - To auto handle the state updates for sequences such as by adding new messages to a chat history

#add_messages is a reducer function
#rule that controls how upadtes from nodes are combined with the existing state.
#Tells us how to merge new data into the current state
#without a reducer, updates would have replaced the existing value entirely

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages] #add_messages appends the messages, Sequence[BaseMessage] is the data type


@tool
def add(a: int, b: int):
    '''This is an addition function that adds two numbers together''' # This is necessary
    return a + b

@tool
def subtract(a: int, b: int):
    '''This is a subtaction function that subtracts two numbers from one another'''
    return a - b

@tool
def multiply(a: int, b: int):
    '''This is a multiplication function that multiplies two numbers'''
    return a * b

@tool
def divide(a: int, b: int):
    '''This is a division function that divides two numbers'''
    if b != 0:
        return a / b
    return None

tools = [add, subtract, multiply, divide]

model = ChatOpenAI(
    base_url="http://localhost:1234/v1", # Example for GPT-OSS-20b
    api_key="not-needed",
    model="mistralai/mistral-nemo-instruct-2407" # The name of the model you are serving locally
).bind_tools(tools) #gives the model access to your tools


def model_call(state:AgentState) -> AgentState:
    system_prompt = SystemMessage(content='You are my AI assistant, please answer my query to the best of your abilities. Use the Add function, when prompted to.')
    response = model.invoke([system_prompt] + state["messages"])
    return {'messages': [response]}


def should_continue(state:AgentState):
    messages = state['messages']
    last_message = messages[-1]
    if not last_message.tool_calls:
        return "end"
    else:
        return "continue"
    
graph = StateGraph(AgentState)
graph.add_node('our_agent', model_call)

tool_node = ToolNode(tools=tools)
graph.add_node('tools', tool_node)

graph.set_entry_point('our_agent')

graph.add_conditional_edges(
    'our_agent',
    should_continue,
    {
        'continue':'tools',
        'end':END,
    },
)

graph.add_edge('tools', 'our_agent')


app = graph.compile()

def print_stream(stream):
    for s in stream:
        message = s['messages'][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()

inputs = {'messages':[("user", "Add 40 + 12 and then multiply the result by 6")]}
print_stream(app.stream(inputs, stream_mode='values'))