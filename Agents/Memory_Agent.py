import os
from typing import TypedDict, List, Union
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()

class AgentState(TypedDict):
    messages: List[Union [HumanMessage, AIMessage]]


llm = ChatOpenAI(
    base_url="http://localhost:1234/v1", # Example for GPT-OSS-20b
    api_key="not-needed",
    model="openai/gpt-oss-20b" # The name of the model you are serving locally
)

def process (state: AgentState) -> AgentState:
    '''This node will solve the request for the input'''
    response = llm.invoke(state['messages'])
    print(type(response))
    state['messages'].append(AIMessage(content=response.content))

    print(f"\nAI: {response.content}")
    return state

graph = StateGraph(AgentState)
graph.add_node('process', process)
graph.add_edge(START, 'process')
graph.add_edge('process', END)
agent = graph.compile()

conversation_history = []

user_input = input('Enter: ')
while user_input != 'exit':
    conversation_history.append(HumanMessage(content=user_input))

    result = agent.invoke({'messages': conversation_history})

    print(result['messages'])
    conversation_history = result['messages']

    user_input = input('Enter: ')

with open ('logging.txt', 'w') as file:
    file.write('Your conversation Log: \n')
    for message in conversation_history:
        if isinstance(message, HumanMessage):
            file.write(f'You: {message.content}\n')
        elif isinstance(message, AIMessage):
            file.write(f'AI: {message.content}\n\n')
    file.write('End of Conversation')
     