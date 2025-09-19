#Does not work

from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage 
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

load_dotenv()

#This is the global varialbe to store document content
document_content = ''

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

@tool
def update(content: str) ->  str:
    '''Updates the document with the provided content'''
    global document_content
    document_content = content
    return f'Document has been updated successfully! The current content is: \n{document_content}'

@tool
def save(filename: str) -> str:
    '''Save the current document to the text file and finish the process
    
    Args:
        filename: Name for the text file.
    '''
    if not filename.endswith('.txt'):
        filename = f'{filename}.txt'

    try:
        with open(filename, 'w') as file:
            file.write(document_content)
        print(f'\n Document has been saved to: {filename}')
        return f'Document has been saved successfully to "{filename}".'
    except Exception as e:
        return f"Error saving document: {str(e)}"
    
tools = [update, save]

model = ChatOpenAI(
    base_url="http://localhost:1234/v1", # Example for GPT-OSS-20b
    api_key="not-needed",
    model="mistralai/mistral-nemo-instruct-2407" # The name of the model you are serving locally
).bind_tools(tools) #gives the model access to your tools

def our_agent(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(content=f'''
    You are Drafter, a helpful writing assistant. You are going to hlep the user update and modify documents.
                                  
    - If the user wants to update or modify the content use the 'update' tool with the complete updated content.
    - If the user wants to save and finish, you need to user the 'save' tool. 
    - Make sure to always show the current document state after modifications. 
    The current document content is:{document_content }

    ''')

    if not state['messages']:
        user_input = "I'm ready to help you update a document. What would you like to create?"
        user_message = HumanMessage(content=user_input)

    else:
        user_input = input('\nWhat would you like to do with the document?')
        print(f'\nUSER: {user_input}')
        user_message = HumanMessage(content=user_input)

    all_messages = [system_prompt] + list(state['messages']) + [user_message]

    response = model.invoke(all_messages)

    print(f'\nAI: {response.content}')
    if hasattr(response, 'tool_calls') and response.tool_calls:
        print(f'USING TOOLS: {[tc['name'] for tc in response.tool_calls]}')

    return {'messages': list(state['messages']) + [user_message, response]}

def should_continue(state: AgentState) -> str:
    '''Determine if we should continue or end the conversation'''

    messages = state['messages']

    if not messages:
        return 'continue'
    
    #This looks for the most recent tool message...
    for message in reversed(messages):
        # and checks if this is a toolMessage resulting from save
        if(isinstance(messages, ToolMessage) and
           'saved' in message.content.lower() and
           'document' in message.content.lower()):
            return 'end'
        
    return 'continue'

def print_message(messages):
    '''Function I made to print the messages in a more readable format'''
    if not messages:
        return
    
    for message in messages[-3:]:
        if isinstance(message, ToolMessage):
            print(f'\n TOOL RESULT: {message.content}')

graph = StateGraph(AgentState)

graph.add_node('agent', our_agent)
graph.add_node('tools', ToolNode(tools))

graph.set_entry_point('agent')

graph.add_edge('agent', 'tools')

graph.add_conditional_edges(
    'tools',
    should_continue,
    {
        'continue': 'agent',
        'end': END,
    },
)

app = graph.compile()

def run_document_agent():
    print('\n ===== DRAFTER =====')

    state = {'messages': []}
    for step in app.stream(state, stream_mode='values'):
        if 'messages' in step:
            print_message(step['messages'])

    print('\n ===== DRAFTER FINISHED =====')

if __name__ =="__main__":
    run_document_agent()