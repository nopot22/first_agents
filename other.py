

from langchain_openai import ChatOpenAI

# Point to your local server's address
# The API key is often not required for local servers, but the field must be filled.
llm = ChatOpenAI(
    base_url="http://localhost:1234/v1", # Example for GPT-OSS-20b
    api_key="not-needed",
    model="openai/gpt-oss-20b" # The name of the model you are serving locally
)

# Now you can use this 'llm' object in your LangGraph code
# Example invocation
response = llm.invoke("Why is the sky blue?")
print(response.content)