from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

load_dotenv()

# Connect to Groq and load LLaMA 3.3 70B
llm = ChatGroq(model="llama-3.3-70b-versatile")

# Send a simple message
response = llm.invoke([HumanMessage(content="Say hello in one sentence.")])

print(response.content)