# demo_with_helper.py
from helpers import setup_langsmith
from langsmith import Client
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# 1) Setup LangSmith before using LangChain
setup_langsmith(api_key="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", project="ollama-demo")

# 2) Optional: verify key works
client = Client()
#print("Whoami:", client.whoami())

# 3) Run a LangChain chain with Ollama
llm = ChatOllama(model="llama3.1:8b", temperature=0)
prompt = PromptTemplate.from_template("Summarize {topic} in one sentence.")
chain = LLMChain(llm=llm, prompt=prompt)

result = chain.run({"topic": "India"})
print("Output:", result)
