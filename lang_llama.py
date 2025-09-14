from langchain_ollama import OllamaLLM
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# 1. Define model
llm = OllamaLLM(model="llama3.1:8b")

# 2. Prompt template with variable slot
prompt = PromptTemplate.from_template(
    "Summarize this text into one sentence:\n\n{text}"
)

# 3. Chain: prompt + model
chain = LLMChain(llm=llm, prompt=prompt)

# 4. Run chain with structured input
text = """
LangChain is a framework that makes it easier to build applications
with large language models by providing tools for prompt management,
chaining calls, integrating with external data, and adding memory.
"""

print("LangChain output:", chain.run({"text": text}))
