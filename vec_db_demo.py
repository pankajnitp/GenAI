# ollama pull llama3.1:8b
from langchain_community.chat_models import ChatOllama
from langchain.prompts import ChatPromptTemplate

llm = ChatOllama(model="llama3.1:8b", temperature=0)

# Simple RAG: retrieve + stuff into a prompt template
from langchain.chains import RetrievalQA
retriever = vectordb.as_retriever(search_kwargs={"k": 4})

prompt = ChatPromptTemplate.from_template(
    "Use the context to answer.\n\nContext:\n{context}\n\nQuestion: {question}"
)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",          # for simple demos; consider map_reduce for very long context
    retriever=retriever,
    chain_type_kwargs={"prompt": prompt}
)

print(qa.run("What are the key points in the PDFs?"))
