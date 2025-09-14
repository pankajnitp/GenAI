# agent_react_demo.py
from langchain_ollama import ChatOllama
from langchain.agents import AgentExecutor, create_react_agent
from langchain import hub
from tools import TOOLS

# 1) LLM (Ollama chat model)
llm = ChatOllama(model="llama3.1:8b", temperature=0)

# --- Prompt (ReAct-style template from LangChain Hub) ---
prompt = hub.pull("hwchase17/react")

# 2) Build a ReAct-style agent over the tools
agent = create_react_agent(llm, TOOLS, prompt)

# 3) Wrap in an executor; verbose=True prints the ReAct trace
agent_executor = AgentExecutor(
    agent=agent,
    tools=TOOLS,
    verbose=True,
    handle_parsing_errors=True,
    return_intermediate_steps=True  # <-- so we can inspect AgentAction/AgentFinish later
)

# 4) Ask something that forces tool-use (math + fact lookup)
q = "What is 23*19? Then tell me in one short line what LangChain is."

result = agent_executor.invoke({"input": q})

print("\n=== FINAL OUTPUT ===")
print(result["output"])

print("\n=== INTERMEDIATE STEPS ===")
# Each step is (AgentAction, observation)
for i, (action, observation) in enumerate(result["intermediate_steps"], 1):
    print(f"\nStep {i} - AgentAction:")
    print(f"  tool: {action.tool}")
    print(f"  tool_input: {action.tool_input!r}")
    print("  --- log ---")
    print(action.log)
    print("Observation:")
    print(observation)
