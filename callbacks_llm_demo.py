# callbacks_ollama_demo.py
from time import perf_counter
from langchain_ollama import ChatOllama
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tools import Tool
from langchain import hub
from langchain.agents import create_react_agent, AgentExecutor

# ---------- Custom Callback Handler ----------
class MyPrintCallback(BaseCallbackHandler):
    """Logs key events + streams tokens; also measures latency."""
    def __init__(self):
        self.t0 = None

    # Chain-level
    def on_chain_start(self, serialized, inputs, **kwargs):
        print("\n[ChainStart] ->", serialized.get("id") or serialized.get("name") or "chain")
        print("Inputs:", inputs)
        self.t0 = perf_counter()

    def on_chain_end(self, outputs, **kwargs):
        dt = perf_counter() - (self.t0 or perf_counter())
        print("[ChainEnd] Duration: %.3fs" % dt)
        print("Outputs:", outputs)

    # LLM-level
    def on_llm_start(self, serialized, prompts, **kwargs):
        print("\n[LLMStart] ->", serialized.get("id") or serialized.get("name") or "llm")
        print("Prompt:\n", prompts[0][:500])

    def on_llm_new_token(self, token, **kwargs):
        # Stream tokens as they arrive (no newline)
        print(token, end="", flush=True)

    def on_llm_end(self, response, **kwargs):
        print("\n[LLMEnd]")

    # Agent / Tools (ReAct)
    def on_agent_action(self, action, **kwargs):
        print("\n[AgentAction]")
        print(" tool:", action.tool)
        print(" input:", action.tool_input)
        print("--- log ---\n", action.log)

    def on_tool_start(self, serialized, input_str, **kwargs):
        print("[ToolStart]", serialized.get("name"), "->", input_str)

    def on_tool_end(self, output, **kwargs):
        print("[ToolEnd] Output:", output)

    def on_agent_finish(self, finish, **kwargs):
        print("\n[AgentFinish]")
        print(" return_values:", finish.return_values)
        print(" log:\n", finish.log)

# ---------- Tiny Tools for the Agent ----------
def _calc(expr: str) -> str:
    try:
        import re
        if not re.fullmatch(r"[0-9+\-*/().\s]+", expr):
            return "Only simple arithmetic supported."
        return str(eval(expr, {"__builtins__": {}}))
    except Exception as e:
        return f"Calc error: {e}"

KB = {
    "langchain": "LangChain helps build LLM apps: prompts, chains, agents, memory, tools, integrations.",
    "ollama": "Ollama runs LLMs locally via a simple REST & Python API.",
}
def _lookup(query: str) -> str:
    q = query.lower()
    hits = [v for k, v in KB.items() if k in q]
    return hits[0] if hits else "No result."

TOOLS = [
    Tool(name="calculator", func=_calc, description="Do arithmetic like '23*19 + 7'."),
    Tool(name="lookup", func=_lookup, description="Lookup short fact about 'langchain' or 'ollama'."),
]

# ---------- LLM (Ollama) ----------
# Keep temperature 0 for reliable ReAct formatting
llm = ChatOllama(model="llama3.1:8b", temperature=0)

# ---------- 1) Plain LLM call with callbacks ----------
def plain_llm_demo():
    print("\n=== Plain LLM Demo ===")
    handler = MyPrintCallback()
    # Attach callbacks via config
    out = llm.invoke(
        "In one sentence, what is LangChain?",
        config={"callbacks": [handler]}
    )
    print("\n\n[Plain LLM Output]\n", out.content)

# ---------- 2) ReAct Agent with callbacks ----------
def agent_demo():
    print("\n=== ReAct Agent Demo ===")
    handler = MyPrintCallback()

    # ReAct prompt from LangChain Hub (you can also write your own PromptTemplate)
    prompt = hub.pull("hwchase17/react")

    agent = create_react_agent(llm=llm, tools=TOOLS, prompt=prompt)
    exec_ = AgentExecutor(
        agent=agent,
        tools=TOOLS,
        verbose=True,                    # prints ReAct trace
        handle_parsing_errors=True,
        return_intermediate_steps=True
    )

    q = "What is 23*19? Then give one short line about Ollama."
    result = exec_.invoke({"input": q}, config={"callbacks": [handler]})

    print("\n=== FINAL OUTPUT ===")
    print(result["output"])

    print("\n=== INTERMEDIATE STEPS (programmatic) ===")
    for i, (action, observation) in enumerate(result["intermediate_steps"], 1):
        print(f"Step {i}: tool={action.tool} input={action.tool_input!r} | obs={observation!r}")

if __name__ == "__main__":
    plain_llm_demo()
    agent_demo()
