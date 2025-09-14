# tools.py
from langchain_core.tools import Tool

# A tiny calculator
def _calc(expr: str) -> str:
    try:
        import re
        if not re.fullmatch(r"[0-9+\-*/().\s]+", expr):
            return "Only simple arithmetic is supported."
        return str(eval(expr, {"__builtins__": {}}))
    except Exception as e:
        return f"Calc error: {e}"

# A tiny lookup database
KB = {
    "langchain": "LangChain is a library to build LLM-powered apps with chains, tools, agents, and memory.",
    "ollama": "Ollama runs LLMs locally and exposes a simple HTTP and Python API."
}
def _lookup(query: str) -> str:
    query = query.lower()
    hits = [v for k, v in KB.items() if k in query]
    return hits[0] if hits else "No result."

calculator = Tool(
    name="calculator",
    func=_calc,
    description="Do basic arithmetic. Input must be a math expression like '23*19 + 7'."
)

lookup = Tool(
    name="lookup",
    func=_lookup,
    description="Look up a short fact from a tiny KB. Input is a short query."
)

TOOLS = [calculator, lookup]
