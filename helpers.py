# helpers.py
import os

def setup_langsmith(api_key: str, project: str = "ollama-demo", tracing: bool = True):
    """
    Configure environment variables for LangSmith.
    Call this at the very start of your script.
    """
    if tracing:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
    else:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

    os.environ["LANGCHAIN_API_KEY"] = api_key
    os.environ["LANGCHAIN_PROJECT"] = project

    # Quick check
    print("[LangSmith Setup]")
    print(" TRACING:", os.getenv("LANGCHAIN_TRACING_V2"))
    print(" PROJECT:", os.getenv("LANGCHAIN_PROJECT"))
    print(" API_KEY present:", bool(os.getenv("LANGCHAIN_API_KEY")))
