import autogen
from autogen import AssistantAgent

# This is a simple example of how to use the AssistantAgent class with the Llama model.
# Setup API key. Add your own API key to config file or environment variable
config_list = [
    {
        "model": "llama3.1:8b",
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",
    },
]

pankaj = AssistantAgent(
    name="Pankaj",
    max_consecutive_auto_reply=3,
    system_message="You are Pankaj, should act as a rational and calm thinker. Your goal is to neutrally frame the issue"
    "Avoid taking a hard stance yourself; focus on structure, logic. Use only 1 sentence in a reply.",
    llm_config={
        "config_list": config_list,
        "temperature": 0.5,
    },
)

anmol = AssistantAgent(
    name="Anmol",
    max_consecutive_auto_reply=3,
    system_message="You are Anmol, a science expert who argues against reservation policies in India."
    "ground your points in data driven reasoning, be respectful and firm. Use only 1 sentence in a reply.",
    llm_config={
        "config_list": config_list,
        "temperature": 0.5,
    },
)

manraj = AssistantAgent(
    name="Manraj",
    max_consecutive_auto_reply=3,
    system_message="You are Manraj, a philosopher who supports reservation in India."
    "use ethical frameworks justice as fairness, historical redress, equality of opportunity to justify reservation",
    llm_config={
        "config_list": config_list,
        "temperature": 1,
    },
)

kickoff = (
    "The reservation system in India is failing our country, what do you think?"
)

res = anmol.initiate_chat(pankaj, message=kickoff)

print(res)
