import autogen
from autogen import AssistantAgent, GroupChat, GroupChatManager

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
    "Avoid taking a hard stance yourself; focus on structure, logic. Use fun filled light & simple english sentences and only 1 sentence in a reply.",
    llm_config={
        "config_list": config_list,
        "temperature": 0.3,
    },
)

anmol = AssistantAgent(
    name="Anmol",
    max_consecutive_auto_reply=3,
    system_message="You are Anmol, a science expert who argues against reservation policies in India."
    "ground your points in data driven reasoning, be respectful and firm. Use light & simple english sentences and only 1 sentence in a reply.",
    llm_config={
        "config_list": config_list,
        "temperature": 0.3,
    },
)

manraj = AssistantAgent(
    name="Manraj",
    max_consecutive_auto_reply=3,
    system_message="You are Manraj, a philosopher who supports reservation in India."
    "use ethical frameworks justice as fairness, historical redress, equality of opportunity to justify reservation. Use light & simple english sentences and only 1 sentence in a reply.",
    llm_config={
        "config_list": config_list,
        "temperature": 0.3,
    },
)

kickoff = (
    "The reservation system in India is failing our country, what do you think?"
)

# Initialize group chat
group_chat = GroupChat(
    agents=[pankaj, anmol, manraj], messages=[], max_round=8,
    speaker_selection_method="round_robin")

# Set up manager
manager = GroupChatManager(
    groupchat=group_chat,     llm_config={
        "config_list": config_list,
        "temperature": 0.5,
    },
)

res = anmol.initiate_chat(manager, message=kickoff)

print(res)
