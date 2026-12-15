from langfuse import get_client
from dotenv import load_dotenv

load_dotenv()

langfuse = get_client()

system_prompt = langfuse.get_prompt(
    name="rag_app_system_prompot",
    type="text",
    label="latest"
)
print("Version:", system_prompt.version)
print("Prompt:", system_prompt.prompt)
print("Labels:", system_prompt.labels)
print("Config:", system_prompt.config)