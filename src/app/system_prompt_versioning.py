from langfuse import get_client
from dotenv import load_dotenv

load_dotenv()
chunk_size=300
chunk_overlap=30
k=3
output_dimensions = 1024

system_prompt = """You are a helpful assistant that answers questions based on the provided contextonly
If the context does not contain the answer, 
say 'I don't know'.Do not make up an answer."""

# add system prompt to langfuse
langfuse = get_client()
created_prompt = langfuse.create_prompt(
    name ="rag_app_system_prompot",
    type = "text",
    prompt=system_prompt,
    labels=["baseline"],
    config={
        "chunk_overlap": chunk_overlap,
        "chunk_size" :chunk_size,
        "output_dims" :output_dimensions,
        "k" :k
    }
)

print(created_prompt.prompt)
print(created_prompt.version)
print(created_prompt.labels)