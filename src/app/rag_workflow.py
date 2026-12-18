from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_openai import ChatOpenAI,OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma
from  pathlib import Path
from dotenv import load_dotenv
from langgraph.graph import StateGraph,START,END
from typing import Literal,TypedDict
from src.config.parameter_config import params_config

from langchain_core.output_parsers import StrOutputParser
from langfuse import get_client

load_dotenv()

langfuse = get_client()
app_params = params_config.rag_app

system_prompt = langfuse.get_prompt(
    name="rag_app_system_prompt",
    type="text",
    label="latest"
)
# Define paths relative to the repository root, not the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "processed"
VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"

# create the llm and embedding model
llm = ChatOpenAI(model=app_params.llm, temperature=0.0)
embedder = OpenAIEmbeddings(model=app_params.embedding_model,dimensions=app_params.embedding_dimensions)


def upsert_documents(chunk_size: int, chunk_overlap: int) -> Chroma:
    # load the documents from the directory
    loader = DirectoryLoader(
        path=TRANSCRIPTS_DIR.as_posix(),
        loader_cls=TextLoader,
        show_progress=True,
    )
    docs = loader.load()

    # chunk the documents into smaller pieces
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=app_params.tokenizer_encoding,
        chunk_size=app_params.chunk_size,
        chunk_overlap=app_params.chunk_overlap,
    )
    chunks = text_splitter.split_documents(docs)

    # Add the chunks to the persistent vector store.
    vectorstore = load_knwledege()
    vectorstore.add_documents(chunks)
    return vectorstore


def load_knwledege() -> Chroma:
    vectorstore = Chroma(
        collection_name=app_params.collection_name,
        embedding_function=embedder,
        persist_directory=VECTOR_STORE_DIR.as_posix(),
    )
    return vectorstore
if VECTOR_STORE_DIR.exists() and VECTOR_STORE_DIR.is_dir():
    vectorstore = load_knwledege()
else:
    vectorstore = upsert_documents(chunk_size=app_params.chunk_size, chunk_overlap=app_params.chunk_overlap)

# create the retriever from the vector store
vectorstore = upsert_documents(chunk_size=app_params.chunk_size, chunk_overlap=app_params.chunk_overlap)
retriever = vectorstore.as_retriever(search_type=app_params.search_type, 
                                     search_kwargs={"k": app_params.k})

class RAGState(TypedDict):
    query: str
    retrieved_docs: list[Document]
    context: str
    prompt:ChatPromptTemplate
    response: str

#defines the nodes in the graph
def retieve_docs(state:RAGState) -> dict:
    query = state["query"]
    retieved_docs = retriever.invoke(query)

    context = "".join([doc.page_content for doc in retieved_docs])
    
    return {"retrieved_docs": retieved_docs, 
            "context": context}
def argumentation(state: RAGState) -> dict:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt.prompt),
            ("human", "Context: {context}\n\nQuestion: {query}\n\nAnswer:")
        ]
    )
    return {"prompt": prompt}


def generate_response(state: RAGState) -> dict:
    prompt = state["prompt"]
    query = state["query"]
    context = state["context"]
    rag_chain = prompt | llm | StrOutputParser()
    response = rag_chain.invoke({"context": context, "query": query})
    return {"response": response} 
#create the graph 
graph = StateGraph(RAGState)

graph.add_node("retrieve_docs", retieve_docs)
graph.add_node("argumentation", argumentation)
graph.add_node("generate_response", generate_response)

graph.add_edge(START, "retrieve_docs")
graph.add_edge("retrieve_docs", "argumentation")
graph.add_edge("argumentation", "generate_response")
graph.add_edge("generate_response", END)

graph = graph.compile()