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

from langchain_core.output_parsers import StrOutputParser


load_dotenv()
# Define paths relative to the repository root, not the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "processed"
VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"

# create the llm and embedding model
llm = ChatOpenAI(model="gpt-5.4-mini", temperature=0.0)
embedder = OpenAIEmbeddings(model="text-embedding-3-small",dimensions=1024)

chunk_size=300
chunk_overlap=30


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
        encoding_name="o200k_base",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = text_splitter.split_documents(docs)

    # Add the chunks to the persistent vector store.
    vectorstore = load_knwledege()
    vectorstore.add_documents(chunks)
    return vectorstore


def load_knwledege() -> Chroma:
    vectorstore = Chroma(
        collection_name="rag_demo",
        embedding_function=embedder,
        persist_directory=VECTOR_STORE_DIR.as_posix(),
    )
    return vectorstore
if VECTOR_STORE_DIR.exists() and VECTOR_STORE_DIR.is_dir():
    vectorstore = load_knwledege()
else:
    vectorstore = upsert_documents(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

# create the retriever from the vector store
vectorstore = upsert_documents(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
retriever = vectorstore.as_retriever(search_type="similarity", 
                                     search_kwargs={"k": 3})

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
            ("system", "You are a helpful assistant that answers questions based on the provided contextonly. "
            "If the context does not contain the answer, say 'I don't know'.Do not make up an answer."),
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