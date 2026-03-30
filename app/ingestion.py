import os

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
import chromadb

from dotenv import load_dotenv

load_dotenv(override=True)
model_llm = os.getenv("MODEL_OLLAMA")

def ingest():

    # Initialize the loader
    loader = DirectoryLoader(
        path='data/', 
        glob="**/*.pdf", 
        loader_cls=PyPDFLoader,
        show_progress=True,
        silent_errors=True
    )

    docs = loader.load()
    print(f"Loaded {len(docs)} PDF pages.")

    print("splitting...")
    # Initialize the splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=100,
        length_function=len,
        is_separator_regex=False,
    )

    # Split the loaded PDF documents
    chunks = text_splitter.split_documents(docs)

    print(f"Created {len(chunks)} chunks from {len(docs)} PDF pages.")

    # Initialize Ollama Embeddings with Nomic
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # Connect to the Docker container via HTTP
    client = chromadb.HttpClient(host='localhost', port=8000)

    # Initialize the Vector Store
    # If you stop the Docker container, this collection will vanish
    vector_db = Chroma(
        client=client,
        collection_name="temp_rag_qna",
        embedding_function=embeddings
    )

    # Add your chunks (from the DirectoryLoader step)
    vector_db.add_documents(documents=chunks)

    print("Data loaded into Docker.")


if __name__ == "__main__":
    print("Ingesting...")
    ingest()
    print("finish")