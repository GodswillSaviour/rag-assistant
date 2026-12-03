from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
import chromadb




def load_documents():
    documents = []

    for file in Path("knowledge-base").rglob("*.md"):
        document = Document(
            page_content=file.read_text(encoding="utf-8"),
            metadata={"source": str(file)}
        )

        documents.append(document)

    return documents

def chunk_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=30
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


def generate_embeddings(chunks):
    load_dotenv()

    embedding_model = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    texts = [chunk.page_content for chunk in chunks]

    embeddings = embedding_model.embed_documents(texts)

    return embeddings


def store_embeddings(chunks, embeddings):
    client = chromadb.PersistentClient(path="./chroma_db")

    collection = client.get_or_create_collection(
        name="novatech",
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}}
    )

    collection.upsert(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=[chunk.page_content for chunk in chunks],
        embeddings=embeddings,
        metadatas=[chunk.metadata for chunk in chunks]
    )

    return collection




def main():
    documents = load_documents()
    chunks = chunk_documents(documents)
    embeddings = generate_embeddings(chunks)
    collection = store_embeddings(chunks, embeddings)

    print(f"Loaded {len(documents)} documents")
    print(f"Created {len(chunks)} chunks")
    print(f"Generated {len(embeddings)} embeddings")
    print(f"Stored {collection.count()} records in ChromaDB")


if __name__ == "__main__":
    main()