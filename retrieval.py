import chromadb
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI

load_dotenv()





def get_collection():
    client = chromadb.PersistentClient(path="./chroma_db")

    collection = client.get_collection(
        name="novatech",
        embedding_function=None
    )

    return collection





def retrieve_context(question, collection):
    embedding_model = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    query_embedding = embedding_model.embed_query(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        include=["documents", "metadatas", "distances"]
    )

    return results





def build_prompt(question, results):
    context = "\n\n".join(results["documents"][0])

    prompt = f"""
You are a customer support assistant for NovaTech.

Answer the user's question using only the provided context.
If the answer is not available in the context,
say you do not have enough information.

Context:
{context}

Question:
{question}
"""

    return prompt






def generate_response(prompt):
    llm = ChatOpenAI(
        model="gpt-5.4-mini"
    )

    response = llm.invoke(prompt)

    return response.content



def rewrite_query(question, history):
    if not history:
        return question

    llm = ChatOpenAI(
        model="gpt-5.4-mini"
    )

    history_text = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in history
    )

    prompt = f"""
Rewrite the current question into a standalone question
using the conversation history.

Preserve the user's original intention.
Do not answer the question.
Return only the rewritten question.

Conversation history:
{history_text}

Current question:
{question}
"""

    response = llm.invoke(prompt)

    return response.content



def extract_sources(results):
    sources = []

    for metadata in results["metadatas"][0]:
        source = metadata["source"]

        if source not in sources:
            sources.append(source)

    return sources



def main():
    load_dotenv()

    collection = get_collection()

    history = []

    while True:
        question = input("\nAsk a question: ")

        if question.lower().strip() == "exit":
            break

        rewritten_question = rewrite_query(question, history)

        results = retrieve_context(rewritten_question, collection)

        sources = extract_sources(results)

        print("Sources:", sources)

        prompt = build_prompt(rewritten_question, results)

        answer = generate_response(prompt)

        print(f"\nAnswer: {answer}")

        history.append({
            "role": "user",
            "content": question
        })

        history.append({
            "role": "assistant",
            "content": answer
        })


if __name__ == "__main__":
    main()