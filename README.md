
# NovaTech RAG Assistant

A conversational Retrieval-Augmented Generation (RAG) application designed to provide accurate, context-aware customer support using a business-specific knowledge base.

The application combines semantic search, vector embeddings, conversational query rewriting, LLM-powered response generation and an automated evaluation pipeline.

## Features

- Document ingestion and recursive text chunking
- Vector embedding generation and persistent storage
- Semantic search using cosine distance
- Conversational history and standalone query rewriting
- Context-grounded response generation
- FastAPI backend with request validation and error handling
- Interactive Gradio chatbot interface
- Source document tracking
- Automated retrieval and generation evaluation
- Response latency measurement

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | Document processing and LLM integration |
| OpenAI | Embedding and language models |
| ChromaDB | Vector storage and semantic retrieval |
| FastAPI | Backend API development |
| Pydantic | Data validation |
| Gradio | Interactive chatbot interface |
| Uvicorn | ASGI server |
| Requests | HTTP communication |
| uv | Dependency and environment management |

## Architecture

The application follows a modular backend architecture with a separate client interface and a conversational RAG pipeline.

### Indexing Pipeline

```mermaid
flowchart TD
    A[Knowledge Base] --> B[Document Loading]
    B --> C[Text Chunking]
    C --> D[Embedding Model]
    D --> E[ChromaDB]
```

### Retrieval and Generation Pipeline

```mermaid
flowchart TD
    A[User Question] --> B[Gradio Interface]
    B --> C[FastAPI Backend]
    C --> D[Conversational Query Rewriting]
    D --> E[Query Embedding]
    E --> F[ChromaDB Retrieval]
    F --> G[Context Augmentation]
    G --> H[Large Language Model]
    H --> I[Generated Answer and Retrieved Sources]
    I --> B
```

## Models

- Embedding model: `text-embedding-3-small`
- Language model: `gpt-5.4-mini`
- Embedding dimensions: 1536
- Chunk size: 200 characters
- Chunk overlap: 30 characters
- Top-K retrieval: 3 chunks

## Project Structure

```text
rag-assistant/
├── knowledge-base/
│   ├── company.md
│   ├── products.md
│   ├── refund_policy.md
│   └── delivery_policy.md
├── main.py
├── retrieval.py
├── api.py
├── frontend.py
├── evaluation.py
├── .env.example
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

## Installation and Setup

### 1. Requirements

- Python 3.12 or later
- uv package manager
- OpenAI API key

### 2. Install dependencies

```bash
uv sync --locked
```

### 3. Configure environment variables

Create a `.env` file using `.env.example` as a template.

```env
OPENAI_API_KEY=your_openai_api_key_here
```

### 4. Build the vector database

```bash
uv run python main.py
```

This loads the knowledge base, splits documents into chunks, generates embeddings and stores them in ChromaDB.

### 5. Start the backend

```bash
uv run uvicorn api:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

### 6. Start the frontend

Open another terminal and run:

```bash
uv run python frontend.py
```

Chatbot interface:

http://127.0.0.1:7860

## Evaluation Framework

The application includes a custom automated evaluation pipeline that measures retrieval quality, generation quality and response latency.

### Retrieval Metrics

| Metric | Result |
|---|---:|
| Mean Precision | 53.33% |
| Mean Recall | 100% |
| Mean Reciprocal Rank | 1.0000 |

### Generation Metrics

| Metric | Result |
|---|---:|
| Mean Answer Correctness | 100% |
| Mean Faithfulness | 100% |
| Mean Answer Relevance | 100% |

### Performance Metrics

| Metric | Result |
|---|---:|
| Mean Retrieval Latency | 1.20s |
| Mean Generation Latency | 1.45s |
| Mean Total Latency | 2.64s |
| Fastest Response | 1.79s |
| Slowest Response | 5.22s |

The evaluation was conducted using five ground-truth questions across four knowledge base documents containing eight indexed chunks.

Retrieval metrics are calculated at the document-source level. Answer correctness uses substring matching, while faithfulness and answer relevance use an LLM-as-a-Judge approach.

The unified evaluation pipeline reuses retrieved context, reducing embedding API calls by 50% compared with running retrieval and generation evaluations independently.

These results represent a small experimental benchmark and do not establish production-level reliability.

### Run Evaluation

```bash
uv run python evaluation.py
```

Indexing, question answering and evaluation require OpenAI API calls and may incur costs.

## Example Conversation

**User:** How much does the NovaPhone X cost?

**Assistant:** The NovaPhone X costs NGN 350,000.

**User:** How long is its warranty?

**Assistant:** The NovaPhone X has a one-year warranty.

## Future Improvements

- Hybrid search and reranking
- Adaptive retrieval and context sufficiency checking
- Larger evaluation datasets
- Semantic answer correctness evaluation
- Response streaming and caching
- Persistent conversation storage
- Docker containerization and cloud deployment

## Author

Godswill Opelia

AI/LLM Engineer
