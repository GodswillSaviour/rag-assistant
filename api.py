from fastapi import FastAPI, HTTPException
import logging
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from retrieval import (
    get_collection,
    retrieve_context,
    build_prompt,
    generate_response,
    rewrite_query,
    extract_sources
)


load_dotenv()
logger = logging.getLogger(__name__)

app = FastAPI(title="NovaTech RAG Assistant")

collection = get_collection()

class ChatMessage(BaseModel):
    role: str
    content: str

class QuestionRequest(BaseModel):
    question: str
    history: list[ChatMessage] = Field(default_factory=list)


class AnswerResponse(BaseModel):
    answer: str
    sources: list[str]



@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:
        history = [
            message.model_dump()
            for message in request.history
        ]

        rewritten_question = rewrite_query(
            request.question, history
        )

        results = retrieve_context(
            rewritten_question, collection
        )

        sources = extract_sources(results)

        prompt = build_prompt(rewritten_question, results)

        answer = generate_response(prompt)

        return AnswerResponse(
        answer=answer,
        sources=sources
        )

    except Exception:
        logger.exception("RAG pipeline failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to generate an answer."
        )