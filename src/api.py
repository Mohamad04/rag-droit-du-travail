import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from pathlib import Path
from typing import Literal

from generate import generate, GenerationResult
from score_generation import extract_citations
from search import chunk_texts
from rate_limit import RateLimiter
from agent import run_agent

app = FastAPI(title="RAG Code du travail")
INDEX_PATH = Path("web/index.html")


class Source(BaseModel):
    article_id: str
    text: str


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    mode: Literal["rag", "agent"] = "rag"


class AskResponse(BaseModel):
    answerable: bool
    answer: str
    sources: list[Source]


def build_sources(answer: str, retrieved: list[tuple[str, float]]) -> list[Source]:
    """Return the retrieved articles that the answer cites, with their text."""
    citations = extract_citations(answer)
    sources = []
    for chunk_id, _ in retrieved:
        article_id = chunk_id.split("#")[0]
        if article_id in citations:
            sources.append(Source(article_id=article_id, text=chunk_texts[chunk_id]))
    return sources


ask_limiter = RateLimiter(limit=5, window_seconds=60)


@app.post("/ask")
def ask(request: AskRequest, http_request: Request) -> AskResponse:
    visitor = http_request.client.host
    if not ask_limiter.allow(visitor=visitor, now=time.monotonic()):
        raise HTTPException(
            status_code=429, detail="Trop de questions. Réessayez dans une minute."
        )
    generation_result: GenerationResult = run_agent(request.question) if request.mode == "agent" else generate(request.question)
    return AskResponse(
        answerable=generation_result.llm_answer.answerable,
        answer=generation_result.llm_answer.answer,
        sources=build_sources(
            answer=generation_result.llm_answer.answer,
            retrieved=generation_result.retrieved,
        ),
    )


@app.get("/")
def page_web() -> FileResponse:
    return FileResponse(INDEX_PATH)
