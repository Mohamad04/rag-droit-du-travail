from fastapi import FastAPI
from pydantic import BaseModel

from generate import generate, GenerationResult

app = FastAPI(title="RAG Code du travail")


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answerable: bool
    answer: str
    articles: list[str]


@app.post("/ask")
def ask(request: AskRequest) -> AskResponse:
    generation_result: GenerationResult = generate(request.question)
    return AskResponse(
        answerable=generation_result.llm_answer.answerable,
        answer=generation_result.llm_answer.answer,
        articles=[
            chunk_id.split("#")[0] for chunk_id, _ in generation_result.retrieved
        ],
    )
