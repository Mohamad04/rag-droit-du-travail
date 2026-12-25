from pydantic import BaseModel


class LLMAnswer(BaseModel):
    answerable: bool
    answer: str


class Rewrites(BaseModel):
    questions: list[str]
