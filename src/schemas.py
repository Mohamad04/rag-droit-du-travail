from pydantic import BaseModel


class LLMAnswer(BaseModel):
    answerable: bool
    answer: str

class AgentAnswer(BaseModel):
    missing_parts: list[str]
    result: LLMAnswer

class Rewrites(BaseModel):
    questions: list[str]
