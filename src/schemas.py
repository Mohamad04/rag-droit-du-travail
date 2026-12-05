from pydantic import BaseModel


class LLMAnswer(BaseModel):
    answerable: bool
    answer: str
