import json
import sys
import time
from types import SimpleNamespace

import pytest


class FakeAnswer:
    def __init__(self, text):
        self.text = text

    def model_dump(self):
        return {"answerable": True, "answer": self.text}


def fake_result(question):
    return SimpleNamespace(llm_answer=FakeAnswer(question), retrieved=[])


@pytest.fixture
def generate_all(monkeypatch):
    """The real generate_all, without loading the models or the OpenAI client."""
    fake_generate = SimpleNamespace(MODEL="fake-model", generate=None)
    monkeypatch.setitem(sys.modules, "generate", fake_generate)
    monkeypatch.delitem(sys.modules, "evaluate_generation", raising=False)
    from evaluate_generation import generate_all

    yield generate_all
    sys.modules.pop("evaluate_generation", None)


QUESTIONS = [{"id": f"q{i}", "question": f"question {i}"} for i in range(6)]


def read_records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_keeps_the_order_of_the_questions(generate_all, tmp_path):
    finished = []

    def answer(question):
        # The first questions are the slowest, so they finish last
        time.sleep(0.05 * (6 - int(question[-1])))
        finished.append(question)
        return fake_result(question)

    generate_all(QUESTIONS, tmp_path / "run.jsonl", answer, workers=6)

    records = read_records(tmp_path / "run.jsonl")
    assert finished[0] != "question 0"
    assert [r["id"] for r in records] == [q["id"] for q in QUESTIONS]
    assert [r["answer"] for r in records] == [q["question"] for q in QUESTIONS]


def test_an_error_does_not_block_the_others(generate_all, tmp_path, capsys):
    def answer(question):
        if question == "question 2":
            raise RuntimeError("API error")
        return fake_result(question)

    generate_all(QUESTIONS, tmp_path / "run.jsonl", answer, workers=3)

    records = read_records(tmp_path / "run.jsonl")
    assert [r["id"] for r in records] == ["q0", "q1", "q3", "q4", "q5"]
    output = capsys.readouterr().out
    assert "1 missing questions out of 6" in output
    assert "Missing: q2" in output
