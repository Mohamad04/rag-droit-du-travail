import re
from pathlib import Path

from dataclasses import dataclass,asdict

from build_chunks import load_corpus

@dataclass
class QuestionScore:
    id: str
    expected_answerable: bool
    answerable: bool
    decision_correct: bool
    expected: list[str]
    citations: list[str]
    invented: list[str]
    missed_not_retrieved: list[str]
    missed_not_cited: list[str]


QUESTIONS_PATH = Path("eval/questions.jsonl")
GENERATIONS_PATH = Path("eval/generations.jsonl")


def extract_citations(answer: str) -> list[str]:
    items = re.findall(r"\[(L\d{4}-\d+)\]", answer)
    return list(dict.fromkeys(items))


def score_question(gen: dict, question: dict) -> QuestionScore:
    """Scores a single question."""
    citations = extract_citations(gen['answer'])
    retrieved_articles = {
                        chunk_id.split("#")[0] for chunk_id, _ in gen["retrieved"]
                    }
    expected_articles = question['expected_articles']
    expected = set(expected_articles)
    cited = set(citations)
    missed = expected - cited
    return QuestionScore(
    id=gen["id"],
    expected_answerable=bool(expected),
    answerable=gen["answerable"],
    decision_correct=gen["answerable"] == bool(expected),
    expected=sorted(expected),
    citations=citations,
    invented=sorted(cited - retrieved_articles),
    missed_not_retrieved=sorted(missed - retrieved_articles),
    missed_not_cited=sorted(missed & retrieved_articles),
    )


def compute_metrics(results: list[QuestionScore]) -> dict:
    if not results:
        raise ValueError("Results must not be an empty list")
    decision_correct_count = sum( r.decision_correct for r in results)
    invented_count = sum(len(r.invented) for r in results)
    expected_cited = sum(len(r.expected) - len(r.missed_not_retrieved) - len(r.missed_not_cited) for r in results)
    expected = sum(len(r.expected) for r in results)
    recall = expected_cited / expected if expected else 0.0
    return {
        "refusal_decision_accuracy": decision_correct_count / len(results),
        "invented_citations" : invented_count,
        "expected_article_recall" : recall
    }


def score(generations_path: Path, questions_path: Path) -> dict:
    gens = load_corpus(generations_path)
    questions = {q['id']: q for q in load_corpus(questions_path)} 
    results = [score_question(gen, questions[gen['id']]) for gen in gens]
    return {
            "metrics": compute_metrics(results),
            "failures": failure_report(results),
            "per_question": [asdict(r) for r in results],
        }    


def failure_report(results: list[QuestionScore]) -> list[dict]:
    return [
        {
            "id": r.id,
            "expected": r.expected,
            "missed_not_retrieved": r.missed_not_retrieved,
            "missed_not_cited": r.missed_not_cited,
        }
        for r in results
        if r.missed_not_retrieved or r.missed_not_cited
    ]
            


def main():
    report = score(GENERATIONS_PATH, QUESTIONS_PATH)
    print(f"metrics: {report['metrics']}")
    print(f"failures: {report['failures']}")



if __name__ == "__main__":
    main()
