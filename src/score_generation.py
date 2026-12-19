import re
from pathlib import Path

from dataclasses import dataclass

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


def score(generations_path) -> dict:
    generations = load_corpus(generations_path)
    questions = {q['id']: q for q in load_corpus(QUESTIONS_PATH)}
    

    count_correct_answerable = 0
    count_refusals = 0
    count_clean_refusals = 0
    total_invented = 0
    scores = {}
    recalls = []

    for gen in generations:
        q = questions[gen['id']]
        citations = extract_citations(gen['answer'])
        expected = q['expected_articles']
        expected_answerable = bool(expected)
        
        if gen["answerable"] == expected_answerable:
            count_correct_answerable += 1

        if not gen["answerable"]:
            count_refusals += 1
            if not citations:
                count_clean_refusals += 1

        
        retrieved_articles = {
                    chunk_id.split("#")[0] for chunk_id, _ in gen["retrieved"]
                }
         
        invented_citations = set(citations) - retrieved_articles

        if invented_citations:
            total_invented += len(invented_citations)

        intersection = set(citations) & set(expected)

        if expected_answerable and gen["answerable"]:
                    recall = len(intersection) / len(expected)
                    recalls.append(recall)
    
    scores['refusal_decision_accuracy'] = count_correct_answerable/len(generations) if generations else None
    scores["clean_refusals"] = count_clean_refusals / count_refusals if count_refusals else None
    scores['invented_citations'] = total_invented
    scores['citation_recall'] = sum(recalls) / len(recalls) if recalls else None
    return scores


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
    gens = load_corpus(GENERATIONS_PATH)
    questions = {q["id"]: q for q in load_corpus(QUESTIONS_PATH)}
    results = [score_question(gen, questions[gen['id']]) for gen in gens]
    metrics = compute_metrics(results)
    print(failure_report(results))
    print(metrics)


if __name__ == "__main__":
    main()
