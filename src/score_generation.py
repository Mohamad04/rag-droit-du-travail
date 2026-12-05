import re
from pathlib import Path

from build_chunks import load_corpus

QUESTIONS_PATH = Path("eval/questions.jsonl")
GENERATIONS_PATH = Path("eval/generations.jsonl")


def extract_citations(answer: str) -> list[str]:
    items = re.findall(r"\[(L\d{4}-\d+)\]", answer)
    return list(dict.fromkeys(items))


def main():
    questions = {q["id"]: q for q in load_corpus(QUESTIONS_PATH)}
    count_correct_answerable = 0
    generations = load_corpus(GENERATIONS_PATH)
    count_refusals = 0
    count_clean_refusals = 0
    for gen in generations:
        q = questions[gen["id"]]
        citations = extract_citations(gen["answer"])
        print(f"{gen['id']}: expected {q['expected_articles']}, cited {citations}")
        expected_answerable = bool(q["expected_articles"])
        if gen["answerable"] == expected_answerable:
            count_correct_answerable += 1
        else:
            print(
                f"{q['id']}: wrong decision (answerable={gen['answerable']}, expected {expected_answerable})"
            )

        if not gen["answerable"]:
            count_refusals += 1
            if not citations:
                count_clean_refusals += 1
            else:
                print(
                    f"{q['id']}: refusal that cites articles, citations= {citations} "
                )
    print(
        f"Refusal decision accuracy: {count_correct_answerable} / {len(generations)} "
    )
    print(f"Clean Refusals: {count_clean_refusals} / {count_refusals}")


if __name__ == "__main__":
    main()
