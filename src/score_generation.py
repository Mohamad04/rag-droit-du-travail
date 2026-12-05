from pathlib import Path
import re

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
    for gen in generations:
        q = questions[gen["id"]]                   
        citations = extract_citations(gen["answer"])
        print(f"{gen['id']}: expected {q['expected_articles']}, cited {citations}")
        expected_answerable = bool(q["expected_articles"])
        if gen['answerable'] == expected_answerable:
            count_correct_answerable += 1
        else: 
            print(f"{ q['id'] }: wrong decision (answerable={gen['answerable']}, expected { expected_answerable }")
    print(f"Refusal decision accuracy: { count_correct_answerable } / { len(generations) } ")




if __name__ == "__main__":
    main()