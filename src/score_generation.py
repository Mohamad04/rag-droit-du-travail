import re
from pathlib import Path

from build_chunks import load_corpus

QUESTIONS_PATH = Path("eval/questions.jsonl")
GENERATIONS_PATH = Path("eval/generations.jsonl")


def extract_citations(answer: str) -> list[str]:
    items = re.findall(r"\[(L\d{4}-\d+)\]", answer)
    return list(dict.fromkeys(items))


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



def main():
    print(score(GENERATIONS_PATH))


if __name__ == "__main__":
    main()
