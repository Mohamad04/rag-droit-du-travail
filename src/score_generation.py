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
    recalls = []
    total_invented = 0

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

        expected = q["expected_articles"]
        intersection = set(citations) & set(expected)
        missing_from_citation = set(expected) - set(citations)

        retrieved_articles = {
            chunk_id.split("#")[0] for chunk_id, _ in gen["retrieved"]
        }

        invented_citation = set(citations) - retrieved_articles
        if invented_citation:
            total_invented += len(invented_citation)
            print(f"{q['id']} cited {invented_citation} which was not retrieved")

        if expected_answerable and gen["answerable"]:
            recall = len(intersection) / len(expected)
            recalls.append(recall)
            if recall < 1:
                print(
                    f"{q['id']} didn't cite all expected articles it missed {missing_from_citation}"
                )

            not_cited = retrieved_articles & missing_from_citation
            not_retrieved = missing_from_citation - retrieved_articles
            if not_cited:
                print(
                    f"{q['id']} retrieved these expected articles: {not_cited} but did not cite them"
                )
            if not_retrieved:
                print(
                    f"{q['id']} didn't retrieve these expected articles: {not_retrieved}"
                )
    print(f"The total invented citations is {total_invented}")
    print(
        f"Refusal decision accuracy: {count_correct_answerable} / {len(generations)} "
    )
    print(f"Clean Refusals: {count_clean_refusals} / {count_refusals}")
    print(
        f"Citation recall: {sum(recalls) / len(recalls):.2f} ({len(recalls)} answered questions)"
    )


if __name__ == "__main__":
    main()
