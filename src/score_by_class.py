import argparse
from pathlib import Path
from statistics import mean

from score_generation import score

RUNS_DIR = Path("eval/runs")


def accuracy_by_class(per_question: list[dict]) -> dict:
    """Taux de bonnes décisions, séparé selon ce que le système devait faire."""
    answer = [q["decision_correct"] for q in per_question if q["expected_answerable"]]
    refuse = [
        q["decision_correct"] for q in per_question if not q["expected_answerable"]
    ]
    return {"answer": mean(answer), "refuse": mean(refuse)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--questions", type=Path, required=True)
    args = parser.parse_args()

    for path in sorted((RUNS_DIR / args.name).glob("*.jsonl")):
        per_question = score(path, args.questions)["per_question"]
        result = accuracy_by_class(per_question)
        wrong = [q["id"] for q in per_question if not q["decision_correct"]]
        print(
            f"{path.name} n={len(per_question)} "
            f"answer={result['answer']:.0%} refuse={result['refuse']:.0%} "
            f"wrong={wrong}"
        )


if __name__ == "__main__":
    main()
