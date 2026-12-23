import argparse

from collections import Counter

from evaluate_generation import QUESTIONS_PATH
from multi_run import RUNS_DIR
from score_generation import score


def count_decision_errors(reports: list[dict]) -> Counter:
    """Nombre de runs où la décision est fausse, par question."""
    errors = Counter()
    for report in reports:
        for q in report["per_question"]:
            if not q['decision_correct']:
                errors[q['id']] += 1
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    run_dir = RUNS_DIR / args.name

    reports = [score(path, QUESTIONS_PATH) for path in sorted(run_dir.glob("*.jsonl"))]
    if not reports:
        raise FileNotFoundError(f"No .jsonl files found in {run_dir}")   # your line
    print(count_decision_errors(reports))


if __name__ == "__main__":
    main()