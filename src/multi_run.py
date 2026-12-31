import argparse

from statistics import mean, stdev
from pathlib import Path

from agent import run_agent
from build_chunks import load_corpus
from evaluate_generation import N_WORKERS, QUESTIONS_PATH, generate_all
from generate import generate
from score_generation import score

N_RUNS = 10
RUNS_DIR = Path("eval/runs")


def aggregate(runs: list[dict]) -> dict:
    """Moyenne et écart-type de chaque métrique sur plusieurs runs."""
    if len(runs) < 2:
        raise ValueError("At least 2 runs are needed to compute a standard deviation")
    summary = {}
    for name in runs[0]:
        values = [run[name] for run in runs]
        summary[name] = {"mean": mean(values), "std": stdev(values)}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--agent", action="store_true")
    parser.add_argument("--runs", type=int, default=N_RUNS)
    parser.add_argument("--questions", type=Path, default= QUESTIONS_PATH)
    parser.add_argument("--workers", type=int, default=N_WORKERS)
    args = parser.parse_args()
    run_dir = RUNS_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=False)
    questions = load_corpus(args.questions)
    answer = run_agent if args.agent else generate

    runs = []
    for i in range(1, args.runs + 1):
        output_path = run_dir / f"run_{i}.jsonl"
        generate_all(questions, output_path, answer, args.workers)
        report = score(output_path, args.questions)
        runs.append(report["metrics"])

    print(aggregate(runs))


if __name__ == "__main__":
    main()