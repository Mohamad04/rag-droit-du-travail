from statistics import mean, stdev
from pathlib import Path
from statistics import mean, stdev

from build_chunks import load_corpus
from evaluate_generation import QUESTIONS_PATH, generate_all
from score_generation import score

N_RUNS = 10
RUNS_DIR = Path("eval/runs")


def aggregate(runs: list[dict]) -> dict:
    """Moyenne et écart-type de chaque métrique sur plusieurs runs."""
    if len(runs) < 2:
        raise ValueError("At least 2 runs are needed to compute a standard deviation")
    summary = {}
    for name in runs[0]:
        values = [ run[name] for run in runs]
        summary[name] = {
            'mean': mean(values) ,
            'std': stdev(values)
        }
    return summary


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    questions = load_corpus(QUESTIONS_PATH)

    runs = []
    for i in range(1, N_RUNS + 1):
        output_path = Path(RUNS_DIR / f"run_{i}.jsonl")   # eval/runs/run_1.jsonl, puis run_2.jsonl
        generate_all(questions, output_path)                 # générer les réponses
        report = score(output_path, QUESTIONS_PATH)        # calculer le score
        runs.append(report['metrics'])    # attention à ce que tu ajoutes ici

    print(aggregate(runs))


if __name__ == "__main__":
    main()