import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_chunks import load_corpus
from generate import MODEL, generate

logger = logging.getLogger(__name__)

QUESTIONS_PATH = Path("eval/questions.jsonl")
GENERATIONS_PATH = Path("eval/generations.jsonl")
N_WORKERS = 8


def generate_all(
    questions: list[dict], output_path: Path, answer=generate, workers: int = N_WORKERS
) -> None:
    """Answer the questions in parallel, and write them in their original order."""

    def answer_or_none(q):
        try:
            return answer(q["question"])
        except Exception:
            logger.exception("Generation failed for %s", q["id"])
            return None

    missing = []
    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        open(output_path, "w", encoding="utf-8") as f,
    ):
        # map yields the results in the order of the questions, not of completion
        results = pool.map(answer_or_none, questions)
        for i, (q, result) in enumerate(zip(questions, results), start=1):
            if result is None:
                missing.append(q["id"])
                continue

            record = {
                "id": q["id"],
                "model": MODEL,
                **result.llm_answer.model_dump(),
                "retrieved": result.retrieved,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            logger.info("[%d/%d] %s done", i, len(questions), q["id"])

    print(f"{output_path}: {len(missing)} missing questions out of {len(questions)}")
    if missing:
        print(f"  Missing: {', '.join(missing)}")


def main():
    questions = load_corpus(QUESTIONS_PATH)
    logger.info("Generating answers for %d questions with %s", len(questions), MODEL)
    generate_all(questions, GENERATIONS_PATH)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    main()
