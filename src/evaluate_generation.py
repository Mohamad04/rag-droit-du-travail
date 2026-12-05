import json
import logging
from pathlib import Path

from build_chunks import load_corpus
from generate import MODEL, generate

logger = logging.getLogger(__name__)

QUESTIONS_PATH = Path("eval/questions.jsonl")
GENERATIONS_PATH = "eval/generations.jsonl"


def main():
    questions = load_corpus(QUESTIONS_PATH)
    logger.info("Generating answers for %d questions with %s", len(questions), MODEL)

    with open(GENERATIONS_PATH, "w", encoding="utf-8") as f:
        for i, q in enumerate(questions, start=1):
            try:
                result = generate(question=q["question"])
            except Exception:
                logger.exception("Generation failed for %s", q["id"])
                continue

            record = {
                "id": q["id"],
                "model": MODEL,
                **result.llm_answer.model_dump(),
                "retrieved": result.retrieved,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            logger.info("[%d/%d] %s done", i, len(questions), q["id"])


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    main()
