import json

from pathlib import Path

from sentence_transformers import SentenceTransformer

from build_chunks import load_corpus

TRAINING_PATH = Path("data/training_questions.jsonl")
# The original model, not the one of the app: the 0.90 threshold was chosen with it
MODEL_NAME = "intfloat/multilingual-e5-small"
EVAL_PATHS = [Path("eval/questions.jsonl"), Path("eval/test_questions.jsonl")]

model = SentenceTransformer(MODEL_NAME)


def embed(questions: list[str]):
    return model.encode([f"query: {q}" for q in questions], normalize_embeddings=True)


CLEAN_PATH = Path("data/training_questions_clean.jsonl")
MAX_SIMILARITY = 0.90

if __name__ == "__main__":
    training = load_corpus(TRAINING_PATH)
    evaluation = [q for path in EVAL_PATHS for q in load_corpus(path)]
    training_embed = embed([q["question"] for q in training])
    evaluation_embed = embed([q["question"] for q in evaluation])
    similarities = training_embed @ evaluation_embed.T

    kept = []
    for i, t in enumerate(training):
        leak = False
        for j, e in enumerate(evaluation):
            if t["article_id"] in e["expected_articles"] and similarities[i, j] > MAX_SIMILARITY:
                leak = True
                print(f"{similarities[i, j]:.3f}\n  train: {t['question']}\n  eval : {e['question']}")
                break
        if not leak:
            kept.append(t)

    with open(CLEAN_PATH, "w", encoding="utf-8") as f:
        for t in kept:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"{len(training) - len(kept)} removed, {len(kept)} kept")