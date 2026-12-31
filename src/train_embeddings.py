from pathlib import Path

from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.evaluation import (
    InformationRetrievalEvaluator,
)
from sentence_transformers.sentence_transformer.losses import (
    CachedMultipleNegativesRankingLoss,
)
from sentence_transformers.sentence_transformer.training_args import BatchSamplers

from build_chunks import load_corpus

MODEL_NAME = "intfloat/multilingual-e5-small"
CHUNKS_PATH = Path("data/chunks_v2.jsonl")
TRAINING_PATH = Path("data/training_questions_clean.jsonl")
VALIDATION_PATH = Path("eval/questions.jsonl")
OUTPUT_DIR = Path("models/e5-small-travail")

EPOCHS = 5
BATCH_SIZE = 32
LEARNING_RATE = 2e-5


def build_pairs(training: list[dict], article_texts: dict[str, str]) -> Dataset:
    """One (question, article) pair per training question."""
    return Dataset.from_dict(
        {
            "question": [q["question"] for q in training],
            "article": [article_texts[q["article_id"]] for q in training],
        }
    )


def build_evaluator(
    questions: list[dict], article_texts: dict[str, str]
) -> InformationRetrievalEvaluator:
    """Search all the articles with the validation questions, as evaluate.py does."""
    answerable = [q for q in questions if q["expected_articles"]]
    return InformationRetrievalEvaluator(
        queries={q["id"]: q["question"] for q in answerable},
        corpus=article_texts,
        relevant_docs={q["id"]: set(q["expected_articles"]) for q in answerable},
        query_prompt="query: ",
        corpus_prompt="passage: ",
        name="validation",
    )


def main():
    article_texts = {c["article_id"]: c["text"] for c in load_corpus(CHUNKS_PATH)}
    pairs = build_pairs(load_corpus(TRAINING_PATH), article_texts)
    evaluator = build_evaluator(load_corpus(VALIDATION_PATH), article_texts)

    model = SentenceTransformer(MODEL_NAME)
    print("Before:", evaluator(model)["validation_cosine_recall@5"])

    args = SentenceTransformerTrainingArguments(
        output_dir="models/checkpoints",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        warmup_steps=0.1,
        bf16=True,
        prompts={"question": "query: ", "article": "passage: "},
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="validation_cosine_recall@5",
        logging_steps=10,
        report_to="none",
        seed=42,
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=pairs,
        loss=CachedMultipleNegativesRankingLoss(model, mini_batch_size=8),
        evaluator=evaluator,
    )
    trainer.train()

    print("After:", evaluator(model)["validation_cosine_recall@5"])
    model.save_pretrained(str(OUTPUT_DIR))


if __name__ == "__main__":
    main()
