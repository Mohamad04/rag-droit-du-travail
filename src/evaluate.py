import argparse

from pathlib import Path

from build_chunks import load_corpus
from build_index import CHUNKS_PATH, STRATEGY
from search import search
from rewrite import rewrite_question

QUESTIONS_PATH = Path("eval/questions.jsonl")
USE_RERANKER = False
USE_REWRITING = False
N_CANDIDATES = 10

K = 5


def first_hit_rank(retrieved_articles, expected_articles):
    """Rank of the first expected article, or None."""
    for rank, article_id in enumerate(retrieved_articles, start=1):
        if article_id in expected_articles:
            return rank
    return None


def all_hit_ranks(retrieved_articles, expected_articles):
    """Ranks of all expected articles found in the results."""
    return [
        rank
        for rank, article_id in enumerate(retrieved_articles, start=1)
        if article_id in expected_articles
    ]


def recall_at_k(retrieved_articles, expected_articles, k):
    """Returns the recall of retrieved articles"""
    found = set(retrieved_articles[:k]) & set(expected_articles)
    return len(found) / len(expected_articles)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions",type=Path,default=QUESTIONS_PATH)
    args = parser.parse_args()
    print(
        f"Rewriting: {USE_REWRITING}, reranker: {USE_RERANKER}, "
        f"candidates: {N_CANDIDATES}, k: {K}"
    )
    chunk_to_article = {
        c["chunk_id"]: c["article_id"] for c in load_corpus(CHUNKS_PATH)
    }
    questions = [q for q in load_corpus(args.questions) if q["expected_articles"]]
    print(f"{len(questions)} scored questions")

    ranks = []
    recalls = {
        1: [],
        3: [],
        5: [],
    }
    for q in questions:
        question = q["question"]
        if USE_REWRITING:
            question = rewrite_question(question)
        results = search(
            question, k=K, use_reranker=USE_RERANKER, n_candidates=N_CANDIDATES
        )
        retrieved_articles = [chunk_to_article[chunk_id] for chunk_id, _ in results]
        rank = first_hit_rank(retrieved_articles, q["expected_articles"])
        ranks.append(rank)
        for k in [1, 3, 5]:
            recalls[k].append(
                recall_at_k(retrieved_articles, q["expected_articles"], k)
            )
        if rank != 1:
            print(f"\n{q['id']}: {q['question']}")
            print(f"  searched: {question}")
            print(f"  expected {q['expected_articles']}, got rank {rank}")
            for i, (chunk_id, score) in enumerate(results, start=1):
                print(f"  {i}. {chunk_to_article[chunk_id]}  ({score:.3f})")

    n = len(ranks)
    for k in [1, 3, 5]:
        hit = sum(1 for r in ranks if r is not None and r <= k) / n
        print(f"Hit rate @{k}: {hit:.3f}")
    mrr = sum(1 / r for r in ranks if r is not None) / n
    print(f"MRR average: {mrr:.3f}")
    for k in [1, 3, 5]:
        recall = sum(recalls[k]) / len(recalls[k])
        print(f"recall@{k}: {recall:.3f}")


if __name__ == "__main__":
    main()
    print(
        f"Chunks: {STRATEGY}, reranker: {USE_RERANKER}, candidates: {N_CANDIDATES}, k: {K}"
    )
