import json
from threading import Lock

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from build_chunks import load_corpus
from build_index import CHUNK_IDS_PATH, CHUNKS_PATH, EMBEDDINGS_PATH, MODEL_NAME
from bm25 import BM25
from fusion import reciprocal_rank_fusion


def load_index(path):
    return np.load(path)


def load_chunk_ids(path):
    with open(path, "r", encoding="utf-8") as f:
        chunk_ids = json.load(f)
    return chunk_ids


model = SentenceTransformer(MODEL_NAME)
embeddings = load_index(EMBEDDINGS_PATH)
chunk_ids = load_chunk_ids(CHUNK_IDS_PATH)
chunk_texts = {c["chunk_id"]: c["text"] for c in load_corpus(CHUNKS_PATH)}
keyword_index = BM25([chunk_texts[chunk_id] for chunk_id in chunk_ids])

RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
reranker = CrossEncoder(RERANK_MODEL)

# The threads share both models: only one of them can use a model at a time
model_lock = Lock()


def rerank_candidates(question, candidate_ids, k):
    pairs = [(question, chunk_texts[chunk_id]) for chunk_id in candidate_ids]

    with model_lock:
        scores = reranker.predict(pairs)

    ranked = sorted(zip(candidate_ids, scores), key=lambda x: x[1], reverse=True)

    return [(chunk_id, float(score)) for chunk_id, score in ranked[:k]]


def rank_chunks(scores):
    """Chunk ids, from the highest score to the lowest."""
    return [chunk_ids[i] for i in np.argsort(scores)[::-1]]


def search(question, k=5, use_reranker=True, n_candidates=10, hybrid=False):
    with model_lock:
        query_vector = model.encode(f"query: {question}", normalize_embeddings=True)
    vector_scores = embeddings @ query_vector
    ranking = rank_chunks(vector_scores)
    if hybrid:
        keyword_ranking = rank_chunks(keyword_index.scores(question))
        ranking = reciprocal_rank_fusion([ranking, keyword_ranking])

    candidate_ids = ranking[:n_candidates]
    if not use_reranker:
        similarity = dict(zip(chunk_ids, vector_scores))
        return [
            (chunk_id, float(similarity[chunk_id])) for chunk_id in candidate_ids[:k]
        ]
    return rerank_candidates(question, candidate_ids, k)


def main():
    question = input("Votre question : ")
    for rank, (chunk_id, score) in enumerate(search(question), start=1):
        print(f"{rank}. {chunk_id}  (score: {score:.3f})")


if __name__ == "__main__":
    main()
