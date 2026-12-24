from collections import defaultdict


def reciprocal_rank_fusion(rankings, k=60):
    """Merge rankings using positions only, since their scores are not comparable."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, document_id in enumerate(ranking, start=1):
            scores[document_id] += 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)
