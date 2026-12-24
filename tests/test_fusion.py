from fusion import reciprocal_rank_fusion


def test_document_ranked_well_by_both_wins():
    by_meaning = ["a", "b", "c"]
    by_words = ["d", "b", "e"]
    assert reciprocal_rank_fusion([by_meaning, by_words])[0] == "b"
