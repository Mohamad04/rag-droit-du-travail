from bm25 import tokenize, BM25


def test_lowercases_and_splits_on_punctuation():
    assert tokenize("Le Père, salarié.") == ["le", "père", "salarié"]


def test_splits_elisions():
    # "l'enfant" doit donner deux mots
    assert tokenize("L'enfant") == ["l", "enfant"]


def test_rare_words_weigh_more():
    bm25 = BM25(["congé du père", "congé du congé payé", "congé annuel"])
    assert bm25.idf("père") > bm25.idf("congé")


def test_article_with_the_rare_word_wins():
    bm25 = BM25(["congé payé annuel", "congé du père salarié", "congé maternité"])
    scores = bm25.scores("Je suis père, quel congé ?")
    assert scores.index(max(scores)) == 1


def test_no_shared_word_scores_zero():
    assert BM25(["congé payé"]).scores("télétravail") == [0]
