from score_generation import extract_citations


def test_reads_simple_article():
    assert extract_citations("Deux jours et demi [L3141-3].") == ["L3141-3"]


def test_reads_sub_article():
    assert extract_citations("La réponse est dans [L1225-35-1].") == ["L1225-35-1"]


def test_keeps_each_article_once():
    assert extract_citations(
        "La réponse est dans [L3141-3], donc [L3141-3] et [L1225-35]"
    ) == ["L3141-3", "L1225-35"]
