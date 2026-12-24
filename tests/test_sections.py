from sections import section_path


def test_keeps_path_from_title_without_numbers():
    full = (
        "Partie législative   &gt; Livre II : Le contrat de travail &gt; "
        "Titre IV : Contrat de travail à durée déterminée &gt; "
        "Chapitre II : Conclusion et exécution du contrat &gt; "
        "Section 3 : Période d'essai."
    )
    assert section_path(full) == (
        "Contrat de travail à durée déterminée > "
        "Conclusion et exécution du contrat > Période d'essai"
    )
