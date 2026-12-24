import html


def section_path(full_title):
    """Section titles from the "Titre" level down, without their numbering."""
    # The dataset stores ">" as the HTML entity "&gt;"
    parts = [part.strip() for part in html.unescape(full_title).split(">")]

    kept = []
    for part in parts:
        # The levels above "Titre" are almost the same for every article
        if kept or part.startswith("Titre"):
            name = part.split(" : ", 1)[-1]
            kept.append(name.rstrip("."))
    return " > ".join(kept)
