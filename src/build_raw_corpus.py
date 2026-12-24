import re
from pathlib import Path

from datasets import load_dataset

from topics import TOPICS
from sections import section_path

ds = load_dataset("louisbrulenaudet/code-travail", split="train")
print(ds)

out_dir = Path("data/raw")
out_dir.mkdir(parents=True, exist_ok=True)

found = set()
for row in ds:
    # Full article number, including sub-articles like L3141-5-1
    match = re.search(r"L\d{4}-\d+(?:-\d+)*", row["ref"])
    if not match:
        continue

    article_id = match.group()
    prefix = article_id.split("-")[0]
    if prefix not in TOPICS:
        continue

    if article_id in found:
        raise ValueError(f"Duplicate row for {article_id}: {row['ref']}")
    section = section_path(row["fullSectionsTitre"])
    text = f"Article {article_id} - {section}\n{row['texte']}"
    (out_dir / f"{article_id}.txt").write_text(text, encoding="utf-8")
    found.add(article_id)

print(f"Saved {len(found)} articles")

# A typo in TOPICS would silently drop a whole chapter
found_chapters = {article_id.split("-")[0] for article_id in found}
print("Chapters without articles:", sorted(set(TOPICS) - found_chapters))
