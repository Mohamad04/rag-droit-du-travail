import json
from pathlib import Path

from topics import TOPICS

raw_dir = Path("data/raw")
output_path = Path("data/corpus.jsonl")

with open(output_path, "w", encoding="utf-8") as out:
    for path in sorted(raw_dir.glob("*.txt")):
        raw = path.read_text(encoding="utf-8")
        header, text = raw.split("\n", 1)
        section = header.split(" - ", 1)[1]

        article_id = path.stem
        prefix = article_id.split("-")[0]
        if prefix not in TOPICS:
            raise ValueError(f"No topic defined for article {article_id}")

        record = {
            "id": article_id,
            "code": "Code du travail",
            "topic": TOPICS[prefix],
            "text": text.strip(),
            "section": section,
        }
        out.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Wrote corpus to {output_path}")
