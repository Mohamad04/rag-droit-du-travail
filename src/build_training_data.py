import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dotenv
from openai import OpenAI

from build_chunks import load_corpus
from schemas import Rewrites

CORPUS_PATH = Path("data/corpus.jsonl")
OUTPUT_PATH = Path("data/training_questions.jsonl")
MODEL = "gpt-5.4-mini"

dotenv.load_dotenv()
client = OpenAI()

QUESTIONS_PROMPT = """On te donne un article du Code du travail français. Écris 5 questions que des salariés poseraient, et auxquelles cet article répond.

À faire :
- Écris 4 questions courantes et 1 question en termes juridiques.
- Dans les questions courantes, le salarié raconte son cas en une ou deux phrases, avec un détail concret : un métier, une date, une durée ou ce que le patron a dit. Il parle familièrement, parfois avec une abréviation ou une faute.
- Commence chaque question différemment. N'utilise « est-ce que » qu'une fois au maximum.
- Décris des situations vraiment différentes. Si l'article n'a qu'une idée, change le métier et les circonstances.

Exemple de style, sur un autre sujet que le travail :
- Trop propre : « Est-ce qu'un locataire peut récupérer son dépôt de garantie ? »
- Bien : « j'ai rendu les clés y a 2 mois et mon proprio répond plus, je revois ma caution quand ? »

Interdit :
- Poser une question à laquelle l'article ne répond pas.
- Recopier les expressions de l'article dans les 4 questions courantes.
- Citer un numéro d'article ou écrire « cet article ».
"""

def generate_questions(article: dict) -> list[str]:
    """Questions qu'un salarié poserait, et auxquelles cet article répond."""
    response = client.chat.completions.parse(
        model=MODEL,
        messages=[
            {"role": "system", "content": QUESTIONS_PROMPT},
            {"role": "user", "content": article['text']},
        ],
        response_format=Rewrites,
    )
    return response.choices[0].message.parsed.questions

def save_questions(articles: list[dict], output_path: Path) -> None:
    """Generate the questions in parallel, then write one JSON line per question."""
    with (
        ThreadPoolExecutor(max_workers=8) as pool,
        open(output_path, "w", encoding="utf-8") as f,
    ):
        results = pool.map(generate_questions, articles)
        for article, questions in zip(articles, results):
            for question in questions:
                record = {"article_id": article["id"], "question": question}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print(article["id"], "done")


if __name__ == "__main__":
    articles = load_corpus(CORPUS_PATH)
    save_questions(articles, OUTPUT_PATH)