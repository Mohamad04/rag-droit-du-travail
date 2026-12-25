import dotenv
from openai import OpenAI

from schemas import Rewrites

MODEL = "gpt-5.4-mini"

REWRITE_PROMPT = """Tu réécris la question d'un salarié avec le vocabulaire du Code du travail français, pour faciliter la recherche des articles.

À faire :
- Écris toujours en français, quelle que soit la langue de la question.
- Remplace les mots courants par les termes juridiques.
- Garde tous les détails utiles de la question, surtout les chiffres et les durées.
- Renvoie une seule phrase courte, sans introduction ni commentaire.

Interdit :
- Répondre à la question.
- Citer un numéro d'article.
- Ajouter une information absente de la question.
"""


MULTI_REWRITE_PROMPT = """Tu réécris la question d'un salarié avec le vocabulaire du Code du travail français, pour faciliter la recherche des articles.

À faire :
- Écris toujours en français, quelle que soit la langue de la question.
- Remplace les mots courants par les termes juridiques.
- Garde tous les détails utiles de la question, surtout les chiffres et les durées.
- Renvoie exactement trois versions, chacune en une phrase courte, avec des termes juridiques différents d'une version à l'autre.

Interdit :
- Répondre à la question.
- Citer un numéro d'article.
- Ajouter une information absente de la question.
- Changer le sens de la question.
"""


dotenv.load_dotenv()
client = OpenAI()


def rewrite_question(question):
    """The question in the vocabulary of the Code du travail, in French."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": REWRITE_PROMPT},
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content.strip()


def rewrite_questions(question):
    """Three versions of the question, in the vocabulary of the Code du travail."""
    response = client.chat.completions.parse(
        model=MODEL,
        messages=[
            {"role": "system", "content": MULTI_REWRITE_PROMPT},
            {"role": "user", "content": question},
        ],
        response_format=Rewrites,
    )
    return response.choices[0].message.parsed.questions
