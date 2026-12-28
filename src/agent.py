import json

import dotenv
from openai import OpenAI

from generate import build_context, SYSTEM_PROMPT
from search import search

dotenv.load_dotenv()
client = OpenAI()

AGENT_RULES = """
Tu disposes d'un outil de recherche. Voici comment l'utiliser :
- Cherche toujours au moins une fois avant de répondre, même si tu penses connaître la réponse.
- Après chaque recherche, vérifie chaque partie de la question. Si une partie n'est couverte par aucun article trouvé, cherche de nouveau avec une requête différente.
- Dans une requête, décris ce que tu cherches. N'y mets jamais un chiffre, une durée ou un numéro d'article qui ne vient ni de la question ni d'un article déjà trouvé.
- Une requête ne contient qu'une seule idée. Si la question a plusieurs parties, fais une recherche séparée pour chacune.
"""

MODEL = "gpt-5.4-mini"

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_articles",
        "description": "Recherche des articles du Code du travail par leur sens. "
                        "À utiliser toujours avant de répondre, puis de nouveau, avec une autre requête, "
                        "s'il manque une partie de la réponse.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Requête en termes juridiques"}, 
            },
            "required": ["query"],
        },
    },
}

def search_articles(query):
    results = search(question=query, use_reranker=True)
    print("   Trouvés :", [chunk_id for chunk_id, _ in results])
    return build_context(results)

MAX_STEPS = 5


def run_agent(question):
    messages = [
    {"role": "system", "content": SYSTEM_PROMPT + AGENT_RULES},
    {"role": "user", "content": question},
]

    for step in range(MAX_STEPS):
        response = client.chat.completions.create(
            model=MODEL, messages=messages, tools=[SEARCH_TOOL]
        )
        message = response.choices[0].message
        messages.append(message)

        if not message.tool_calls:             # 1. comment sait-on qu'il a fini ?
            return message.content      # 2. que renvoie-t-on ?

        for tool_call in message.tool_calls:
            args = json.loads(tool_call.function.arguments)
            print(f"Étape {step + 1}, recherche :", args)
            result = search_articles(**args)
            messages.append(
                {"role": "tool", "tool_call_id": tool_call.id, "content": result}
            )

    # Limite atteinte : on l'oblige à répondre, sans outil
    response = client.chat.completions.create(
        model=MODEL, messages=messages, tools=[SEARCH_TOOL], tool_choice="none"  # 3.
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    question = "Je suis nouveau dans l'entreprise et mon manager ne me donne que 2 jours de congés payés par mois, alors que mon collègue en a plus parce qu'il est là depuis 7 ans. Est-ce normal ?"
    print(run_agent(question))