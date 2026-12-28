import json

import dotenv
from openai import OpenAI

from generate import build_context, SYSTEM_PROMPT, GenerationResult
from search import search
from schemas import AgentAnswer

dotenv.load_dotenv()
client = OpenAI()

AGENT_RULES = """
Tu disposes d'un outil de recherche. Voici comment l'utiliser :
- Dans missing_parts, liste les parties de la question qu'aucun article trouvé ne couvre. N'y mets pas ce que le Code du travail ne peut pas contenir, comme les accords propres à l'entreprise. Laisse la liste vide si tout est couvert.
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
        "strict": True,
        "description": "Recherche des articles du Code du travail par leur sens. "
        "À utiliser toujours avant de répondre, puis de nouveau, avec une autre requête, "
        "s'il manque une partie de la réponse.",
        "parameters": {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Une requête courte par partie de la question. "
                    "Chaque requête contient une seule idée, en termes juridiques.",
                },
            },
            "required": ["queries"],
            "additionalProperties": False,
        },
    },
}


def search_articles(queries):
    found = {}
    for query in queries:
        results = search(question=query, use_reranker=True)
        print("  ", query, "→", [chunk_id for chunk_id, _ in results])
        found.update(results)
    return found

MAX_STEPS = 5


def run_agent(question):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + AGENT_RULES},
        {"role": "user", "content": question},
    ]
    retrieved = {}
    for step in range(MAX_STEPS):
        response = client.chat.completions.parse(
            model=MODEL,
            messages=messages,
            tools=[SEARCH_TOOL],
            response_format=AgentAnswer,
        )
        message = response.choices[0].message
        messages.append(message.model_dump(exclude={"parsed"}, exclude_none=True))

        if not message.tool_calls:
            answer = message.parsed
            if not answer.missing_parts:                      
                return GenerationResult(answer.result, list(retrieved.items()))
            print(f"Étape {step + 1}, il manque :", answer.missing_parts)
            messages.append(
                {
                    "role": "user",        
                    "content": "Il manque encore : "
                    + " ; ".join(answer.missing_parts)
                    + ". Cherche ces parties avec l'outil avant de répondre.",
                }
            )
            continue                           

        for tool_call in message.tool_calls:
            args = json.loads(tool_call.function.arguments)
            found = search_articles(**args)
            retrieved.update(found)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": build_context(found.items()),
                }
            )

    # Limite atteinte : on l'oblige à répondre, sans outil
    response = client.chat.completions.parse(
        model=MODEL,
        messages=messages,
        tools=[SEARCH_TOOL],
        tool_choice="none",
        response_format=AgentAnswer,
    )
    return GenerationResult(response.choices[0].message.parsed.result, list(retrieved.items()))


if __name__ == "__main__":
    question = "Je suis nouveau dans l'entreprise et mon manager ne me donne que 2 jours de congés payés par mois, alors que mon collègue en a plus parce qu'il est là depuis 7 ans. Est-ce normal ?"
    print(run_agent(question))
