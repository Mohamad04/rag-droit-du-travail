import logging
from dataclasses import dataclass

import dotenv
import pycountry
from langdetect import DetectorFactory, LangDetectException, detect
from langdetect.detector_factory import init_factory
from openai import OpenAI

from rewrite import rewrite_question
from schemas import LLMAnswer
from search import chunk_texts, search


@dataclass
class GenerationResult:
    llm_answer: LLMAnswer
    retrieved: list[tuple[str, float]]


logger = logging.getLogger(__name__)
DetectorFactory.seed = 0
init_factory()  # load the languages now: the lazy loading is not thread-safe

MODEL = "gpt-5.4-mini"


SYSTEM_PROMPT = """Tu es un assistant qui répond aux questions sur le Code du travail français.
Voici les règles que tu dois suivre :
1. Réponds uniquement à partir des articles fournis, jamais à partir de tes connaissances.
2. Si les articles répondent au moins en partie à la question, mets le champ answerable à true. Un article qui parle du même sujet mais qui ne répond pas à la question ne compte pas comme une réponse, même partielle. Dans le champ answer, réponds avec ce qu'ils contiennent et cite la source de chaque affirmation avec l'identifiant exact entre crochets, par exemple [L1221-23]. Mentionne ensuite les parties de la question auxquelles ils ne répondent pas.
3. Ne cite jamais un article qui ne figure pas dans les articles fournis.
4. Si aucun article ne répond à la question, même en partie, mets le champ answerable à false. Dans le champ answer, indique seulement que les articles fournis ne traitent pas de ce sujet, en précisant lequel, et suggère si possible où chercher (par exemple service-public.fr ou la convention collective). Ne décris pas le contenu des articles fournis et n'en cite aucun.
5. Réponds de manière claire et brève, pour quelqu'un qui n'est pas juriste.
"""

dotenv.load_dotenv()
client = OpenAI()


def build_context(results):
    context = ""
    for chunk_id, _ in results:
        article_id = chunk_id.split("#")[0]
        text = chunk_texts[chunk_id]
        context += f"[{article_id}]\n{text}\n\n"
    return context


def language_name(lang_code):
    language = pycountry.languages.get(alpha_2=lang_code.split("-")[0])
    return language.name if language else lang_code


def detect_language(question):
    """Return the ISO code of the question's language, or "fr" if detection fails."""
    try:
        lang_code = detect(question)
    except LangDetectException as e:
        logger.warning("Language detection failed (%s); defaulting to French", e)
        return "fr"
    logger.debug("Detected language: %s (%s)", lang_code, language_name(lang_code))
    return lang_code


def build_user_message(question, context, lang_code):
    # The question comes LAST: the model gives the most weight to what it reads last,
    # so an explicit language request in the question must come after our default.
    return (
        f"Articles :\n\n{context}"
        f"Langue de réponse par défaut : {language_name(lang_code)}. "
        f"Si la question demande explicitement une autre langue, réponds dans cette langue.\n\n"
        f"Question : {question}"
    )


def generate(question: str) -> GenerationResult:
    logger.info("Question: %s", question)

    # Search with legal terms, but answer the question as it was asked
    search_question = rewrite_question(question)
    logger.debug("Rewritten question: %s", search_question)
    results = search(question=search_question, use_reranker=True)
    logger.debug("Retrieved %d chunks:", len(results))
    for rank, (chunk_id, score) in enumerate(results, start=1):
        logger.debug("  %d. %s (score %.3f)", rank, chunk_id, score)

    context = build_context(results)
    lang_code = detect_language(question)
    user_message = build_user_message(question, context, lang_code)
    logger.debug("User message sent to the model:\n%s", user_message)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    response = client.chat.completions.parse(
        model=MODEL, messages=messages, response_format=LLMAnswer
    )
    choice = response.choices[0]
    logger.debug("Finish reason: %s", choice.finish_reason)
    if response.usage:
        logger.debug(
            "Tokens: prompt=%d, completion=%d",
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
        )

    llm_answer = choice.message.parsed
    if llm_answer is None:
        raise ValueError(
            f"No structured answer (finish_reason={choice.finish_reason}, "
            f"refusal={choice.message.refusal!r})"
        )
    logger.info("Refusal: %s", not llm_answer.answerable)
    return GenerationResult(llm_answer=llm_answer, retrieved=results)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    for noisy in (
        "httpx",
        "httpx2",
        "httpcore",
        "openai",
        "urllib3",
        "sentence_transformers",
        "huggingface_hub",
        "filelock",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    test_questions = [
        "I'm a manager, and my employee is asking me for a day off. Am I allowed to refuse his request? Please answer in arabic",
        "I'm a manager, and my employee is asking me for a day off. Am I allowed to refuse his request?",
        "Chez KFC, la période d'essai est-elle obligatoire ?",
    ]

    with open("answers.md", "w", encoding="utf-8") as f:
        for question in test_questions:
            generation_result = generate(question)
            print(f"\n{generation_result.llm_answer.answer}\n")
            f.write(f"## {question}\n\n{generation_result.llm_answer.answer}\n\n")
            f.write("Retrieved:\n\n")
            f.writelines(
                f"- {chunk_id} ({score:.3f})\n"
                for chunk_id, score in generation_result.retrieved
            )
            f.write("\n")
