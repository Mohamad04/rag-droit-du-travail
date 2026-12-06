# RAG on French Labor Law (droit du travail)

A retrieval-augmented generation (RAG) system that answers questions about French labor law, **built from scratch without frameworks** and **evaluated with metrics** at both stages: retrieval and generation.

> Status: work in progress. Retrieval, retrieval evaluation, generation with OpenAI (structured output, cited answers in the language of the question) and a first generation evaluation (refusal behavior) work. Next: citation metrics, an LLM judge for correctness and faithfulness, and a local model (Ollama).

## Goal

Understand every step of a RAG pipeline by implementing it myself, then measure how each design choice (chunking, embedding model, search method, prompt) affects quality. A second version built with LangChain will be compared against it on the same evaluation set.

## Scope

- **Corpus:** 20 articles of the *Code du travail*, from Légifrance (via the `louisbrulenaudet/code-travail` dataset), on two topics:
  - trial period (*période d'essai*): `L1221-19` to `L1221-26`
  - paid leave (*congés payés*): `L3141-1` to `L3141-12`

  Each article is stored as one text file named after its number (e.g. `L1221-19.txt`).
- **Evaluation set:** 15 questions in `eval/questions.jsonl` (French and English), written from the official explanations on service-public.fr. Each has an expected answer and the article(s) that should be retrieved.
  - 11 questions have expected articles: they are scored by the retrieval metrics.
  - 4 questions (q02, q11, q13, q15) have no answer in the corpus (`expected_articles` is empty): they test whether the system refuses correctly.

## Plan

1. Corpus collection ✅
2. Chunking (size and overlap studied as parameters): v1 done, other strategies to come
3. Embeddings with `sentence-transformers` ✅ (`multilingual-e5-small`, then `multilingual-e5-base`)
4. Vector search: NumPy cosine similarity ✅, then FAISS
5. Generation with an LLM, with source citations: OpenAI ✅, then a local model with Ollama
6. Evaluation
   - retrieval: hit rate and MRR ✅
   - generation: refusal decision and clean refusals ✅; citation recall, then an LLM judge for correctness and faithfulness
7. Comparison with a LangChain implementation

## Pipeline

| Step | Script | Output |
|------|--------|--------|
| Download articles | `src/build_raw_corpus.py` | `data/raw/*.txt` |
| Build corpus | `src/build_corpus.py` | `data/corpus.jsonl` |
| Chunk | `src/build_chunks.py --strategy v1` | `data/chunks_v1.jsonl` |
| Embed and index | `src/build_index.py` | `data/index/` (not versioned) |
| Search | `src/search.py` | top-k chunks for a question |
| Evaluate retrieval | `src/evaluate.py` | hit rate @1/3/5 and MRR |
| Generate | `src/generate.py` | cited answer for a question (test answers in `answers.md`) |
| Generate for evaluation | `src/evaluate_generation.py` | `eval/generations.jsonl` (one answer per question) |
| Score generation | `src/score_generation.py` | refusal decision accuracy, clean refusals |

Generation and scoring are separate on purpose: calling the LLM is the slow and paid step, so its outputs are saved once, and the scoring can be rewritten and rerun for free.

## Current configuration

**Retrieval**

- **Chunking v1:** one chunk per article, prefixed with `Article <id>:`.
- **Embedding model:** `intfloat/multilingual-e5-small`, with the `passage: ` prefix for documents and `query: ` for questions, normalized embeddings. (V2 tested `multilingual-e5-base`; switch `MODEL_NAME` in `src/build_index.py` and rebuild the index to use it.)
- **Search:** cosine similarity (dot product of normalized vectors) over a NumPy matrix, top 5.
- **Reranking (`use_reranker=True`):** the top `n_candidates=10` chunks are re-scored by the cross-encoder `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, and the best 5 are kept.

**Generation**

- **Model:** `gpt-5.4-mini` through the OpenAI API. The top 5 reranked articles are passed as context, each tagged with its id (e.g. `[L1221-23]`).
- **Structured output:** the response is forced into a JSON schema defined by the Pydantic model `LLMAnswer` (`src/schemas.py`), with two fields: `answerable` (whether the articles answer the question, even partly) and `answer` (the text shown to the user). The code reads the refusal decision from `answerable`, in any language, instead of matching a fixed sentence.
- **Citations:** the answer cites each claim inline with the article id in brackets. The list of cited articles is extracted from the text with a regex, so the text is the only source and the list can never disagree with it.
- **System prompt (in French):** answer only from the provided articles; when they answer at least in part, set `answerable` to true, cite every claim and say what is not covered; when they do not, set `answerable` to false, name the topic that is not covered, suggest where to look (service-public.fr, the collective agreement), and neither describe nor cite the provided articles.
- **Answer language:** the language of the question is detected in code with `langdetect` (falling back to French) and converted to a language name with `pycountry`. The user message gives it as the default answer language, followed by the question itself, placed last so that an explicit request in the question ("please answer in Arabic") overrides the default.

## Results

### Retrieval V1 (baseline)

Chunking v1 (one chunk per article) + `multilingual-e5-small` + NumPy cosine search, on the 11 scored questions (k = 5).

| Metric | Value |
|--------|-------|
| Hit rate @1 | 0.545 |
| Hit rate @3 | 0.727 |
| Hit rate @5 | 0.818 |
| MRR | 0.655 |

Questions where the expected article was not ranked first, with the top 5 retrieved (cosine score in parentheses):

| Question | Expected | Rank found | Top 5 retrieved |
|----------|----------|-----------|-----------------|
| q05: employer imposing a trial period not written in the contract | `L1221-23` | 2 | L1221-19 (0.878), **L1221-23 (0.875)**, L1221-26 (0.861), L1221-21 (0.860), L1221-22 (0.858) |
| q06: "Chez KFC, la période d'essai est-elle obligatoire ?" | `L1221-23` | 5 | L1221-21 (0.849), L1221-26 (0.847), L1221-22 (0.846), L1221-19 (0.841), **L1221-23 (0.839)** |
| q07: "la période d'essai, c'est la période pendant laquelle le salarié essaie l'entreprise ?" | `L1221-20` | none | L1221-26 (0.891), L1221-21 (0.879), L1221-19 (0.875), L1221-25 (0.865), L1221-22 (0.864) |
| q08: "la période d'essai, c'est un jour férié ?" | `L1221-20` | none | L1221-26 (0.855), L1221-22 (0.853), L1221-21 (0.853), L1221-25 (0.847), L1221-19 (0.846) |
| q09: manager refusing a day off (English) | `L3141-1`, `L3141-12` | 2 | L3141-6 (0.817), **L3141-12 (0.811)**, L3141-3 (0.804), L3141-7 (0.800), L3141-2 (0.799) |

Observations (the known problems of V1):

- **Scores barely discriminate.** Within a query, the top 5 scores span only 0.01 to 0.04 (e.g. 0.859 to 0.839 for q06), so the ranking among articles of the same topic is close to arbitrary.
- **Topic is found, article is not.** For q05 to q08 every retrieved article is a `L1221-*` trial-period article, and for q09 all are `L3141-*` paid-leave articles. The model recognizes the topic but does not pick the right article.
- **`L1221-20` is never retrieved** for q07 and q08, which are loosely phrased definition questions.
- Failures concentrate on vague or informal questions (q06, q07, q08) and the one English question (q09).
- With only 20 articles, a top 5 already covers 25% of the corpus, so hit rate @5 is optimistic. Hit rate @1 and MRR are the more informative numbers.
- With 11 scored questions, one question moves hit rate by about 9 points; treat differences between strategies cautiously.

### Retrieval V2 (better embedding model)

Only the embedding model changes: `intfloat/multilingual-e5-small` becomes `intfloat/multilingual-e5-base`. Chunking (v1, one chunk per article), search and questions are identical, so the comparison isolates the model.

| Metric | V1 (e5-small) | V2 (e5-base) |
|--------|---------------|--------------|
| Hit rate @1 | 0.545 | 0.455 |
| Hit rate @3 | 0.727 | 0.909 |
| Hit rate @5 | 0.818 | 0.909 |
| MRR | 0.655 | 0.667 |

Questions where the expected article was not ranked first, with the top 5 retrieved:

| Question | Expected | Rank found | Top 5 retrieved |
|----------|----------|-----------|-----------------|
| q04: can the maximum trial period durations be changed by agreement or contract | `L1221-22` | 3 | L1221-21 (0.874), L1221-19 (0.862), **L1221-22 (0.857)**, L1221-23 (0.854), L3141-10 (0.842) |
| q06: "Chez KFC, la période d'essai est-elle obligatoire ?" | `L1221-23` | 2 | L1221-21 (0.831), **L1221-23 (0.828)**, L1221-22 (0.826), L1221-26 (0.825), L1221-25 (0.817) |
| q07: "la période d'essai, c'est la période pendant laquelle le salarié essaie l'entreprise ?" | `L1221-20` | 2 | L1221-26 (0.856), **L1221-20 (0.855)**, L1221-21 (0.848), L1221-24 (0.842), L1221-25 (0.840) |
| q08: "la période d'essai, c'est un jour férié ?" | `L1221-20` | none | L1221-26 (0.828), L1221-21 (0.819), L1221-25 (0.816), L1221-22 (0.815), L1221-23 (0.811) |
| q09: manager refusing a day off (English) | `L3141-1`, `L3141-12` | 2 | L3141-6 (0.803), **L3141-12 (0.801)**, L1221-23 (0.791), L3141-2 (0.790), **L3141-1 (0.788)** |
| q14: new employee getting 2 leave days per month vs a 7-year colleague | `L3141-3`, `L3141-10` | 2 | L3141-4 (0.843), **L3141-3 (0.841)**, L3141-2 (0.839), L3141-7 (0.834), L1221-23 (0.833) |

Observations:

- **Recall improves, precision at rank 1 does not.** Hit rate @3 and @5 rise to 0.909 (10 of 11 questions have the expected article in the top 3), but hit rate @1 drops from 0.545 to 0.455 and MRR is nearly flat (0.655 to 0.667).
- **Fixed by the new model:** q05 is now ranked first, q06 moves from rank 5 to 2, q07 from none to 2.
- **Newly missed at rank 1:** q04 (rank 3) and q14 (rank 2) were rank 1 with e5-small.
- **Still failing:** q08 ("jour férié") is not retrieved in the top 5, and the score gaps stay tiny (0.00 to 0.03 between ranks 1 and 2), so ordering within a topic is still fragile.
- **Cross-topic noise appears:** `L1221-23` shows up in the top 5 of q09 and q14, which are paid-leave questions.
- On 11 questions, the @1 drop is one question (0.545 is 6/11, 0.455 is 5/11), so it is not strong evidence either way.

### Retrieval V3 (e5-small + reranker)

Retrieval keeps `multilingual-e5-small` with chunking v1. The top 20 candidates from vector search are re-scored by the cross-encoder `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, and the best 5 are kept.

| Setup | Hit@1 | Hit@3 | Hit@5 | MRR |
|-------|-------|-------|-------|-----|
| e5-small (V1) | 0.545 | 0.727 | 0.818 | 0.655 |
| e5-base (V2) | 0.455 | 0.909 | 0.909 | 0.667 |
| e5-small + reranker (V3) | 0.545 | 0.909 | 1.000 | 0.735 |

Observations:

- **Biggest win:** q07 and q08 are now ranked first. No earlier setup could do this (q08 was not even in the top 5 with either embedding model). This is the clearest evidence that the cross-encoder captures the intent of the question better than embedding similarity.
- **New failure mode: wrong-topic articles.** The reranker brings articles from the wrong topic into the results: `L1221-25` and `L1221-26`, both trial-period articles, appear in the top 3 of q09 and q14, which are about paid leave. This is also why q04, q09 and q14 got worse.
- **Why:** with `n_candidates=20` and only 20 chunks in the corpus, every article is a candidate, so the first stage filters nothing and the reranker alone decides, topic included. Hypothesis: the reranker helps with ordering only when the vector search has already narrowed the field. This is tested in V4.
- The reranker gives the best Hit@3, Hit@5 and MRR of the three setups, with the expected article in the top 5 for all 11 questions.
- Hit@1 is unchanged from V1 (0.545), so the overall gain is in getting the right article into the top ranks, not in always placing it first.
- It beats the larger embedding model (V2) on MRR (0.735 vs 0.667) without changing the index, at the cost of one cross-encoder call per candidate at query time.
- Same caveat as before: 11 questions, so one question is about 9 points.

### Retrieval V4 (reranker candidate count)

Same setup as V3 (`multilingual-e5-small`, chunking v1, same cross-encoder, k = 5); only `n_candidates`, the number of vector-search results passed to the reranker, changes.

| Setup | Hit@1 | Hit@3 | Hit@5 | MRR |
|-------|-------|-------|-------|-----|
| e5-small (baseline) | 0.545 | 0.727 | 0.818 | 0.655 |
| + reranker, 20 candidates | 0.545 | 0.909 | 1.000 | 0.735 |
| + reranker, 10 candidates | 0.545 | 1.000 | 1.000 | 0.758 |
| + reranker, 5 candidates | 0.455 | 0.818 | 0.818 | 0.621 |

Observations:

- **10 candidates is the best setup:** the expected article is in the top 3 for all 11 questions, and MRR is the highest so far. q07 and q08 stay at rank 1, and q09 improves from rank 4 to rank 2.
- **5 candidates is worse than the baseline:** q07 and q08 fail again because `L1221-20` is never in the embedding top 5 for them, so the reranker never sees it. Hit@5 equals the baseline (0.818) by construction, since with 5 candidates and k = 5 the reranker can only reorder.
- **The trade-off:** fewer candidates reduce wrong-topic articles (with 5, q09 and q14 contain only paid-leave articles), but too few cut out the right article. This is the core trade-off of two-stage retrieval: too many candidates let the reranker promote irrelevant articles; too few let the first stage drop the right one.
- With 10 candidates, a few wrong-topic articles still appear (`L1221-23` in q09, `L1221-25` in q14) but lower in the ranking.
- Same caveat: 11 questions, so each difference rests on one or two questions; the mechanism behind each change is what supports the conclusion.

### Generation: refusal behavior

**Expected behavior for unanswerable questions.** With 20 articles, the corpus cannot answer everything, so failing well is part of the quality. When no article answers the question, a good answer:

1. sets `answerable` to false;
2. says which topic is not covered, in the language of the question, and if possible where to look;
3. cites no article: citing articles about a different topic could make the user believe the law covers their case.

**Metrics** (`src/score_generation.py`, computed in code, no LLM needed):

- **Refusal decision accuracy:** `answerable` is compared with whether the question has expected articles, over all 15 questions.
- **Clean refusals:** among the answers the model refused (`answerable` false), the share that cite no article. It is counted over the model's actual refusals, not over the questions that should be refused, so that a wrong refusal that cites articles is also caught; whether refusing was right is the first metric's job.

**How the design evolved**

- **Free text with a fixed refusal sentence** (first version): the model had to reply with an exact sentence when the corpus did not answer. Only 1 or 2 of the 4 unanswerable questions got it, depending on the run: the others received partial answers citing unrelated articles. The fixed French sentence also conflicted with answering in the language of the question.
- **Structured output** (`answerable` + `answer` + a `citations` list): refusal decisions became reliable, but the `citations` field and the brackets in the text often disagreed (e.g. q02: empty list, four articles cited in the text). Two copies of the same information written by the model drift apart, so the field was removed and citations are now extracted from the text.
- **Conflicting rules:** the prompt said both "cite the source of every claim" and "cite no article when refusing". Refusals kept describing the provided articles ("they cover the trial period…"), which is a claim, so the first rule won: **0/4 clean refusals**. The fix was to scope the citation rule to answers only, and to tell the model not to describe the provided articles when it refuses.

**Results with the current prompt** (3 runs, since the outputs change from run to run):

| Run | Refusal decision accuracy | Clean refusals |
|-----|---------------------------|----------------|
| 1 | 12/15 | 5/5 |
| 2 | 14/15 | 5/5 |
| 3 | 15/15 | 4/4 |
| **Total** | **41/45 (91%)** | **14/14 (100%)** |

Observations:

- **Clean refusals are fixed systematically:** 14/14 over 3 runs, against 0/4 before removing the conflict between the rules.
- **q08 is the main weak spot:** "la période d'essai, c'est un jour férié ?" is wrongly refused in 2 runs out of 3. A loosely phrased question pushes the model to refuse even though `L1221-20` answers it.
- **q09 and q13 failed once each**, so they are noise around the decision boundary rather than systematic errors.
- **q09 is a retrieval problem:** `L3141-1`, one of its expected articles, is not in the retrieved top 5, so the model never sees it. In earlier runs it already answered that the articles do not say whether the manager can refuse, which is a refusal labeled as an answer.
- **q13 is borderline:** `L3141-5` mentions paternity leave, but only to count it as working time for paid leave, which the model sometimes treats as a partial answer.
- The previous prompt reached 15/15 on refusal decisions, but in a single run, so the comparison is not conclusive; the gain in clean refusals (0% to 100%) is clear.
- **Answer language works:** questions in English are answered in English and questions in French in French, and an explicit request ("please answer in Arabic") overrides the detected language.

## Project structure

```
data/raw/               legal texts, one file per article
data/corpus.jsonl       one JSON record per article
data/chunks_v1.jsonl    chunks produced by strategy v1
data/index/             embeddings and chunk ids (generated, not versioned)
src/                    pipeline code (schemas.py holds the Pydantic model for the LLM output)
eval/questions.jsonl    evaluation questions
eval/generations.jsonl  generated answers used for scoring
```

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Generation needs an OpenAI API key in a `.env` file at the project root (`OPENAI_API_KEY=...`; `.env` is git-ignored).

`data/raw/`, `data/corpus.jsonl` and `data/chunks_v1.jsonl` are versioned. Only `data/index/` must be generated. To run the whole pipeline from scratch:

```bash
uv run python src/build_raw_corpus.py      # downloads the articles into data/raw/
uv run python src/build_corpus.py          # builds data/corpus.jsonl
uv run python src/build_chunks.py          # builds data/chunks_v1.jsonl
uv run python src/build_index.py           # embeds chunks into data/index/
uv run python src/evaluate.py              # retrieval metrics: hit rate and MRR
uv run python src/search.py                # interactive search
uv run python src/generate.py              # answers the test questions, writes answers.md
uv run python src/evaluate_generation.py   # answers all evaluation questions, writes eval/generations.jsonl
uv run python src/score_generation.py      # generation metrics
```

Code style is checked with [ruff](https://docs.astral.sh/ruff/) (`uv run ruff check --fix` and `uv run ruff format`).

## Disclaimer

This is a learning project. Its answers are not legal advice.