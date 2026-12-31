# RAG on French Labor Law

Ask a question about French labor law and get an answer that **cites the articles it relies on**, or a clear refusal when the law it has access to does not answer.

Built from scratch, without a RAG framework, and **evaluated at both stages**: retrieval and generation.

**Live demo: [rag.cedraforge.dev](https://rag.cedraforge.dev)**, on 457 articles of the Code du travail

![CI](https://github.com/Mohamad04/rag-droit-du-travail/actions/workflows/build.yml/badge.svg)

## Results

**Retrieval** (457 articles, 25 questions that have an answer in the corpus)

| Setup | Hit@1 | Hit@5 | Recall@5 | MRR |
|-------|-------|-------|----------|-----|
| Embeddings only (`multilingual-e5-small`) | 0.40 | 0.60 | 0.58 | 0.469 |
| + cross-encoder reranking of the top 10 | 0.36 | 0.72 | 0.65 | 0.488 |
| **+ question rewritten in legal terms** (mean of 12 rewrites) | **0.52** | **0.83** | **0.78** | **0.628** |

Employees do not speak like the law: they write "virer" or "bosser", while the Code du travail says "rompre le contrat" and "travail effectif". Rewriting the question before searching finds an expected article in the top 5 for 83% of the questions instead of 72%.

**Generation** (457 articles, 30 questions, mean ± standard deviation over 10 runs)

| Metric | Score |
|--------|-------|
| Correct answer/refuse decision | 90% ± 4 |
| Expected articles cited | 72% ± 5 |
| Invented citations | 0 in 300 answers |

Most missing articles are lost by the search, not by the LLM: 82 of 97 were never in the five articles it received.

The tested alternatives, the failures and the reasons behind each choice are in the [experiment log](docs/experiments.md).

### Fixed RAG vs agent on a held-out test set

60 new questions, never used to tune the system: 30 answerable, 30 that must be refused. Mean of 3 runs, with the original embeddings and with the [fine-tuned ones](#fine-tuned-embeddings).

| | RAG, original | Agent, original | RAG, fine-tuned | Agent, fine-tuned |
|---|---|---|---|---|
| Correct answer/refuse decision | 88% | 91% | **92%** | 91% |
| - answerable questions | 91% | 100% | 100% | 100% |
| - questions to refuse | 84% | 82% | 83% | 82% |
| Expected articles cited | 77% | 93% | 91% | **99%** |
| Invented citations | 0 | 0 | 0 | 0 |

One question at a time, the RAG takes about 5 s and the agent about 8 s.

- **Better embeddings bring the simple RAG close to the agent:** with them, it no longer refuses a question it could answer. It is the default mode of the app.
- **The agent still finds slightly more articles**, because it can search several times.
- **Refusals do not improve:** every version still answers about one in six of the questions it should refuse, often when an article covers the topic but not the question.

Limits: with 60 questions, gaps of a few points are within the margin of error. The agent also reads more articles than the RAG, so part of its gain may come from that. Most questions were drafted with an LLM and only partly checked by hand.

### Fine-tuned embeddings

`multilingual-e5-small` was fine-tuned on 2,173 synthetic questions generated from the 457 articles. Questions too close to the evaluation sets were removed first. Expected article in the top 5, on the 30 answerable held-out questions:

| Setup | Original | Fine-tuned |
|---|---|---|
| Embeddings only | 50% | **67%** |
| + reranking | 53% | **70%** |
| + reranking and rewriting (mean of 3 runs) | 77% | **93%** |

The app now uses the fine-tuned model, published on [Hugging Face](https://huggingface.co/Mohamad04/e5-small-travail). The retrieval and generation tables at the top of this page were measured with the original one.

Limit: the training questions cover the same articles as the test, so the gain on unseen articles is unknown.

## How it works

The default mode is a fixed pipeline:

```mermaid
flowchart LR
    Q[Question] --> W[LLM rewriting<br/>in legal terms]
    W --> E[Embedding search<br/>top 10]
    E --> R[Cross-encoder<br/>reranking, top 5]
    R --> L[LLM<br/>structured output]
    L --> C[Citation check<br/>against retrieved articles]
    C --> A[Answer + cited articles,<br/>or refusal]
```

- **Rewriting:** an LLM turns the question into one French sentence with legal vocabulary. Only the search uses it: the answer is written from the original question, in its language.
- **Chunks:** one article per chunk, preceded by its section path, such as `Contrat de travail à durée déterminée > Conclusion et exécution du contrat > Période d'essai`. The path separates articles that share a section name.
- **Search:** normalized embeddings from `e5-small-travail`, the fine-tuned `multilingual-e5-small`, and cosine similarity over a NumPy matrix. The best 10 articles are re-scored by `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, and 5 are kept.
- **Generation:** `gpt-5.4-mini` fills a Pydantic schema with two fields, `answerable` and `answer`. The refusal decision is read from a boolean, not guessed from the text.
- **Citations:** extracted from the answer, then matched with the retrieved articles. The interface only shows articles that were both retrieved and cited, with their full text.
- **Language:** the answer follows the language of the question.

### Agent mode

A checkbox on the web page replaces this pipeline with an agent (`src/agent.py`). The same LLM receives the search as a tool, with the same embeddings and reranker but no separate rewriting step. It writes its own queries, searches again when part of the question is not covered, and must answer after 5 steps at most. Its citations are checked in the same way.

## API and deployment

| Part | Choice |
|------|--------|
| API | FastAPI: `POST /ask`, with questions limited to 3 to 500 characters and an optional `mode`: `rag` (default) or `agent` |
| Rate limit | 5 questions per minute per visitor, sliding window, in memory |
| Image | Docker, with the index and both models included, so startup needs no download |
| Dependencies | CPU-only PyTorch: the environment went from 5.9 GB to 1.6 GB |
| CI/CD | GitHub Actions runs the tests, builds and publishes the image, then deploys it to Azure. Access uses OpenID Connect, so no Azure password is stored |
| Hosting | Azure Container Apps, one instance kept running because a cold start took 65 seconds, OpenAI key stored as a secret |

The rate limiter keeps its counters in memory, so the app runs as a single instance. Several instances would need a shared store such as Redis.

## Limitations

- **Partial corpus:** 457 articles from 17 chapters (contracts, dismissal, working time, leave, parenthood, harassment, minimum wage). Decrees and collective agreements are not included.
- **Small evaluation sets:** 30 questions to tune the system and 60 held out. In the first set, retrieval was scored on 25 questions, so one question moves hit@1 by 4 points. Half of that set was prepared with an AI assistant, partly from situations found on public forums.
- **Rewriting is not deterministic:** the same question can be searched with different words, so its scores are averages. A first single run gave a hit@1 of 0.76, far above the average. A rewrite can also change the meaning of a question, and it costs a second LLM call.
- **Questions that need two articles:** in the default mode, the single search often finds the specific rule and misses the general one, such as the extra leave days for a child without the 2.5 days per month.
- **Clumsy endings:** an answer that is already complete sometimes ends by listing what the articles do not say.
- **Long articles:** at least three articles exceed the 512 tokens read by the embedding model, so their end is invisible to the search.
- **A cited article is not always a well-used one:** the checks confirm that citations exist, not that every sentence is faithful to them.
- This is a learning project. Its answers are not legal advice.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and an OpenAI API key in a `.env` file (`OPENAI_API_KEY=...`).

```bash
uv sync
uv run python src/build_index.py
uv run uvicorn api:app --app-dir src --reload
```

Then open <http://127.0.0.1:8000>. With Docker:

```bash
docker build -t rag-droit-du-travail .
docker run --rm -p 8080:8080 --env-file .env rag-droit-du-travail
```

Tests: `uv run pytest`

## Reproduce the evaluation

```bash
uv run python src/build_raw_corpus.py               # download and select the articles
uv run python src/build_corpus.py
uv run python src/build_chunks.py --strategy v2
uv run python src/build_index.py
uv run python src/evaluate.py                       # retrieval metrics, calls the LLM to rewrite
uv run python src/multi_run.py --name my_prompt     # 10 generation runs, calls the LLM
uv run python src/analyze_runs.py --name my_prompt  # which questions fail, and how often
```

On the held-out test set, with the RAG or the agent:

```bash
uv run python src/evaluate.py --questions eval/test_questions.jsonl
uv run python src/multi_run.py --name my_rag --runs 3 --questions eval/test_questions.jsonl
uv run python src/multi_run.py --name my_agent --agent --runs 3 --questions eval/test_questions.jsonl
uv run python src/score_by_class.py --name my_agent --questions eval/test_questions.jsonl  # questions to answer vs to refuse
```

All the commands in this section use the fine-tuned model. To measure the original one, set `MODEL_NAME` to `intfloat/multilingual-e5-small` in `src/build_index.py`, then rebuild the index. Reranking and rewriting are switched on and off at the top of `src/evaluate.py`.

The fine-tuning script is `src/train_embeddings.py`. It needs a GPU and the `accelerate` package, which is not in the project dependencies.

Generation and scoring are separate: the LLM answers are saved once, then scored as often as needed for free.

## Next steps

- Search with the original question and three rewrites, then merge the rankings: recall@5 rises from 0.78 to 0.84 in the experiments, but this is not in the app yet
- Improve the answer prompt
- Ask the user for a missing detail, such as the type of leave or the business sector
- Split the articles that are too long for the embedding model

## Project structure

```
data/      legal texts, corpus, chunks and training questions
eval/      tuning and held-out questions, saved runs
src/       pipeline, agent, evaluation, fine-tuning and API
tests/     unit tests
web/       interface
docs/      experiment log
```