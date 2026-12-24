# RAG on French Labor Law

Ask a question about French labor law and get an answer that **cites the articles it relies on**, or a clear refusal when the law it has access to does not answer.

Built from scratch, without a RAG framework, and **evaluated at both stages**: retrieval and generation.

**Live demo: [rag.cedraforge.dev](https://rag.cedraforge.dev)** (the first request can be slow: the app sleeps when nobody uses it)

![CI](https://github.com/Mohamad04/rag-droit-du-travail/actions/workflows/build.yml/badge.svg)

## Results

Measured on 15 questions in French and English, written from the explanations on service-public.fr. Ten have an answer in the corpus, five do not and test whether the system refuses.

**Retrieval** (10 answerable questions)

| Setup | Hit@1 | Recall@5 | MRR |
|-------|-------|----------|-----|
| Embeddings only (`multilingual-e5-small`) | 0.60 | 0.75 | 0.670 |
| **+ cross-encoder reranking of the top 10** | 0.60 | **0.95** | **0.783** |

**Generation** (15 questions, mean ± standard deviation over 10 runs)

| Metric | Score |
|--------|-------|
| Correct answer/refuse decision | 94% ± 2 |
| Expected articles cited | 84% ± 3 |
| Invented citations | 0 |

The tested alternatives, the failures and the reasons behind each choice are in the [experiment log](docs/experiments.md).

## How it works

```mermaid
flowchart LR
    Q[Question] --> E[Embedding search<br/>top 10]
    E --> R[Cross-encoder<br/>reranking, top 5]
    R --> L[LLM<br/>structured output]
    L --> C[Citation check<br/>against retrieved articles]
    C --> A[Answer + cited articles,<br/>or refusal]
```

- **Search:** normalized `multilingual-e5-small` embeddings and cosine similarity over a NumPy matrix. The best 10 articles are re-scored by `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, and 5 are kept.
- **Generation:** `gpt-5.4-mini` fills a Pydantic schema with two fields, `answerable` and `answer`. The refusal decision is read from a boolean, not guessed from the text.
- **Citations:** extracted from the answer, then matched with the retrieved articles. The interface only shows articles that were both retrieved and cited, with their full text.
- **Language:** the answer follows the language of the question.

## API and deployment

| Part | Choice |
|------|--------|
| API | FastAPI: `POST /ask`, with questions limited to 3 to 500 characters |
| Rate limit | 5 questions per minute per visitor, sliding window, in memory |
| Image | Docker, with the index and both models included, so startup needs no download |
| Dependencies | CPU-only PyTorch: the environment went from 5.9 GB to 1.6 GB |
| CI | GitHub Actions runs the tests, then builds and publishes the image |
| Hosting | Azure Container Apps, scaled to zero when idle, OpenAI key stored as a secret |

The rate limiter keeps its counters in memory, so the app runs as a single instance. Several instances would need a shared store such as Redis.

## Limitations

- **Small corpus:** 20 articles, on the trial period and paid leave. Everything else is refused, and it is being extended.
- **Small evaluation set:** with 10 scored questions, one question moves hit@1 by 10 points. Small differences between setups should not be over-interpreted.
- **Known failure:** "la période d'essai, c'est un jour férié ?" is often refused although `L1221-20` answers it.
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
uv run python src/evaluate.py                       # retrieval metrics
uv run python src/multi_run.py --name my_prompt     # 10 generation runs, calls the LLM
uv run python src/analyze_runs.py --name my_prompt  # which questions fail, and how often
```

Generation and scoring are separate: the LLM answers are saved once, then scored as often as needed for free.

## Next steps

- Extend the corpus and the evaluation set
- Hybrid search (BM25 + embeddings), compared with the current setup
- An agent that can search several times and calculate, compared with this fixed pipeline

## Project structure

```
data/      legal texts, corpus and chunks
eval/      questions, saved runs
src/       pipeline, evaluation and API
tests/     unit tests
web/       interface
docs/      experiment log
```