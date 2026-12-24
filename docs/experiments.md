# Experiment log

Every configuration tested, with the observations made at the time. The current numbers are in the [README](../README.md).

> **Labels changed after these experiments.** q09 was later found to have no answer in the corpus and was relabeled as unanswerable. The tables below use the original 11 scored questions, so they are not directly comparable to the README, which scores 10.
>
> **The corpus also grew.** Everything before [From 20 to 457 articles](#from-20-to-457-articles) was measured on 20 articles.

## Retrieval V1 (baseline)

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

## Retrieval V2 (better embedding model)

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

## Retrieval V3 (e5-small + reranker)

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

## Retrieval V4 (reranker candidate count)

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

## Generation: refusal behavior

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

## Generation: prompt v1 vs v2 (10 runs each)

One run is not enough: across 10 runs, prompt v2 alternates between 14/15 and 15/15 correct decisions, so a lucky run looks perfect. Each prompt was therefore run 10 times on the 15 questions (`eval/runs/`), and the scores are reported as mean ± standard deviation.

Prompt v2 adds one sentence to the rule that decides whether a question is answerable: an article on the same topic that does not answer the question does not count as an answer, even a partial one.

| Metric | Prompt v1 | Prompt v2 |
|--------|-----------|-----------|
| Correct answer/refuse decision | 89% ± 3 | **94% ± 2** |
| Expected articles cited | **90% ± 4** | 84% ± 3 |
| Invented citations | 0 | 0 |

- With v1, the 17 wrong decisions came from q09 (9), q13 (6) and q08 (2).
- With v2, 9 wrong decisions remain, all on q08: the model now refuses a loosely worded question that `L1221-20` does answer.
- v2 was kept: for a legal assistant, answering from an article that does not apply is worse than refusing. The cost is a lower share of expected articles cited.

## From 20 to 457 articles

The corpus now covers 17 chapters of the Code du travail (`src/topics.py`). All 457 articles are in force according to the dataset. The same 10 scored questions are used, with their original labels (k = 5).

### Chunking v1 (one chunk per article)

| Setup | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR |
|-------|-------|-------|-------|----------|-----|
| e5-small only | 0.60 | 0.70 | 0.70 | 0.65 | 0.650 |
| + reranker, 10 candidates | 0.50 | 0.80 | 0.90 | 0.80 | 0.642 |
| + reranker, 30 candidates | 0.30 | 0.70 | 0.80 | 0.70 | 0.492 |

Observations:

- **Retrieval is harder, as expected.** With 20 articles, the reranker reached a recall@5 of 0.95 and an MRR of 0.783. A top 5 covered 25% of that corpus and now covers about 1%.
- **The new competitors are credible.** q10 (back from maternity leave, asking about paid leave) now attracts the maternity articles, and q08 ("un jour férié ?") attracts `L3133-1`, the article on public holidays.
- **The two stages succeed on different questions.** Embeddings alone rank q04, q10, q12 and q14 first, but miss q06 and q07. The reranker recovers q06 and q07, but loses the first place on the other four.
- **More candidates make the reranker worse.** Its scores are low and very close on real-life questions (-0.957, -1.039 and -1.084 for q12), so each additional article is another chance of a wrong order.

### Chunking v2 (article + section path)

Some articles share a section name: "Période d'essai" exists for open-ended contracts (`L1221-20`) and for fixed-term contracts (`L1242-10`). Chunking v2 adds the section path to the text, from the "Titre" level down and without numbering. The higher levels are almost the same for every article.

| Setup (reranker, 10 candidates) | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR |
|-------|-------|-------|-------|----------|-----|
| v1 | 0.50 | 0.80 | 0.90 | 0.80 | 0.642 |
| **v2** | 0.50 | 0.80 | **1.00** | **0.90** | **0.678** |

- **v2 is kept:** every question now has at least one expected article in the top 5.
- **q08 is found again**, at rank 3, and q12 moves from rank 3 to rank 2.
- **q04 and q10 each lose one place**, so the gain is not uniform.

### Number of candidates, again

The reranker reads a different text with v2, so the earlier conclusion had to be checked again.

| Candidates | Hit@5 | Recall@5 | MRR | `L1225-35` found | Search time |
|------------|-------|----------|-----|------------------|-------------|
| **10** | **1.00** | **0.90** | **0.678** | no | 0.6 s |
| 20 | 0.80 | 0.70 | 0.517 | no | 1.7 s |
| 30 | 0.80 | 0.70 | 0.508 | no | 2.7 s |
| 50 | 0.80 | 0.70 | 0.500 | yes | 4.2 s |

`L1225-35` answers an extra question, not included in the scores: "Je viens d'être père, à combien de jours de congé ai-je droit ?". The times are for this single question, on a laptop.

- **The section path does not fix the noise:** results already drop with 20 candidates.
- **The embedding search is the weak stage for this question.** It ranks `L1225-35` 36th, behind adoption and maternity articles. With 50 candidates, the reranker does place it in the top 5.
- **Better candidates are needed, not more.** Next test: hybrid search. "Père" is rare in the corpus, so an exact-word search such as BM25 should help this article enter the top 10.

### Limits of these measures

- With 10 questions, one question moves hit rates by 10 points.
- The labels were written for 20 articles. Some questions labeled as unanswerable now have an answer (q02, on maximum weekly working hours, is answered by `L3121-20`), and other questions may have new valid articles.
- At least three articles exceed the 512 tokens read by the embedding model: `L3132-25-3`, `L1242-2` and `L1222-9`. The end of their text is not searchable yet.