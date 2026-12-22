> Historical record. See [release checks](RELEASE-CHECKLIST.md) and [subsequent reviewer results](REVIEWERS.md) for updates.

# GraphRAG | Technical audit

## 01 / Decision and scope

**Keep the retrieval engine as the portfolio centerpiece.** The strongest result is a paired experiment that removes passage links while holding the question, candidate documents, features, ranker and evidence budget fixed. This supports a concrete engineering claim. A general question-answering or production-readiness claim would be premature.

| Evidence | What the review established |
| --- | --- |
| Baseline | December 17 reconstructed release candidate, preserved separately. Original archive SHA-256 in results/audit-replay.json. No Git history assumed. |
| Retrieval | Reproduced the HotpotQA comparison on 1,000 questions and the earlier 60-question paired MuSiQue comparison. Ran two new five-method experiments. |
| Reliability | 209 tests before, 236 after, plus four subtests in each run. All passed. Thirteen targeted cases failed against the old code and passed after fixes. |
| Runtime | Clean Python 3.12 installation on Linux. Chromium exercised sample indexing, path, citation, missing answer, workspace deletion and benchmark display. |
| Limits | No live quota-consuming requests, independent human judgments, Windows execution, Docker build, public deployment or remote CI run in this audit. |

### The business problem

A reviewer might need to connect an owner, an operating company, a facility and a resource dependency across reports. A direct query can miss the middle entity. A system that returns the source chain can reduce the search burden and expose a missing link before someone relies on an answer. That is the practical hypothesis. The fictional industrial example demonstrates the workflow. It does not measure cost savings, actual analyst adoption or field accuracy.

### What to retain

Keep source offsets, typed edges with direction and denials, the distinction between factual links and discovery hints, explicit fallback labels, ID manifests, failure records and the no-key demo. Preserve the negative generation results. They explain why the system presents evidence first.

### What to stop claiming

Do not combine HotpotQA and MuSiQue into one accuracy number. Do not call 50.83% answer accuracy, 100% citation faithfulness, or an unseen-document result. All three would misstate what was measured. This review covers the saved candidate and its descendants, not unsaved edits on another computer.

## 02 / Architecture and engineering choices

### Follow one request through the system

1. **Ingest.** src/chunking.py parses TXT, Markdown, PDF or DOCX. It hashes document identity and stores page, source and character offsets. A page is split into 220-word windows with 35 words of overlap. PDF offsets identify parsed text, not coordinates in the rendered PDF. DOCX paragraphs and table rows have no reliable page number.
2. **Index.** src/document_api.py builds an expiring workspace. src/document_graph.py recognizes whole-sentence templates and explicit denials. src/graph_builder.py stores a NetworkX MultiDiGraph. It normalizes Unicode, case and whitespace. Distinct predicates coexist. Shared names alone cannot establish entity identity.
3. **Retrieve.** A separate graph connects chunks through headings and named mentions. TF-IDF scores exact terms and bigrams. Optional MiniLM adds semantic evidence. An explicit supported path can reserve source slots. Otherwise the ranker iteratively selects passages and uses their mentions for new probes.
4. **Answer.** The deterministic path parser follows at most four edges and checks conflicting paths. Optional Gemini synthesis proposes claims. Local checks validate citations and dependencies, and a second model call reviews support. A model planner may add a call for unsupported patterns. A missing answer, a provider failure and an abstention are distinct outcomes.
5. **Inspect.** The browser displays source passages, path steps, retrieval reasons and a TF-IDF comparison. Source selection and answer generation remain separable.

### Boundaries that matter

The graph for explicit paths, the passage graph for retrieval, HotpotQA's title graph and the public web selector are different implementations. Benchmark results cannot be transferred between them. The older protected API and Streamlit lab use pipeline.py, an extraction cache and atomic JSON publication. The document service keeps transient sessions and has no database requirement. Greedy modularity uses a weighted undirected projection. Its reports are extractive.

### Capacity and cost

Local ingestion caps files and chunks, but document parsing happens before the chunk limit. The in-memory store is process-local and one document operation runs at a time. Links compare chunk pairs before pruning, so graph construction has a quadratic pair count. At 80 chunks there are 3,160 unordered pairs and at most 640 directed retained neighbors. Text processing and community detection add work. Simply increasing the cap or adding workers would invalidate current assumptions.

## 03 / Retrieval mathematics and model choice

### How the frozen iterative policy ranks

The lexical encoder uses English stop words, sublinear term frequency and L2-normalized unigrams and bigrams. A dot product gives cosine similarity. MiniLM mean-pools non-padding tokens and normalizes vectors. It uses a quantized CPU ONNX model, 96-token truncation and 42-word passage windows with stride 34. The maximum query-window cosine represents a chunk. Longer chunks can receive more opportunities to match.

For each probe, min-max normalize lexical and neural scores independently across candidates. A constant row maps to zero. With MiniLM active, combine 0.35 lexical and 0.65 neural. Otherwise use the lexical row alone. There is one original query and up to three clause probes. The frozen diverse policy in src/iterative_retrieval.py uses:

```text
base = 0.78 full + 0.22 best_clause + 0.20 exact_heading
frontier = max(link_strength * novelty * (0.55 + 0.45 probe_match))
score = 0.85 base + 0.85 frontier + 0.35 gain - 0.35 duplicate
```

If there are no separate clauses, the full query substitutes. Gain is the largest positive improvement over already covered clause scores. Duplicate is a binary same-heading or same non-null page penalty. Reused query mentions have novelty 0.72, others 1. A round probes up to four linked mentions with the least-covered clause. At most eight outgoing passage neighbors are retained. Selection is greedy with deterministic input-order ties and a hard maximum of ten rounds.

### What these numbers mean

These are relative ranking scores, not probabilities. They can exceed one. Min-max scaling can amplify weak variation, so candidates without link support, lexical hits or sufficient neural similarity are excluded. A graph link can still amplify a distracting name. The diverse policy won a three-way development comparison on 30 questions, breaking a tie on complete coverage with mean recall. No new weights were selected on the new audit cohorts.

### Why no additional training?

The core contribution is inference and evaluation. The original frozen encoder is small enough for CPU use and reduces dependence on provider calls. The project did not train MiniLM or Gemini. Training a reranker would require a separate source-disjoint dataset, reliable negatives, a new evaluation reserve and a compute budget. Improving evidence evaluation comes first.

## 04 / Experimental design and reproduction

### Reproduced earlier measurements

| Benchmark | Baseline | Comparison | Interpretation |
| --- | --- | --- | --- |
| HotpotQA distractor dev, 1,000 | 69.60% complete, 84.25% recall | 81.00% complete, 90.15% recall | One-hop title mentions plus text versus TF-IDF at five paragraphs |
| MuSiQue-Full dev, 60 | Adaptive 24/60, 72.78% recall | Iterative 33/60, 80.97% recall | Two graph policies at five chunks, 95% paired interval +5.0 to +26.7 pp |

The original HotpotQA runner reserves 200 questions with seed 42, then samples 1,000 from the remainder with seed 43. All six lexical and graph metric combinations at k = 2, 3 and 5 matched before and after. The historical dense comparison was not rerun. The MuSiQue runner reproduced every non-timing CSV field across 120 method-question rows before and after. Neither historical result isolates a passage-link effect.

### New test design

The primary plan excluded 773 earlier or reserved pair IDs, excluded normalized duplicate questions and sampled 40 answerable cases each at two, three and four hops. Seed 20261221, pinned MuSiQue-Full v1.0 dev file and model bytes. Each example supplies 20 paragraphs. Title and text enter the index. Reference answers, support labels, decomposition and answerability do not enter scoring features. Plans were saved before ranking. This is an internal freeze rather than third-party preregistration.

Five methods see identical chunks. TF-IDF retains positive similarities. MiniLM uses each chunk's best window cosine. Adaptive and Iterative use frozen policies. The matched ablation passes empty adjacency lists to Iterative, disabling both expansion and link-derived probes. A supported typed path would stop this experiment. Removing links does not estimate savings in graph construction because features are shared.

### Scoring

Let G be the set of gold paragraph IDs and R the distinct parent paragraphs represented by up to five retrieved chunks. Recall is the question mean of |G intersect R| / |G|. Complete is the mean of the indicator G is a subset of R. Duplicate chunks cannot earn extra credit. A partial passage can still count, even when the selected text misses the relevant sentence. These are evidence proxies.

## 05 / Results, overlap and failure analysis

| Method | Recall@5 | Complete@5 | 2 hops | 3 hops | 4 hops |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF | 56.94% | 25/120 | 17 | 6 | 2 |
| MiniLM | 58.47% | 30/120 | 20 | 8 | 2 |
| Adaptive | 67.29% | 41/120 | 26 | 12 | 3 |
| Iterative without links | 62.01% | 32/120 | 20 | 10 | 2 |
| Iterative with links | 77.36% | 61/120 | 29 | 23 | 9 |

Each hop column counts successes out of 40. The main comparison produced 30 wins, one loss and 89 ties. The difference is (30 - 1) / 120 = **+24.17 percentage points**. A paired percentile bootstrap with 10,000 draws resamples question differences within each hop stratum. Its 95% interval is +16.67 to +32.50 points. The two-sided exact discordant-pair test gives p about 2.98e-8. Question dependence through reused content may narrow uncertainty estimates. Other comparisons are descriptive.

### The overlap problem

New question IDs do not ensure new evidence. Of 120 cases, 95 share a component question ID with prior pools and 104 share an exact supporting paragraph with at least one prior candidate, including distractors. All 40 four-hop questions have support overlap. This is possible evaluation contamination, not proof of training leakage.

The secondary two-hop study excluded the earlier 893 IDs, repeated normalized questions, shared component IDs and exact supporting paragraphs seen anywhere in the earlier candidate pools. It also prevented reuse of support text or components among the 60 selected cases. With links, 45/60 were complete versus 20/60 without, a gain of 41.67 points (27 wins, 2 losses, 31 ties, 95% interval +28.33 to +56.67). This easier, filtered cohort was designed after the primary overlap audit. Distractors, near-duplicates and pretraining overlap remain possible. No equivalent four-hop claim is warranted.

### When links hurt

The main regression, 2hop__510679_57816, followed "studies" to an unrelated law school and displaced the required paragraph. In the secondary set, "December" linked a runner to a basketball player, and "vehicle" drew an aircraft query into armored vehicles. Generic mentions deserve a development-only specificity test. Never patch these names into a blacklist and rescore the same examples as independent.

## 06 / Reliability, performance and remaining risk

### Fixes validated against the original candidate

- **Wrong status.** src/search.py previously marked a model abstention as answered. The protected API and Streamlit now preserve the abstained status. Provider errors remain separate.
- **False typed facts.** Chunk boundaries could turn a conditional or qualified phrase into a complete assertion. The local extractor now checks page boundaries and ignores clipped fragments. It also recognizes more explicit denials, including founder, supply, manufacturing and water-source variants. Unrecognized paraphrases and cross-page qualifications remain possible.
- **Weak evidence checks.** A sign, percent sign or decimal could disappear during matching. The numeric checks now preserve these distinctions. A bridge must occur within an individual quote on both sides of the dependency. Disconnected snippets cannot be concatenated to invent it. Text checks cannot distinguish every unit, entity or negation.
- **Measurement integrity.** The diagnostic scorer rejects inconsistent answer flags, missing citations and group mismatches. Frozen reviews rescore with the same metrics. A historical file lacks two later timing metadata fields. The regression test compares every original field. Old diagnostic records remain old results.

### CPU optimization

Repeated TF-IDF fits across clauses and ranking rounds were unnecessary. The revised implementation caches the sparse matrix in the document workspace and batches both clause and frontier transformations. Cache memory lasts for the workspace lifetime. No application-wide document cache was added.

| Run order | Median ms | p95 ms |
| --- | ---: | ---: |
| Original A | 15.81 | 23.71 |
| Updated B | 2.30 | 4.37 |
| Updated B | 2.60 | 4.49 |
| Original A | 19.07 | 32.14 |

Each run used the same 60 earlier questions with five measured warm repeats each and no encoder. All four selected-ID and rounded-score digests matched. The primary neural run also matched all 600 ranked paragraph-and-length lists before and after. Timings are local microbenchmarks. They exclude initial links, dense inference, parsing, API, UI and generation. The earlier full neural rerun spent about 746 ms median preparing features, including first passage encoding, so this does not imply a comparable end-to-end speedup.

### Integration

A 20-page generated PDF yielded 22 chunks. All five retrieved excerpts were located on their source pages. Chromium 141 exercised the key-free fallback. Real MiniLM ran in separate CPU processes with socket access blocked. The provider paths used mocks or archived outputs.

## 07 / Generation and literature review

### Evidence before fluency

The Adaptive pilot yielded 3/6 label-correct answers and 2/6 fully grounded answers. A later Iterative pilot abstained on all 12 contexts. They used different questions, so neither is a paired win. A follow-up fixed-context diagnostic returned zero answers on six retrieved contexts and two on six gold contexts. Only one gold-context answer was fully grounded. Even perfect paragraph recall is insufficient.

| Earlier paired diagnostic | Iterative | Span |
| --- | ---: | ---: |
| Label-correct answers | 1/6 | 3/6 |
| Fully grounded correct | 1/6 | 1/6 |
| Correct unanswerable abstentions | 6/6 | 5/6 |
| Individually supported citations | 4/4 | 8/15 |

The 24 jobs used six answerable and six matched unanswerable contexts per method. Five pairs were curated from public material and one was fictional. Both methods fully succeeded only on the fictional example. The grader was AI-assisted. Exact quotes preserve provenance but do not establish entailment. A date can be genuine yet refer to the wrong series. The application anchor guard rejected that known case after review. This is regression evidence only. No new paid answers were generated or independently graded in this audit.

### Research context

- [Edge et al., From Local to Global](https://arxiv.org/abs/2404.16130) studies global corpus questions using community summaries. Here extractive communities are an auxiliary view. The main experiments concern local evidence retrieval.
- [HippoRAG 2, ICML 2025](https://proceedings.mlr.press/v267/gutierrez25a.html) integrates passages with graph-based memory and Personalized PageRank. This project uses bounded greedy exploration. A diffusion baseline would test whether that local choice sacrifices useful paths.
- [RAG vs. GraphRAG](https://arxiv.org/abs/2502.11371) motivates separate retrieval and task-level comparisons. There is no direct state-of-the-art comparison under identical data, inference and cost budgets here.
- [MuSiQue](https://aclanthology.org/2022.tacl-1.31/) constructs multi-step questions from components. Reused component IDs are a reason to inspect overlap. [HotpotQA](https://aclanthology.org/D18-1259/) provides supporting facts for evidence evaluation.
- [ALCE](https://aclanthology.org/2023.emnlp-main.398/) motivates scoring answer quality and attribution separately. This project's strict review rubric is locally defined. It is not an official ALCE score.

## 08 / Prioritized roadmap

**P0 / Completed.** Preserve the candidate, establish red tests, fix evidence handling, isolate the passage-link contribution and freeze row-level ledgers. CPU only. Compatibility risks were reduced by rerunning the historical comparison, checking the 600 new selections and scoring stored generation reviews on copies. New CI checks are configured. The clean extracted package must pass its local test suite before distribution.

**P1 / Validate the use case.** Recruit two independent readers with permission to use non-sensitive, representative reports. Write 20 realistic questions, including missing facts and contradictory updates. Freeze acceptable answers and evidence first. Randomize which tool each reader sees first. Compare manual lookup, TF-IDF and the graph interface. Record time to a correct cited answer and errors. Proposed pilot gate: at least 20% lower median time with no increase in wrong answers. Small samples and learning effects limit external claims. CPU and reviewer time only.

**P1 / Assess generation before expanding it.** First blind and double-grade the existing 24 outputs. Adjudicate disagreements about individual versus joint support. Then reserve fresh matched pairs, freeze the model, prompt, budget and grader guide, and estimate sample size from expected discordance. A 30-pair exploratory pilot with two methods and up to three calls per context per method would cost at most 360 initial calls. Require a pre-approved budget, record failures, and report uncertainty. Do not promote a new generator unless grounded correctness improves without exceeding a predefined false-answer tolerance. Always retain evidence-only mode.

**P1 / Investigate weak links and four-hop failures.** Collect development data from new sources. Compare full links against a document-frequency penalty, a heading-only graph and a sparse lexical baseline such as BM25. Freeze one candidate. Test on another untouched source collection at the same k. Require a positive paired interval on complete coverage with no material regression in shorter paths. Expect CPU minutes to hours depending on corpus size. Over-pruning rare aliases is the main risk. This is a future experiment, not a change to the audited policy.

**P2 / Operationalize only if needed.** Verify Docker and Windows after clean extraction, then profile cold/warm latency, peak memory and queue behavior on actual hardware. Before hosting, isolate file parsers, add tenant authorization, deletion tests and cost controls. Index mentions with postings before raising the chunk cap. Adopt a graph database only if measured workload requires persistent concurrent traversal.

**Defer.** Fine-tuning, autonomous agents, a new UI and hierarchical summaries add cost without resolving today's main evidence gap. The stopping point for the portfolio is a reproducible local retrieval study. The stopping point for deployment is substantially higher.
