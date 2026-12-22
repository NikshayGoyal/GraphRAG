# When do passage links earn their cost?

22 December 2026 | [Baseline](https://github.com/NikshayGoyal/GraphRAG/tree/f08fb3082013af0683e64b8f54c257330dd97a7a) | [Plan and decisions](NEXT-AUDIT.md) | [Related work](RESEARCH.md) | [Evidence](../results/validation/)

**Keep the existing ranker for multi-step evidence inspection.** With two-hop MuSiQue questions, 85/120 had every supporting paragraph in five picks. Identical selection with the passage graph disabled achieved 43/120. The pre-audit and post-audit implementations generated identical selections for all ten configurations on all 130 new cases. The 35 percentage point difference measures a mechanism already present at baseline. The code changes here address two separate issues, contradictory evidence and repeated feature computation.

## Evidence and controls

A fresh local run at the published baseline passed 249 tests plus four subtests. From the original dataset and encoder we reproduced all five selections per question on both historical cohorts (120 and 60 cases, compared without wall time). On 1,000 HotpotQA development distractor questions, seed 43, the distinct title-based retriever reproduced 81.00% versus 69.60% Complete@5, and 90.15% versus 84.25% Recall@5. That experiment uses different graph and scoring code. Do not pool counts or interpret this as a document reader comparison.

The historical 120-question MuSiQue comparison included 104 cases with prior support text and 95 with reused components. This is exposure to a familiar benchmark, even without supervised learning. The 60-question transfer sample and 108-question deep study were already inspected. The new manifest excludes the union of 1,061 old pair IDs across those and earlier studies. This uses the same public development file, never an official held-out test.

The deterministic sampler uses seed 20261222 and considers three-hop rows first. For each answerable row exclude any repeated question, component ID or supporting text seen among **any** earlier candidate paragraphs, including the old unanswerable variants. Text comparison folds case and whitespace. Between new cases enforce distinct questions, supports and component IDs. One selected row's support occurs as a distractor in another new case. Aliases, repeated topics, paraphrases and pretraining exposure remain possible. No untouched four-hop cases remained. The primary sample contains 120 two-hop rows and a descriptive sample has ten three-hop rows. No policy changes were selected on these outcomes.

Each question has 20 supplied paragraphs concatenated as separate pages with headings, then the production chunker and CPU features. All methods get the same candidates, at most five chunks and 12,000 characters. Exclude typed-path reservations by raising on any supported trace. Only the question, text, heading and chunk metadata reach ranking. Gold indices enter scoring after ranking. Selection yields distinct chunks, potentially from the same parent. Every score below counts a parent once even when more windows are retrieved. Complete@k is the mean indicator that all gold parents occur in the first k. Recall@k averages the per-question fraction of gold parents present. These metrics can over-credit truncated passages and cannot certify that an answer is correct.

| Configuration | Complete@3 /120 | Complete@5 /120 | Recall@5 | Mean chars | Three-hop complete /10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 24 | 40 | 60.00% | 2464 | 1 |
| TF-IDF | 23 | 38 | 61.25% | 2301 | 1 |
| Quantized MiniLM | 22 | 42 | 65.42% | 2695 | 0 |
| BM25 + dense RRF | 24 | 37 | 62.50% | 2679 | 1 |
| Hybrid centroid feedback | 34 | 46 | 65.42% | 2597 | 0 |
| Iterative without links | 27 | 43 | 64.58% | 2575 | 3 |
| Permuted graph | 25 | 35 | 61.25% | 2437 | 1 |
| Graph with full query only | 66 | 81 | 80.83% | 2599 | 4 |
| Graph without neural scores | 68 | 80 | 79.58% | 2514 | 3 |
| Iterative graph | 71 | 85 | 82.92% | 2615 | 4 |

The simple methods are untuned controls. Shared features make this a quality comparison at a fixed context limit, not equal compute. RRF combines dense and nonzero BM25 ranks with 1/(60+rank). Feedback blends 75% of the initial normalized hybrid with 25% of a normalized TF-IDF centroid match, recomputed after each selection. The permuted diagnostic relabels graph endpoints once per question while retaining weights, mentions and degree distribution. It deliberately breaks the text-to-edge association. Removing links also removes the probes they trigger. Full-query-only drops clause rows from prepared features. Lexical graph removes neural **scores** after feature preparation, so the table gives no neural latency estimate.

## What survives uncertainty?

- Paired difference (85 - 43) / 120 = 35.00 percentage points. The pair table has 39 both complete, 46 linked-only, 4 control-only and 31 neither. Percentile interval +25.83 to +44.17 points from 10,000 resamples of the paired differences with seed 20261221. Under a symmetric discordance null, 46 of 50 wins gives two-sided exact p = 4.46e-10. Conditioning on these examples and assuming independent question units is material. Shared topics or distractors could make the interval optimistic.
- The linked method beats the best tested graph-free control by 39 questions, but a learned reranker or tuned hybrid remains a credible competitor. Each additional comparison is exploratory. No multiplicity adjustment was applied.
- The extra benefit of MiniLM is unresolved. Twelve wins and seven losses against lexical graph yield +4.17 points with interval -3.33 to +11.67. Removing clause probes costs four net successes with interval for the full advantage -0.83 to +8.33. Keep lexical fallback usable. Do not require a model download for the demo.
- Three-hop gain is one question, with two wins and one loss, interval -20 to +40 points and exact p = 1. Four-hop evidence comes from the old [deep diagnostic](DEEP-REVIEW.md) only. At five chunks the old full graph completed 40/108 there, and eight picks reached 65/108 with about 59% more characters. This is a budget trade, not a free accuracy gain.

## Where the graph fails

The two-hop sample has 2,451 chunks and 7,179 directed arcs after independent per-node pruning. In 98/120 cases some arc connects the two gold parents in at least one direction. Of those, 78 completed. Of the 22 without a direct arc, 7 completed. This is descriptive evidence of opportunity. A useful link can be wrong as a real-world relationship. We lack an independent ontology and annotated triples for measuring natural-corpus entity or relation F1.

Of 35 incomplete questions, 29 miss one parent and six miss both. Only one top-five list repeats a parent. A gold first selection still led to 24 misses, split between 13 with no direct gold connection and 11 with one. Of 19 questions starting off-target, eight recovered. A pure deduplication feature addresses few misses. Chasing every neighbor can crowd out an already relevant source.

All four paired regressions are listed below. These are observations from the ledger and inspected adjacency. Link labels suggest plausible causes and do not establish a unique causal attribution.

| ID | What dropped out | Follow-up test |
|---|---|---|
| 2hop__31085_23241 | Empiricism displaced by passages linked via Christian and Nigeria | Evaluate whether repeated generic terms crowd out a second entity |
| 2hop__60336_169233 | Robin Williams awards page absent, no retained gold-to-gold edge | Test article-specific actor linking against other Peter Pan adaptations |
| 2hop__106864_80460 | Pakistan demographics displaced by several world population pages | Check a reserved independent query slot on fresh data |
| 2hop__32887_235620 | Tang empress page lost despite an available link, Han pages dominate | Stratify by same-name ambiguity and era before tuning |

Do not repair these four individually. A proposed independent slot could protect disconnected evidence but could also displace a useful last hop. Compare a single slot substitution against unmodified greedy selection on new organizations, at identical k. Require a positive lower paired bound without more unsupported answers. Until then keep the current policy.

## Engineering audit

- **Ingestion.** TXT and Markdown decode UTF-8 with BOM support. PDF pages retain extracted offsets, while DOCX tables are appended after paragraphs. Reading order, tables and OCR remain weak. Inspect extracted text before trusting a graph. Word windows are 220 words with 35 overlap and a clipped-sentence guard. A digest of filename and extracted content plus page and offsets identifies chunks. Renaming a file can yield duplicate content. Do not interpret occurrence weight as independent corroboration.
- **Typed graph.** Canonicalization uses Unicode NFKC, whitespace collapse and uppercase. A directed NetworkX multigraph distinguishes predicate keys. Repeated chunks add provenance. Local templates track historical ownership separately, reject ambiguous routes, guard contradictions and require quoted sources. Depth is at most four. State cap 64 protects the frontier, and ambiguity stops earlier. There is no calibrated confidence model, temporal reconciliation or learned entity resolution. A status of supported only concerns the named chain. Homonyms and role mismatches can survive.
- **Mention graph.** Headings and candidate names link passages. One-word shared mentions start at .42, multiword at .78, scaled by 1/sqrt(max(1,frequency-1)). A heading reference gets .8 or 1. Very common items are suppressed. Keep the best eight outgoing neighbors, which can break symmetry. Pair construction and title matching have quadratic worst-case pair counts. With at most 80 chunks the simple code is reasonable. A persistent collection should use entity-to-chunk postings with frequency caps.
- **Scoring.** See [equations](AUDIT.md) and [implementation](../src/iterative_retrieval.py). TF-IDF dot products operate on L2-normalized word unigrams and bigrams. MiniLM mean-pools non-padding token states, normalizes with a 1e-12 norm floor and takes the best 42-word window at stride 34 with 96-token truncation. This favors longer chunks. Per-probe min-max values become zero at range <=1e-9. Scores are relative to the candidate pool. The .29 raw semantic floor, .20 heading bonus, .72 novelty factor and degree cap are heuristics. A development choice among three weight tuples does not validate each constant separately. The greedy objective has no global optimality guarantee. Word and character limits are distinct from model token budgets.
- **Cost.** For n chunks, d neural dimensions, W windows, P initial probes, sparse matrix size s, k picks and bounded degree D, warm dense scan is O(PWd) plus query encoding. Sparse probe multiplication is at most O(Ps) for the initial pass. Each greedy step scans candidates, selected chunks and up to four new probes. Python list membership in remaining and selected can add linear factors to edge and candidate scans. Cached storage includes O(Wd+s+nD) plus bounded dense probe score rows, graph, reports and text. Neither the storage bound nor local latency establishes throughput.
- **Generation.** The optional Gemini path uses JSON at temperature zero, a query planner for some unsupported patterns, ordered claims and a second support check. The iterative candidate validator checks prior dependencies, exact quotes, numeric inclusion and a target. The span mode also applies an application-only named-anchor check. Shared words and valid numbers can still refer to a different subject. Review by the same model has correlated errors. The [masked review](REVIEWERS.md) judged 4/5 emitted answers supported and eight of 19 abstentions avoidable on 24 paired decisions. Agreement does not prove validity. No live provider spend, tokens, latency or new accuracy estimate in this audit.
- **Operational limits.** The document API uses one processing slot, threadpool workers, expiring process memory, four session slots and explicit 429 on contention. Expiration is checked on access or insertion, not guaranteed physical erasure at exactly 30 minutes. The separate protected index uses disk snapshots. External web routes are independent. Prometheus request counts and timing expose route health, not evidence quality. Keep loopback binding, trusted data and generation opt-in. A hosted service needs isolated parsing, tenant authorization, bounded queues, deletion guarantees and consent for remote calls. A retrieval benchmark cannot validate these.
- **Code quality.** The legacy lab, public web and document workspaces serve distinct functions but create multiple similarly named scores. Keep provenance and historical replay tools. Avoid consolidating graph definitions until parity tests exist. Optional semantic dependencies are installed by default. Production packaging and resource isolation remain separate work.

## Controlled fixes and experiment log

| Hypothesis | Before | One change | After | Decision |
|---|---|---|---|---|
| Reader misses common denials | 5 false supports in 15 withhold cases | Normalize contracted auxiliary verbs only for denial matching and recognize never owns/operates | 0 false supports, 5/5 answerable cases preserved | Keep, regression fixtures only |
| Rebuilding the comparison index dominates worker time | Profile attributed 1.117 s of 1.816 s cumulative worker time to lexical scoring across 183 calls | Reuse the exact ordered-text TF-IDF fit, recompute scores | 71.36% lower representative median at 80 chunks, identical fingerprints | Keep for existing adaptive caches |
| Passage links help at k=5 | 43/120 without links | Restore links and derived probes | 85/120, +42 cases | Keep current ranking, no new ranking code |
| Score fusion alone recovers the gain | Dense 42/120 | Untuned BM25 + dense RRF | 37/120, -5 | Benchmark only |
| Neural scores are indispensable | Lexical graph 80/120 | Add neural signal | 85/120, uncertainty includes zero | Keep optional |
| More steps generalize | Three-hop 3/10 without links | Restore links | 4/10 | Inconclusive |

[Reader challenge](../benchmarks/reader_cases.py) uses 20 authored examples, including ambiguity, past tense, noise, an absent measurement, a global query outside the contract and a missing bridge. It is a targeted diagnostic designed around known limitations. No general false positive rate can be estimated. Separate API tests cover errors and suppression. Unknown frequencies remain for parsing mistakes, alias merges, real contradictions, citation entailment, provider errors and production outages. Track each with adjudicated examples or operational counters before attaching a rate.

### Warm local worker profile

| Chunks | Before p50 / p95 ms | After p50 / p95 ms | Median reduction |
|---|---:|---:|---:|
| 5 | 2.12 / 2.71 | 0.78 / 1.06 | 63.33% |
| 20 | 4.26 / 6.65 | 1.09 / 3.33 | 74.50% |
| 80 | 13.59 / 21.87 | 3.89 / 5.60 | 71.36% |

Median of three per-process percentiles per condition. Run order before/after, after/before, before/after. Ten development questions repeated six times per size after one warm-up. Single-thread BLAS, Python 3.12.16 on Linux x86-64, local CPU. Each call runs the iterative worker, the TF-IDF comparison and JSON serialization. Forced lexical fallback. Excludes HTTP, indexing, neural inference and providers. All six response digests per size match after removing time fields. Reported reductions use unrounded medians. The [measurements](../results/validation/worker.json) include cold and build observations. They are indicative timings, not a service-level commitment. No concurrency, peak RSS or deployment cost claim.

### Doubling the candidate pool

The first 60 two-hop questions received the next 60 questions' candidate sets as additional distractors, paired in manifest order. No normalized exact passage collisions occurred within these pairs. Hold original parent labels and budget fixed. Counts are paired within that subset only.

| Ranker | 20 parents | 40 parents | Recoveries | Regressions |
|---|---:|---:|---:|---:|
| Iterative | 40 | 38 | 1 | 3 |
| Lexical graph | 37 | 39 | 3 | 1 |
| No links | 20 | 17 | 2 | 5 |
| Feedback | 20 | 18 | 0 | 2 |
| Dense | 20 | 20 | 0 | 0 |
| RRF | 19 | 17 | 1 | 3 |
| BM25 | 19 | 18 | 2 | 3 |

This follow-up uses the same questions, extra ordinary distractors and an artificial order. Expanding the pool can change IDF, neural batching, min-max scaling, graph degree and links simultaneously. It cannot isolate which change caused a recovery. It is neither a larger independent sample nor a claim of scalability. Lexical graph remains a serious low-cost option.

## Reproduce or challenge

Start with [setup and model download](REPRODUCE.md) and [dataset links](../benchmarks/README.md). Run at repository root. These local checks need no data, model or key.

```bash
python -m pytest -q
python -m benchmarks.validation check
python -m benchmarks.pool_stress
python -m benchmarks.reader_cases
```

To rerank, use the pinned MuSiQue JSONL and quantized MiniLM. The first command reconstructs the manifest, refuses drift and requires an unused output directory. No generation or internet access is needed after setup. The check compares every selection plus the summaries. The last command recomputes the expanded-pool selections in memory and compares with the archived file.

```bash
python -m benchmarks.validation run --out output/new-validation
python -m benchmarks.validation check --out output/new-validation
python -m benchmarks.pool_stress --data data/musique_full_v1.0_dev.jsonl
```

For the pre/post check create a detached worktree using `git worktree add --detach ../before f08fb30`. Copy only benchmarks/{validation,reader_cases,worker_profile}.py and results/validation/ from the new checkout to their corresponding paths there. Point MINILM_DIR at the same absolute model folder and use --data with an absolute filename when reranking in that checkout. Run the same environment in both checkouts. For example, from either checkout in PowerShell after activating the environment and setting $data to the absolute JSONL path:

```powershell
$env:PYTHONHASHSEED="0"
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python -m benchmarks.worker_profile $data
python -m benchmarks.reader_cases
```

Hardware timing will vary. Investigate any different selection or signature before comparing speed. The pipeline has no training step. Rechecking saved rankings in CI provides arithmetic and format verification, while full reranking additionally checks the original bytes, sampling and model.
