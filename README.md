# GraphRAG Evidence Engine

Which reservoir supplies a plant operated by a subsidiary? The answer can be spread across an ownership report, an operations brief and a risk assessment. This local FastAPI app connects those passages and lets you inspect the source for each step.

**Try it without an API key.** The demo indexes TXT, Markdown, PDF and DOCX files. TF-IDF works offline after installation. A quantized MiniLM encoder adds semantic search on CPU. Explicit relationships support cited answers. Shared mentions guide search but cannot establish a fact on their own.

[Run locally](#run-on-windows) | [Docker](#docker-quick-start) | [Reproduce results](docs/REPRODUCE.md) | [Reviewer findings](docs/REVIEWERS.md) | [Technical audit](docs/VALIDATION-REPORT.md)

![Three reports trace the path from Aster Holdings via Boreal Components and Cedar Plant to Echo Reservoir](docs/chain.png)

*Local demo with fictional reports and generation disabled. The graph shows the three relationships used in the answer.*

## When did links help?

On **120 two-hop MuSiQue-Full development questions**, iterative retrieval found both supporting paragraphs in **85 cases with passage links and 43 without**. The same ranker, 20 candidate paragraphs, five chunks and 12,000-character limit were used in both settings. The 35.00 percentage point gain measures evidence retrieval. The local reader and optional generator were outside this comparison.

| Method | Complete@5 | Mean Recall@5 |
|---|---:|---:|
| BM25 | 40/120 | 60.00% |
| MiniLM | 42/120 | 65.42% |
| BM25 + MiniLM rank fusion | 37/120 | 62.50% |
| Hybrid with centroid feedback | 46/120 | 65.42% |
| Iterative without links | 43/120 | 64.58% |
| Iterative with links, lexical only | 80/120 | 79.58% |
| Iterative with links and MiniLM | **85/120** | **82.92%** |

![Paired retrieval counts for the same two-hop questions](docs/paired.svg)

Links helped on 46 questions and hurt on four. A Peter Pan question pulled in other adaptations and displaced a biography-related source. The new cohort excludes prior component IDs and prior candidate text from its gold supports. Shared distractors and topic overlap remain possible. A separate three-hop sample gave 4/10 versus 3/10, too small to establish generalization. The application runs locally with no paid API calls in the benchmark.

[Full audit, baselines and failure analysis](docs/VALIDATION-REPORT.md) | [Research and trade-offs](docs/RESEARCH.md) | [Run plan](docs/NEXT-AUDIT.md) | [Selections](results/validation/cases.jsonl)

The graph ranker mixes TF-IDF and MiniLM relevance, expansion from selected passages, clause coverage and a redundancy penalty. On a separate 80-chunk **lexical** fixture, sharing TF-IDF with the comparison panel reduced warm median worker time from 13.59 to 3.89 ms across three runs. This excludes HTTP, neural inference and generation. See the [profile and rerun instructions](docs/VALIDATION-REPORT.md#warm-local-worker-profile).

## Earlier mixed-hop study

On 120 answerable MuSiQue-Full development questions, the same iterative ranker found all supporting paragraphs in **61 cases with links and 32 without**. The paired gain was 24.17 percentage points (95% stratified bootstrap interval +16.67 to +32.50). The intervention removes both the links and the derived probes. It does not isolate individual score coefficients.

| Method | Mean Recall@5 | Complete@5 | Separate two-hop Complete@5 |
| --- | ---: | ---: | ---: |
| TF-IDF | 56.94% | 25/120 | 17/60 |
| MiniLM | 58.47% | 30/120 | 21/60 |
| Adaptive | 67.29% | 41/120 | 38/60 |
| Iterative without links | 62.01% | 32/120 | 20/60 |
| Iterative with links | 77.36% | 61/120 | 45/60 |

Each question came with candidate paragraphs. Five chunks and 12,000 characters were allowed. The main cohort has 40 questions per hop count. Of 120 new question IDs, 104 reused supporting text from earlier pools. A separate 60-question two-hop check excluded prior support text and component IDs. **Four-hop coverage was only 9/40** in the main experiment. The engine has no demonstrated open-domain accuracy. [Primary ledger](results/links/pairs.jsonl) | [Secondary ledger](results/transfer/pairs.jsonl)

On a separate **HotpotQA** distractor sample of 1,000 questions, title-based graph reranking raised Complete@5 from 69.60% to 81.00% over TF-IDF. That runner uses a different graph. [HotpotQA experiments](benchmarks/README.md) | [Four-hop stress test](docs/DEEP-REVIEW.md)

## What can go wrong?

- A repeated name can lead to an unrelated passage. The local reader handles a limited set of relationship patterns and otherwise returns passages for inspection.
- **Generation remains experimental.** Two submitted reviews agreed on 24 archived decisions from six question pairs. Reviewers accepted 3/6 span-verified and 1/6 iterative answers on complete contexts. Only 1/6 passed the stricter individual-citation check for each method. One span-verified reply gave a real date without proving the required pilot-to-series connection. [Review methods and limitations](docs/REVIEWERS.md)
- These experiments use supplied candidates. Complete@5 measures coverage of supporting paragraphs. It cannot establish sentence-level support, generated answer accuracy or performance on unseen enterprise collections.

## Docker quick start

Run from the repository root with Docker Desktop or Docker Engine and Compose.

```bash
docker compose up --build
```

Open [Document Intelligence](http://127.0.0.1:8000/documents) and choose **Try sample documents**. Build the local graph, select **Iterative graph** and ask the reservoir question below. The demo falls back to lexical search when the model is absent. Stop with Ctrl+C and run `docker compose down`. To enable semantic retrieval, run `python -m src.semantic` on the host after installing dependencies and before starting Compose. The model directory is mounted read-only.

## Run on Windows

Extract into a fresh folder. Open PowerShell there with Python 3.12 installed.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-dev.txt -c constraints-audit.txt
& $py -m pip check
& $py -m pytest -q
& $py -m uvicorn api:app --host 127.0.0.1 --port 8001
```

Open [Document Intelligence](http://127.0.0.1:8001/documents). Choose **Try sample documents**, then **Build knowledge graph**. Select **Iterative graph** and leave generation off.

1. Ask "Which reservoir supports the plant operated by the company owned by Aster Holdings?" Expect Echo Reservoir with three source passages. Click a citation.
2. Ask "What was the revenue of Aster Holdings in 2025?" Expect evidence only. The sample reports do not supply that figure.
3. Open [Benchmark Lab](http://127.0.0.1:8001/benchmarks) to compare retrieval and generation. Stop the server with Ctrl+C.

The demo works on the lexical fallback. To enable MiniLM, stop the server, run `& $py -m src.semantic` and restart. This downloads two hash-checked model files from Hugging Face. Linux, dataset, container and browser instructions are in [Reproduction](docs/REPRODUCE.md).

## Design

```mermaid
flowchart TD
  A[TXT / Markdown / PDF / DOCX] --> B[Page-aware chunks with offsets]
  B --> C[Explicit relations and denials]
  B --> D[TF-IDF and optional MiniLM]
  B --> E[Passage mention links]
  D --> F[Iterative evidence ranking]
  E --> F
  C --> G[Bounded typed path]
  G --> H[Evidence budget and citations]
  F --> H
  H --> I[Inspectable sources and paths]
  H --> J[Optional generation and review]
```

- **Document workspace** uses one in-memory process with four slots, 30-minute expiry and one concurrent worker for indexing or searching. An upload may contain five files, 3 MiB each, 6 MiB combined and at most 80 local chunks or 12 model-extracted chunks. Use trusted, non-sensitive documents. Scanned PDFs require external OCR.
- **Two kinds of links** serve different purposes. Explicit directed relationships can support constrained path answers. Shared names guide discovery and cannot independently establish facts. Search tries to preserve an entire supported path within the selected budget.
- **Optional integrations** include Gemini for document extraction or generation, and Tavily and Gemini for web research. Public Graph can contact Wikipedia and Wikidata. Provider use may disclose text and incur cost. The Streamlit lab and bearer-protected index use a separate pipeline. See [API docs](http://127.0.0.1:8001/docs) and [.env.example](.env.example).
- **Persistence** differs by interface. The local document workspace expires. The private indexing path writes local caches and snapshots. Protect the output folder. Run on loopback with one worker. No public hosting or multi-tenant guarantees.

## Project layout

| Location | Purpose |
| --- | --- |
| [src](src/) | Document parsing, retrieval, evidence checks, web adapters and browser interface |
| [api.py](api.py), [app.py](app.py), [pipeline.py](pipeline.py) | FastAPI service, Streamlit lab and incremental indexing |
| [benchmarks](benchmarks/) | Frozen experiments, ablations, generation diagnostics and latency runner |
| [tests](tests/) | Regression tests, provider stubs, API contracts and score replay |
| [results](results/) | Historical and current ledgers, summaries and fixed diagnostic examples |

## Verify the latest evidence

Run `python -m benchmarks.validation check` to re-score the saved 130 cases. Run `python -m benchmarks.pool_stress` to check the expanded candidate study. For model-based recomputation use the [full protocol](docs/VALIDATION-REPORT.md#reproduce-or-challenge). The benchmark page showcases earlier studies. This newer comparison is available in the repository.

The next useful test is on independent domain documents, including wrong entities and conflicting dates, with a learned reranker under the same budget. Defer larger infrastructure until that test identifies a need.

## Project history

This local research prototype was reconstructed from saved project material. [Source history](docs/RECOVERY.md) | [Release checks](docs/RELEASE-CHECKLIST.md)

## Attribution

[MIT](LICENSE) applies to project code. Dataset extracts and model assets retain their own terms. [MuSiQue](https://github.com/StonyBrookNLP/musique) by Trivedi et al. is credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The paired diagnostic includes edited questions and curated passages plus fictional controls. [HotpotQA](https://hotpotqa.github.io/) and [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) are external resources. Full datasets, weights, user documents and credentials are excluded. Review [publication steps](docs/RELEASE-CHECKLIST.md) before distributing.
