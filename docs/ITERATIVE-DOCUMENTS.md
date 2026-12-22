# Iterative graph: multi-round retrieval and checked synthesis

This local-only Document Intelligence upgrade keeps the existing Adaptive graph mode and all historical reports. Select **Iterative graph** explicitly. No new dependency or remote deployment is required.

## Retrieval

The original query and local clause probes receive MiniLM and TF-IDF scores. After each selected passage, the next frontier uses actual shared named mentions or headings from the selected evidence, not invented model-produced facts. Up to four lexical entity-plus-clause probes are scored against a cached corpus TF-IDF matrix per round. Candidates connected through the actual mention graph get a frontier bonus; new clause coverage and heading diversity reduce redundant retrieval. A source-backed exact relationship path still receives priority when available within the passage/character budget. No more than ten rounds; the UI exposes each selected passage and its probes. Neural encoding can fall back to lexical scoring and is labeled accordingly. This is not iterative neural inference or unrestricted entity disambiguation.

## Answer checks

With explicitly enabled Gemini generation, the optional planner proposes up to three search probes if local exact reasoning is unsupported. The generation call returns an ordered sequence of atomic claims, each with exact quotes, dependency IDs and literal shared bridge mentions. Structural checks reject fabricated quotes, invalid source IDs, unsupported numeric strings, broken dependency references, orphan claims and missing final targets. For certain nested questions they also require a dependency chain. A separate Gemini review assesses each claim's atomicity, entailment and dependency validity, checks contradictions in all retrieved evidence, and checks whether the final answer meets the original question's requirements. Failure or ambiguity results in abstention, not an invented answer. At most three provider requests per search/pilot case; malformed responses or provider errors preserve retrieval. The gate is intentionally conservative and may reject valid paraphrases, aliases, or sufficient but differently structured evidence. It is not independent entailment or factual verification; a model reviewer can still make mistakes.

## Frozen evaluation

MuSiQue-Full dev file, verified by the existing loader. Previously used/reserved IDs excluded (672 pairs). Three retrieval policies compared on 30 new answerable development questions. Frozen `diverse` policy selected by Complete@5, then Recall@5. Evaluation contains 60 different answerable IDs, 20 per hop count (2/3/4). Same candidate corpus, passage construction, MiniLM features, five passages, 12,000-character budget:

| Method | Recall@5 | Complete@5 | Complete count |
|---|---:|---:|---:|
| Adaptive graph | 72.78% | 40.00% | 24/60 |
| Iterative graph | 80.97% | 55.00% | 33/60 |

Complete@5 gain +15.0 percentage points, stratified paired bootstrap 95% interval +5.0 to +26.7 pp. This is a retrieval-only result on new question IDs in the same public development split, not an unseen dataset or hidden test; source text overlap is possible. No Gemini calls. Timings in report are rank/pack on shared prepared features, not end-to-end latency. No claim of improved generation accuracy.

Artifacts: `results/document-iterative-manifest.json`, `document-iterative-policy.json`, `document-iterative-dev.csv`, `document-iterative.csv`, `document-iterative.json`. Reproduction using a new output directory:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.document_iterative prepare --out .\results\iterative-reproduction
.\.venv\Scripts\python.exe -m benchmarks.document_iterative develop --out .\results\iterative-reproduction
.\.venv\Scripts\python.exe -m benchmarks.document_iterative evaluate --out .\results\iterative-reproduction
```

## Generation pilot

Prior Adaptive graph pilot: 3/6 correct final answers, 2/6 fully grounded correct, 6/6 correct unanswerable abstentions; 6/8 claims supported, 8/10 citations supported. These labels are AI-assisted, not independently human-reviewed. The new pilot uses six additional untouched pair IDs (12 contexts), distinct from previous probes and the new retrieval dev/eval IDs. It ran and abstained on all 12 contexts. See [scored outcomes](../results/document-iterative-generation-reviewed-summary.json). This is a new diagnostic cohort, not a paired comparison with the previous pilot. A future fair answer quality comparison should run each frozen mode on the same fresh cases under the same provider, budgets, and review protocol.

Use the local API key only when prompted. No credentials are included in this patch. Provider calls send benchmark text to Gemini and may use quota. The current runner uses a 36-request initial budget and preserves completed cases following explicitly resumable transient failures. See existing resume command with `--mode "Iterative graph"` and use a fresh output folder.

```powershell
$model = (Get-Content ".\results\document-iterative-generation-reviewed-summary.json" -Raw | ConvertFrom-Json).model
.\.venv\Scripts\python.exe -m benchmarks.document_generation generate --mode "Iterative graph" --model $model --out ".\results\document-iterative-generation-pilot" --confirm-provider-calls
```

Review `answer_review.csv`, `claim_review.csv`, `citation_review.csv` against the raw records before scoring. Keep answer correctness, grounding, abstention, citation support, and provider failure distinct. Human review is still pending.
