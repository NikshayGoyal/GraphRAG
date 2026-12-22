# Adaptive document retrieval and optional generative reasoning

## Architecture

A new selectable **Adaptive graph** mode retains the existing typed, directed
knowledge graph and deterministic relationship path checks. A separate passage
discovery graph links matching heading/name mentions, with rarity weighting,
bounded degree, two-step propagation, and diversity-aware selection. These
edges are explicitly retrieval hints, not asserted entity relationships.
Capitalization and normalized headings are heuristics, not a trained NER model
or guaranteed entity disambiguation. Lowercase aliases and complex coreference
can still be missed. Adjacent overlapping chunks are not linked as independent
evidence; non-overlapping chunks in the same file can link.

The original question and bounded clause probes are scored using lexical
and MiniLM similarity. MiniLM remains CPU-only with checked artifacts and
per-workspace passage-vector cache. The candidate ranking is bounded by
the existing top-k and 12,000-character budget. An explicit verified local
path retains its required sources or abstains if the budget is insufficient.
No semantic-similarity score is interpreted as confidence in an answer.

With the user's existing opt-in **Generate cited answer with Gemini** enabled
in Adaptive graph mode, the engine may request up to three retrieval probes
from Gemini for unsupported local patterns. Original question is always
retained; invalid proposals fall back to the local clause heuristic.
One planning call plus up to two answering/review calls (no retries by the
document API). Only the question is sent for planning; retrieved document
text is sent for opt-in generation. The reviewer now receives all retrieved
passages to check contradictory or alternative evidence, not just the
selected quotes. Exact quote/number checks and model review cannot establish
independent entailment. No provider calls are made in local mode.

## Frozen development/evaluation

MuSiQue-Full v1.0 dev, existing checked SHA-256. The benchmark excludes
576 previously used or reserved pair IDs. A new seed reserves 30 answerable
development questions (10 per hop) and 60 distinct evaluation question
pairs (20 per hop). The latter comprise 60 answerable and 60 matched
unanswerable contexts. Question IDs are distinct from prior experiments,
not source-disjoint; this is not the hidden test set. Gold data is withheld
until grading. Candidate weights selected by complete evidence then recall
on development only, before evaluation. Semantic-heavy policy was selected:
9/30 development Complete@5 versus 7, 8, and 7 for the other policies.

| Mode | Recall@5 | Complete@5 | Median first ms | Median repeat ms |
|---|---:|---:|---:|---:|
| TF-IDF baseline | 53.89% | 14/60 (23.33%) | 3.15 | 2.86 |
| Graph + text | 50.14% | 12/60 (20.00%) | 4.71 | 3.35 |
| Semantic + graph | 57.36% | 12/60 (20.00%) | 667.78 | 9.41 |
| Adaptive graph | 67.22% | 19/60 (31.67%) | 680.10 | 24.20 |

Complete@5 vs previous semantic: +11.67 pp, stratified paired bootstrap
95% interval [0.0, 23.33] pp. Vs TF-IDF: +8.33 pp [-3.33, 20.0] pp.
Results are suggestive, not definitive. Four-hop completeness remains poor
(2/20). No provider calls. Local deterministic exact answers remain 0/60;
zero false answers on unanswerable cases merely reflects abstention.
Latency depends on hardware. First search includes workspace embedding and
mention-graph preparation; repeat uses cached embeddings and links. Model
initialization, typed graph construction and HTTP/render are excluded.

No hidden gold used in ranking. Same pre-parsed-page protocol as the earlier
Document Intelligence audit. An overlap guard was clarified to allow
non-overlapping chunks on the same page: the selected evaluation passages
have at most two overlapping chunks, so this does not affect their ranking.
Adaptive stays selectable, not default, because uncertainty includes zero
and repeat latency increases. Separate experiment, not the resume's original
HotpotQA evaluation.

### Reproduce

With exact MuSiQue dataset under data/ and existing MiniLM model:
```powershell
.\.venv\Scripts\python.exe -m benchmarks.document_adaptive evaluate
```
The shipped manifest and development policy are frozen. New development/eval
must use different question IDs if tuning. Results and per-context rows
remain available in results/document-adaptive*. Benchmark Lab reads JSON.

## Generation pilot (completed separately)

[Scored pilot](../results/document-generation-reviewed-summary.json). Three of six answerable cases were label-correct and two were fully grounded under AI-assisted review. The following describes the original plan.

A further 12 contexts (6 answerable, 6 matched unanswerable; two pairs per
hop) are reserved in results/document-generation-manifest.json. No overlaps
with prior manifests. Use the local adaptive pipeline with an explicitly
selected Gemini model and your own key. **This sends the question and
retrieved public dataset passages to Google and can incur costs.**
At most 36 model-call attempts, no retry per call. No generation performed
in the recorded audit. Before a live pilot, check the provider separately
with one opted-in request:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.document_generation probe --model YOUR_AVAILABLE_MODEL --confirm-provider-calls
```

The diagnostic prints only the configured model and a sanitized result or error
code (not the key, provider body or private document content). It does not
run any of the evaluation cases. The pilot records provider error codes and
stops after a fatal provider rejection or two consecutive cases with failed
provider calls and no successful response. A stopped run is incomplete and
cannot be scored; preserve it and choose a different --out folder after the
underlying issue is resolved. A legacy run where every case returned an error
cannot measure answer quality either.

If consented on your own computer, run:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.document_generation generate --model YOUR_AVAILABLE_MODEL --confirm-provider-calls
```

If the pilot stops on a transient provider outage, network or quota error,
wait until service recovers. Continue only from the matching incomplete
run, using the identical dataset manifest and model and a new output directory:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.document_generation generate --model YOUR_AVAILABLE_MODEL --resume-from ".\results\document-generation-pilot-retry" --out ".\results\document-generation-pilot-resumed" --confirm-provider-calls
```

Already completed cases are immutable; only the explicitly failed final
case and the unattempted suffix run again. The original files remain intact,
and attempts.jsonl records every attempt in the continued run, including
the failed one. At most two manual continuations are accepted, each with a
maximum of three new calls per remaining case. The previous provider failure
is not erased from operational reporting. No completed answer or abstention
may be selectively rerun. A continued completed run is scored with its own
--out path; report the continuation, historical failures and total attempted
calls alongside quality metrics.

The key is requested in a hidden prompt if not set in the environment;
never put it in a command, code, or screenshot. Choose a currently available
model identifier from your provider account; no claim is made that a
specific model currently exists. Run from the project root with the pinned
dataset available. Output is private local files; partial runs cannot be
scored. Review answer_review.csv (correct/partial/incorrect), claim_review.csv
and citation_review.csv (supported/unsupported/uncertain). Full sources and
raw quotes are in cases.jsonl. Formula-like review strings are made inert
for spreadsheet display. Ideally two independent reviewers judge evidence
and reconcile disagreements. Only after complete review, run:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.document_generation score
```

Report strict correctness across all answerable cases, false answers on
unanswerable contexts, unsupported/uncertain claims and citation support,
with denominators. Do not describe zero outputs as zero hallucinations.
This is a small pilot and not live web answer evaluation.
