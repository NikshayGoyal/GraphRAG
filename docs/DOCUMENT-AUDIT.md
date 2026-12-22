# Document Intelligence: local answer coverage and retrieval audit

The previous HotpotQA and MuSiQue experiments measure different retrieval
pipelines. This audit invokes the production Document Intelligence index and
search code without a generation provider. It preserves pairs from
[MuSiQue-Full v1.0 dev](https://github.com/StonyBrookNLP/musique), Trivedi et al.
(TACL 2022, CC BY 4.0). It excludes all pair IDs in the earlier MuSiQue and
answer-quality manifests (including reserved evaluation IDs). This is a
fresh-by-project selection from the same development dataset, not a hidden
test set; passage reuse and model pretraining overlap are not excluded.

## Protocol

- Seed 2026121604, 20 question pairs per 2/3/4-hop stratum: 60 answerable and
  60 matched unanswerable contexts. Freeze pair IDs before execution.
- Use titles and paragraph text only, formatted as pre-parsed pages of one
  in-memory document. Production chunking, local graph construction, and
  all three retrieval paths execute normally. Gold indices, answerability
  and answers are withheld until scoring. All methods use the same chunks,
  top-five and context-character budgets. No web search or Gemini.
- Recall@5 averages the fraction of gold paragraphs represented by retrieved
  chunks; Complete@5 counts contexts where all gold paragraphs appear. Score
  only answerable contexts for these measures. Multiple chunks of one page
  count once, and retrieving part of a gold paragraph is not proof of
  retrieving the exact supporting sentence.
- A local path answer counts as exact match only after case, punctuation,
  article and whitespace normalization against reference answers/aliases.
  All answerable cases, including no answer, are in the denominator.
  Report how many matches cited all gold paragraphs and whether quotes occur
  verbatim in retrieved evidence. Neither exact match nor quote matching
  independently proves entailment. Report answers on unanswerable contexts;
  no output is not proof of correctness. TF-IDF is retrieval only.
- First search includes per-workspace dense encoding; repeat is the same
  query with cached passage vectors. One-time model initialization and
  graph build are measured separately. Timing is machine-dependent and
  includes neither HTTP nor browser rendering.

## Reproduce

Use Python 3.12 and install development requirements as in the main README.
Download the exact MuSiQue dev file from the link in benchmarks/README.md;
the loader checks SHA-256 before reading it. Use the existing verified MiniLM
cache, or initialize it with `python -m src.semantic`. No API key needed.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.document_audit run
```

The shipped manifest in results/document-audit-manifest.json is checked
against the original sampling procedure on every run. Do not tune local
extraction patterns or scores on this audit and reuse it as an independent
test. Reserve new IDs for a subsequent experiment. The runner writes a
per-context/mode CSV and summary JSON; the Benchmark Lab reads the summary
directly.

The optional PDF parser smoke test wraps a previously used MuSiQue context
into a twenty-page PDF. It checks the normal upload parser, semantic search
and exact evidence source/page offsets. This is not an original published
research PDF or a held-out QA evaluation. To reproduce it, install the
optional `reportlab` package in your environment and run:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.document_pdf_smoke
```

See results/document-audit.json, results/document-audit.csv and
results/document-pdf-smoke.json. No raw dataset or model weights are bundled
in the upgrade. No live provider calls are made by these scripts.

## Recorded run

| Method | Recall@5 | Complete@5 | Median first search | Median repeat |
|---|---:|---:|---:|---:|
| TF-IDF baseline | 51.11% | 7/60 (11.67%) | 4.66 ms | 4.00 ms |
| Graph + text | 55.42% | 11/60 (18.33%) | 6.37 ms | 4.72 ms |
| Semantic + graph | 56.11% | 11/60 (18.33%) | 899.74 ms | 12.96 ms |

In this run, both local graph modes returned no answers for the 60 answerable
contexts and no answers for the 60 unanswerable contexts. Both modes labeled
119 of 120 contexts as unsupported and one as insufficient. The graph
planner recognizes specific syntactic patterns, not the compositional
open-domain questions in this corpus. Consequently zero false answers is
an abstention result; conditional accuracy is undefined, not 100%.
The neural mode did not improve complete evidence coverage over lexical +
graph in this sample. The retrieval improvement over TF-IDF is descriptive;
this small sample does not establish statistical significance.

Next: improve open-domain decomposition and entity linking, adaptive
multi-hop evidence expansion under fixed budgets, then evidence-grounded
answer synthesis and independent human checks. Reserve new questions
before any tuning. Do not replace the original HotpotQA resume measurement
with this result: they evaluate different code, datasets and protocols.
