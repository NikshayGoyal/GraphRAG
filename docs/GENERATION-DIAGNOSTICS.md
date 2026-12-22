> Historical record. See [release checks](RELEASE-CHECKLIST.md) and [subsequent reviewer results](REVIEWERS.md) for updates.

# Generation failure diagnostics

The historical Iterative generation pilot returned no answers on 12 contexts
(6 label-answerable, 6 label-unanswerable; 25 successful provider calls).
Retrieval Complete@5 on the answerable half was 3/6. All six answerable
abstentions are missed answers under the original labels. No claim/citation
support or hallucination rate is estimable when nothing is emitted. Some
reference questions are ambiguous or not fully supported by their gold labels.
The previous Adaptive pilot used different cases. Do not infer a method
comparison from those pilots.

## What changed

The verifier now reports stage and terminal outcome codes without retaining
rejected model responses, prompts in the trace, provider secrets, or input
text in the trace. Actual evaluation records contain public source passages
and accepted answers for auditing. Existing acceptance rules and prompts
are unchanged. The local web app exposes the trace; the Benchmark Lab records
the negative pilot result. A rejection may be appropriate, or a false negative.
A successful verifier is not independent fact-checking.

## Frozen tests

- **Diagnostic:** six previous answerable contexts, each run twice with the
  Iterative generator: exact old retrieved passages and the annotated gold
  passages. No planner, new retrieval, or ranking. Gold is supplied as an
  oracle; original labels and question wording may be imperfect. 12 jobs,
  up to 24 initial provider calls. The difference includes context length
  and distractors, not simply passage recall.
- **Paired:** six curated answerable/unanswerable pairs, five derived from
  previously unreserved MuSiQue development IDs and one fictional pair.
  Questions were rewritten and evidence selected before any generation.
  A missing essential relation creates each unanswerable context. Grading
  checks all requested qualifiers against provided evidence, not prior
  knowledge. Two nominal 2-, 3-, and 4-hop pairs, not necessarily shortest
  path lengths. Adaptive and Iterative receive the same question and
  evidence in the same order, same model, and call limit. 24 jobs, up to
  48 initial calls. This isolates generation, not end-to-end retrieval.
  It is an AI-authored challenge set, not a standard independent benchmark;
  independent human adjudication is pending. Partial answers to missing
  context must not count as fully grounded answers.
- Suite SHA-256: `01973ff0a78745eae4b9325fe7d3a3b120cf96eac1e0fe31bed3f7e8a9abb9ce`.
  The fixed suite is sufficient to run both phases. The optional preparation
  script requires the original (not reviewed) pilot ZIP and the pinned
  dataset in data/. Reference labels stay in local logs, not in the prompt.

## Windows PowerShell

From the active GraphRAG-Local directory:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.document_diagnostics inspect
$model = "gemini-3.1-flash-lite"
.\.venv\Scripts\python.exe -m benchmarks.document_diagnostics generate --phase diagnostic --model $model --out ".\results\document-generation-diagnostics" --confirm-provider-calls
```

Enter the same locally held key as before. This is opt-in and sends the
public supplied passages to Gemini; provider usage limits apply.
No key is included in the reports. If a transient failure is recorded,
add `--resume` to the same command (same model, phase and output folder).
At most two explicit resumes; a resume may repeat the failed job only.
Authentication, invalid model, and malformed request failures are not
automatically retried. Prior attempt records are preserved. No completed
run is overwritten.

Once complete, independently review answer_review.csv, claim_review.csv,
and citation_review.csv using the rubric in docs/ANSWER-QUALITY.md.
Review full questions, expected labels, accepted claims and quotes from
cases.jsonl; flag questionable dataset labels separately. Score:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.document_diagnostics score --out ".\results\document-generation-diagnostics"
```

The diagnostic summary is operational, not a correctness score. The score
reports reviewed accuracy, grounding and abstention; missing claim/citation
denominators yield null, and provider errors are not abstentions.
For the paired phase use `--phase paired --out ".\results\document-generation-paired"`
instead; wait until the diagnostic phase is assessed. The paired success-count
table compares fully grounded correct answers and genuine abstentions on
the same supplied contexts. This small study is not evidence of general
open-domain reliability.

The verifier may still over-abstain, accept an unsupported inference or be
affected by flawed context. Use observed failure counts and source review
to select a targeted improvement; do not tune and then report the same
challenge set as an independent performance test.

## Completed fixed-context diagnostic and experimental span generator

The reviewed run is in results/document-generation-diagnostics-reviewed/.
All 12 jobs completed, 15 provider calls, zero provider failures. On the six
original label-answerable questions, original retrieval yielded 0/6 answers;
annotated gold yielded 2/6 label-correct answers and 1/6 fully grounded under
AI-assisted review. Some gold labels have substantial gaps. Seven of ten
abstentions stopped in local validation, two in synthesis and one in semantic
review. This motivates improving citation generation without claiming that
all seven local failures were false negatives.

The experimental **Span-verified graph** mode uses the exact same iterative
retriever and unchanged local chain and semantic-review rules. It supplies
ordered sentence-like spans with request-local IDs; Gemini selects span IDs,
and the server materializes the exact passage substrings and relative offsets.
The model is instructed to retain requested roles and qualifiers, preserve
number formatting and connect all necessary claims. Unknown spans, invalid
chains, numeric mismatches or incomplete answers still abstain. A selected
span can nonetheless be semantically irrelevant; the verifier and human
review remain essential. Longer spans may increase context/citation size.
This mode is opt-in, not the new default, and does not increase the model
request count. The live paired result is now recorded below.

To isolate the change, the completed run used the frozen curated paired suite to compare the original Iterative and experimental Span
generators. Both receive the same underlying passages, question, model and
two-call limit, with balanced first-method order across answerability. Only
the generation representation and prompt differ. This is not an independent
MuSiQue benchmark or an end-to-end retrieval evaluation.

```powershell
$model = "gemini-3.1-flash-lite"
.\.venv\Scripts\python.exe -m benchmarks.document_diagnostics generate --phase span_paired --model $model --out ".\results\document-generation-span-paired" --confirm-provider-calls
```

24 jobs (12 contexts × two methods), maximum 48 initial requests. For a
recorded transient stop use the same command with `--resume`; it preserves
completed attempts and allows at most two explicit resumes. Review the
answer, claim and citation CSVs before scoring. The prior `--phase paired`
Adaptive-vs-original-Iterative experiment remains available. Do not run both
until needed.

### Optional request pacing for quota-limited runs

If the provider's requests-per-minute limit is the bottleneck, add
`--min-request-interval 7` to the existing command. The runner waits seven
seconds after each completed provider request before any subsequent request,
including verification requests within a job. The same pacer is shared across
all jobs. This maintains the original model, frozen context, prompts,
acceptance rules and call budgets. Existing stopped checkpoints remain
compatible. On a recorded 429 stop, allow the quota to recover before resuming.
Pacing does not increase daily or token quotas, and other concurrent requests
can still cause throttling. No automatic retries after 429. Stop live app
queries while running the evaluation. The per-job record logs pacing delay;
do not compare wall-clock latency between mixed paced/unpaced runs.


## Completed span-paired result

See [review and scoring notes](../results/document-generation-span-paired-reviewed/REVIEW.md).
The frozen comparison is 24 completed jobs; 30 provider attempts (one quota
error resumed). Both methods receive the same curated contexts. Label-correct
answers: Iterative 1/6, Span 3/6. Fully grounded correct: both 1/6.
Correct abstentions: Iterative 6/6, Span 5/6. Individually supported
citations: Iterative 4/4, Span 8/15. All 19 citations are exact source
substrings. This is AI-assisted review, not a population hallucination rate.
No further provider calls are required to reproduce the scoring.

For the local application only, a named-reference lexical gate checks
explicit multiword names or quoted phrases in nested questions against
retained claims and their own citations. It rejects the observed false
answer in offline replay; the three accepted answerable outputs remain.
The frozen evaluation is unchanged. This deliberately conservative check
does not establish entity identity or role semantics; it may over-abstain
on aliases. Span remains opt-in; do not claim universal answer accuracy.
