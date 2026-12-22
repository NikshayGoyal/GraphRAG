> Historical record. See [release checks](RELEASE-CHECKLIST.md) and [subsequent reviewer results](REVIEWERS.md) for updates.

# Historical backlog

The [December 21 review](AUDIT.md) supersedes the priorities below.

# Next engineering milestones

The current change addresses correctness, isolation, traceability and a usable evaluation workflow. The steps below require additional implementation or independently checked data; they are not completed capabilities.

1. **Real corpus and reviewed evaluation.** Select 10–20 public reports with reuse rights, stable URLs, publication dates and file hashes. Author approximately 100 questions with exact supporting passages, expected claims and explicit unanswerable labels. Separate development and test questions before tuning. Avoid inferring ground truth from retrieval output.
2. **Semantic baselines.** Extend the MiniLM baseline with cached embeddings and a keyword/vector hybrid. Compare against the existing lexical and graph methods with the same documents and generation settings. Report per-category results, including losses.
3. **Entity resolution.** Build a labeled alias-pair set. Evaluate merge precision and recall; explicitly handle organizations with similar names and preserve time-dependent identities. The current alias mapping requires manual review.
4. **Community synthesis.** Evaluate bounded LLM community reports with claim-level source provenance, hierarchical communities and map-reduce. Compare their cost and answer coverage against the current extractive reports.
5. **Operational service.** Replace the shared bearer token with per-user authentication and add authorization, durable tenant storage, background jobs, rate limits, cost budgets and redacted tracing before offering live indexing to anonymous users. Measure concurrency behavior and deletion semantics.
6. **Regression gating.** Once an independent dataset exists, gate changes on answer correctness, citation support and unanswerable behavior as well as retrieval recall. Keep provider/model/prompt versions and raw run records.
