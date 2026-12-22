# AI-assisted review of completed span-paired run

24 final jobs across 12 fixed contexts (6 answerable and 6 matched unanswerable per method). One quota error was resumed; 25 recorded job attempts, 30 provider attempts, 29 successful. The original run and all source contexts are retained. The three review CSVs were filled by an AI assistant comparing each retained claim and citation with its source, question and case label, not by independent human reviewers. The scoring command verifies case identity, source text, quote integrity and span offsets.

- Iterative: 1/6 label-correct and fully grounded; 6/6 unanswerable contexts abstained. 4/4 claims and 4/4 citations individually supported.
- Span: 3/6 label-correct, 1/6 fully grounded; 5/6 unanswerable contexts abstained. 10/11 claims supported, one uncertain; 8/15 citations individually supported, seven uncertain; none marked explicitly unsupported. All quotes were exact. Individual citation support is stricter than joint support from multiple excerpts.
- Both methods fully answered only the fictional four-hop case. Span correctly answered the episode and Pinball Quest cases, but several selected quotes were individually incomplete, and the Genesis comparison had an uncertain claim because the relevant antecedent was outside the selected quote.
- The false answer reproduced an actual date but failed to establish that the named pilot belonged to the same series. A true isolated fact can still fail the question.
- After reviewing the run, an application-only named-reference coverage check was added. Offline replay rejects this one accepted unanswerable output and retains all three previously accepted answerable outputs. This is a post-hoc regression check, not independent evidence of improvement; aliases and ambiguous references may still cause over-abstention or false acceptance.
- Latencies include mixed 0/7-second pacing, so do not compare recorded wall times. No further provider calls were made during review.
- Re-score offline: `python -m benchmarks.document_diagnostics score --out results/document-generation-span-paired-reviewed`. The reviewed records contain curated public dataset passages and fictional material, not an open-domain sample.

Frozen original uploaded ZIP SHA-256: af87b1c8048c39a442d6336f16b0f81c044c68d59fc0eee976ebfc7b2f639f10
