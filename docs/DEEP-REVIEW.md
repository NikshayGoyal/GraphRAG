> Historical record. See [release checks](RELEASE-CHECKLIST.md) and [subsequent reviewer results](REVIEWERS.md) for updates.

# Decision after the four-hop diagnostic

Keep the full graph and five-chunk default. No runtime ranking changes. This follow-up supplements the original audit. It does not replace the earlier 9/40 four-hop result.

## What was measured

All 108 remaining answerable four-hop MuSiQue-Full dev IDs after the previous exclusion lists and two audit cohorts. No test labels enter ranking. Each question has its own supplied paragraph pool. Every case shares exact gold text with earlier candidate pools, including distractors. Two questions reuse two gold paragraphs, 43 reuse three and 63 reuse all four. These are new IDs within a familiar corpus. Do not pool with earlier runs or claim unseen-source accuracy.

We ran the frozen iterative ranker directly on CPU with MiniLM. We bypassed typed-path reservation and generation. We capped every run at 12,000 characters, scored the first five and eight selections of the same greedy run, and counted distinct supporting parent paragraphs. Retrieving a chunk does not establish that it contains the supporting sentence.

| Graph condition | Complete@5 | Recall@5 | Complete@8 | Recall@8 |
|---|---:|---:|---:|---:|
| Empty adjacency | 10/108 | 52.08% | 17/108 | 60.88% |
| Heading edges only | 36/108 | 65.97% | 54/108 | 78.01% |
| Half weight on one-word shared names | 36/108 | 69.91% | 62/108 | 82.18% |
| Full graph | 40/108 | 71.30% | 65/108 | 82.87% |

Heading filtering removes non-heading edges from the existing pruned graph. It does not rebuild neighbors. The full graph won 12 cases and lost eight against this filter at five chunks. Against discounting, it won five and lost one. Neither alternative gives enough reason to replace the current policy.

Of the 68 full-graph failures at five chunks, 30 missed one paragraph, 24 missed two, ten missed three and four missed all four. Only three of 108 selections repeated a parent. Removing duplicates alone cannot solve most misses. Increasing the budget recovered 25 cases, raising mean selected characters from 2,844 to 4,525. The extra 59% is a reading burden proxy, not measured token cost. Do not claim a same-budget improvement. Further tuning on these IDs would compromise evaluation. Seek a new source corpus with independently annotated supporting passages first.

## Reproduce

Follow [setup](REPRODUCE.md) for Python, the pinned model and dataset. The first command only replays saved selections. Use an unused output directory for the neural rerun.

```powershell
python -m benchmarks.deep_score results/deep
python -m benchmarks.deep_paths data/musique_full_v1.0_dev.jsonl output/deep-replay
python -m benchmarks.deep_score output/deep-replay
```

Compare to results/deep/summary.json. Tests also recompute the committed summary. This package adds Windows and Docker CI jobs. For local Windows PowerShell run .\Check-Windows.cmd from an extracted copy with Python 3.12 installed. Exit 2 leaves Docker pending. Local Docker uses an isolated in-process client. The CI container job tests actual HTTP. Neither Windows nor Docker was available on the audit machine.

## Independent answer review

The two Reader HTML files are standalone worksheets. Generate them again with `python -m benchmarks.blind_review build`. Give only Reader-A.html to one independent reader and only Reader-B.html to another. Neither should see this report, previous scores, method names or references before grading. They open the file locally, inspect passages, grade all 24 outputs and export JSON. No server or key required. No autosave. The same contexts recur and style may hint at the method.

```powershell
python -m benchmarks.blind_review reader-A.json reader-B.json
```

This command counts exact agreement and identifies disagreements and uncertainty. Resolve those cases against the original passages with a third reader before summarizing results by method and answerability. The analyst can match case IDs in results/document-generation-span-paired-reviewed/cases.jsonl. Keep raw notes private. This rubric judges joint support at response level. The older audit also judged each citation individually. Report them separately. The saved 24 outputs predate several fixes. The subsequent panel reviewed archived outputs. See [reviewer results](REVIEWERS.md).

One example illustrates the distinction. A date may be present in an episode listing even when the link from the named pilot to the series is missing. Another quote refers to "both systems" without identifying them. Exact substring checks cannot certify either chain. The next test should include missing bridges and ambiguous referents as well as clear positive cases.
