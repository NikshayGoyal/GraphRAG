# Release validation

The consolidated candidate contains the UTF-8 test fixes, water-source question fix, reader feedback, 11 additional regression cases, four-hop experiment and reviewer summary.

- The Linux suite covers 249 tests plus four subtests. Two benchmark replays check stored selections. The browser smoke test exercises retrieval, citations, the evidence-only fallback and session deletion.
- The Windows 3.12 log confirms 238 tests before the final reader patch. Docker build, in-container routes and the Windows-hosted demo were verified. The patched demo returned Echo Reservoir for the paraphrase and displayed the fallback for missing revenue. The final Windows suite and remote Docker job have their own CI checks.
- Review the [workflow](../.github/workflows/tests.yml) on the exact commit before tagging. Do not infer a remote pass from a local run.
- Follow [reproduction instructions](REPRODUCE.md) for fresh experiments. Reviewers assessed historical outputs. No new provider runs are implied.
- Use fictional or trusted non-sensitive inputs, one worker and loopback access. The transient document service is unsuitable for shared public hosting. Never commit private exports, secrets or uploaded documents.
