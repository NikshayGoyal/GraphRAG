# Independent answer-quality evaluator

## Reproduction

The public dataset is MuSiQue-Full v1.0 development (CC BY 4.0), with a pinned expected SHA256 in `benchmarks/musique.py`. Download the exact file named `musique_full_v1.0_dev.jsonl` from the dataset mirror linked in the earlier benchmark README and place it under `data/`. The dataset is not bundled in the checkpoint. Model weights are also not bundled; `python -m src.semantic` downloads and SHA256-verifies the quantized MiniLM model and tokenizer.

Install the requirements in a fresh Python 3.12 environment. From this directory:

```powershell
python -m pip install -r requirements.txt
python -m src.semantic
python -m unittest discover -s tests -p "test_*.py" -q
python -m benchmarks.answer_quality prepare
python -m benchmarks.answer_quality audit --split pilot
```

The recorded pilot used real local MiniLM inference with OS socket access denied. The provided `offline_local.py` is a Linux-only optional wrapper; ordinary Windows runs above disable ONNX telemetry in the existing encoder and do not invoke a web or LLM provider for prepare/audit.

### Pilot results (12 supplied contexts)

| Metric | Result |
|---|---:|
| Answerable complete evidence at 8 | 3/6 |
| Strict gate allows answerable | 0/6 |
| Strict gate allows unanswerable | 0/6 |
| Experimental gate allows answerable | 1/6 |
| Experimental gate allows unanswerable | 2/6 |

These are small-pilot retrieval and **pre-synthesis eligibility** measurements, not answer accuracy. No paid provider calls were made. The 120-context evaluation remains unused; do not tune on it.

### Generation experiment — not run yet

Obtain an appropriate Gemini key and configure it locally via a secure environment variable. Never put credentials in CLI arguments, source code, screenshots or chat. Choose an available model identifier; for reproducibility use a pinned model snapshot where supported. The pilot permits a maximum of 36 Gemini requests per gate variant; a full 120-context evaluation permits at most 360. Provider quotas or costs may apply. There are no Tavily calls: each question uses its supplied dataset paragraphs.

Only after explicit approval:

```powershell
python -m benchmarks.answer_quality generate --split pilot --gate strict --model YOUR_MODEL_ID --confirm-provider-calls --out results/answer-quality-run-pilot-strict
python -m benchmarks.answer_quality generate --split pilot --gate semantic-review --model YOUR_MODEL_ID --confirm-provider-calls --out results/answer-quality-run-pilot-semantic
```

The experimental gate is not a production recommendation. It has increased incorrect-context eligibility in prior audits. Model verification may incorrectly approve unsupported claims, so actual human review is required.

Review every row of the three generated CSVs. Grade answer as correct/partial/incorrect based on the question, reference and supplied context. Grade individual claim and citation support as supported/unsupported/uncertain, using the exact cited text (read the full passage for citation review). Check the entire answer, including multi-hop claims. Ideally use independent reviewers and resolve disagreements; this code does not automate or claim independent human review.

Then score, for example:

```powershell
python -m benchmarks.answer_quality score --out results/answer-quality-run-pilot-strict
```

Metrics include strict correctness across *all* answerable cases (including abstentions), false answers on unanswerable contexts, supported/unsupported/uncertain claims, citation support and provider failure rates. Report the sampling and scope. Do not interpret corpus answerability as universal web truth.

