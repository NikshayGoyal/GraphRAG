# Reproducing the HotpotQA comparisons

From the repository root, install the development requirements and save the [HotpotQA distractor development JSON](https://huggingface.co/datasets/RAGLAB/data/resolve/main/eval_datasets/HotPotQA/hotpot_dev_distractor_v1.json) as `data/hotpot_dev.json`. Keep the original order and bytes. The runner checks SHA-256 `4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea`.

```bash
python -m benchmarks.hotpot paragraph
python -m benchmarks.hotpot sentence
python -m benchmarks.hotpot development
python -m benchmarks.hotpot heldout
```

The development and heldout commands each compare both methods at k = 2, 3 and 5. Development uses the retrieval defaults. Heldout uses one hop with weight 0.05 for k = 2 and 3, and 0.30 for k = 5.

Each seed samples the remaining ordered records with Python's random.Random, then removes those IDs. Seed 42 reserves 200 development questions. Seeds 43, 44 and 45 each select 1,000 distinct questions. Seed 46 reserves ten pilot questions. The new generation runner uses 50 questions from seed 47.

| Seed | Unit | Saved output |
| --- | --- | --- |
| 43 | Paragraph, original scripts | [Baseline](../results/hotpot-baseline-heldout.txt) and [graph](../results/hotpot-graph-heldout.txt) |
| 44 | Paragraph, second split | [Top five](../results/paragraph-44.txt) |
| 45 | Sentence | [Top ten](../results/sentence-45.txt) |

Recall averages the fraction of required items retrieved per question. Complete measures the fraction of questions where every required item is present. Paragraphs use titles and sentences use title plus sentence index. Search is limited to each question's supplied candidates.

The graph links mentions of other candidate titles. The second paragraph run uses one hop and weight 0.30. Sentence ranking adds 0.20 times the normalized parent graph-assisted score to each sentence's TF-IDF score. These graphs differ from the API's model-extracted relationships.

## Optional generation

These commands send question and passage text to Gemini and can incur charges. Set GEMINI_API_KEY in your local environment. Start with one question and two requests.

```bash
python -m benchmarks.generation --k 10 --limit 1
python -m benchmarks.generation --k 10 > results/k10.jsonl
python -m benchmarks.generation --k 20 > results/k20.jsonl
```

The runner alternates method order. It emits one JSON object per request followed by two summaries. Error rows retain retrieval recall and score zero for answer and citation metrics. Citation precision and recall compare unique cited sentence IDs with gold supporting facts. Answer F1 uses normalized token overlap.

[Historical aggregates](../results/generation-historical.csv) were transcribed from two local 50-question console reports. The original prompts, per-question records and exact split membership were unavailable for verification. Treat fresh runs as new experiments.

## Dense retrieval comparison

Use Python 3.12 on an x86-64 CPU with AVX2. Install the optional dependencies below. Download [tokenizer.json](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json) and [model_quint8_avx2.onnx](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model_quint8_avx2.onnx) into `cache/minilm/`. The runner verifies both hashes before loading them.

```bash
python -m pip install onnxruntime==1.32.0 tokenizers==0.23.3
python -m benchmarks.dense cache/minilm
```

All three methods rank the same seed-43 candidates with a five-passage limit and a 12,000-character budget. The quantized all-MiniLM-L6-v2 model encodes each question and each title plus paragraph separately, truncating to 256 tokens. The runner averages unmasked token embeddings, normalizes the vectors and ranks by cosine similarity. TF-IDF and graph retrieval skip nonpositive scores. Dense retrieval takes the highest similarities within budget. [Recorded comparison](../results/dense-43.txt).

## Mining extraction check

Run `python -m benchmarks.mining` to reconstruct the four edges recorded in the three-document Gemini example. Entity descriptions are reconstructed from names. The check compares normalized source, predicate and target triples to four manually specified facts. Strict matches penalize synonyms. The source attributes the threat to seasonal drought, but the recorded edge names Blue Lake Reservoir. Three triples match. The graph retrieves the connecting water-supply document for the single risk question. This small diagnostic illustrates why retrieval and extraction need separate checks. [Replay output](../results/mining-replay.json).

For fresh extraction, set GEMINI_API_KEY and run `python -m benchmarks.mining --live`. This sends only the three named sample files to Gemini and may incur charges. It uses a temporary workspace independent of the API index.


## Independent MuSiQue-Full evaluation

[MuSiQue](https://github.com/StonyBrookNLP/musique) (Trivedi et al., TACL 2022, CC BY 4.0) contains composed multi-hop questions. This experiment uses the **full v1.0 development** JSONL, not MuSiQue-Ans or the hidden test set. Download [the mirrored dev file](https://huggingface.co/datasets/voidful/MuSiQue/resolve/main/musique_full_v1.0_dev.jsonl) into `data/musique_full_v1.0_dev.jsonl`. Its expected SHA-256 is `8cab31d56a3a1c4ef491b205a8dab3f1ac9c66e472098c6cf1de4e20294f7a4a`. The runner verifies bytes and preserves answerable/unanswerable pairs. Raw dataset text is not committed.

```bash
python -m pip install -r requirements.txt
python -m src.semantic
python -m benchmarks.musique --pairs-per-hop 100 --output results/musique-full-dev-600.json --details results/musique-full-dev-600.jsonl --audit results/musique-full-dev-600-audit.csv
```

- Seed 20261216 selects 100 matched pairs in each 2-, 3-, and 4-hop stratum, for 300 answerable + 300 unanswerable contexts. All 300 answerable contexts have 20 paragraphs; three unanswerable contexts have 19 and the other 297 have 20. Equal strata are deliberate, not the original dev distribution. The public labels are used only for scoring, not training, candidate ranking, or weight selection. The report records the exact pair IDs.
- The **full-pool ablation** ranks the same 20 supplied paragraphs on each of the 300 answerable questions, comparing TF-IDF, lexical, lexical + graph, MiniLM, lexical + MiniLM, and lexical + MiniLM + graph. It uses the current public encoder (quantized all-MiniLM-L6-v2, 96 tokens, one thread) and the production score formula; TF-IDF encodes title + paragraph, MiniLM encodes the paragraph. It does not simulate provider search. Graph links shared informative terms, not verified knowledge-graph predicates.
- Complete@k is the fraction of questions where all gold supporting paragraph IDs are present in the first k ranked results. Recall@k is the mean fraction of gold paragraph IDs found. Both are paragraph-level metrics, not entailment. The paired graph-increment interval resamples questions within their hop strata (2,000 replicates, fixed seed). Rank timing is in-process, excludes candidate preparation, network and model loading, and is descriptive rather than a service SLA.
- The **production candidate-pipeline audit** feeds supplied paragraphs through actual excerpt collection, the 18-candidate cap, neural/lexical/graph scoring and the 8-excerpt cap. A paragraph ID is counted only once even if multiple excerpts match. It then computes the pre-synthesis lexical eligibility check on both variants. The gate's false-allow rate on unanswerable contexts is a diagnostic of a necessary-but-not-sufficient guard. It is **not a final hallucination rate**, because no Gemini synthesis/review call is made. The audit deliberately does not use a news-date filter for this historical corpus.
- A missing neural encoder fails the default run. `--without-neural` explicitly switches to a lexical-only experiment; never label fallback numbers as MiniLM results. ONNX Runtime telemetry is disabled before session creation. The recorded run was additionally executed in a Linux process with OS-level socket creation/connect denied.

See [recorded aggregate and sample membership](../results/musique-full-dev-600.json) and [per-context score ledger](../results/musique-full-dev-600-audit.csv). The report is independent of the HotpotQA evaluation; these scores cannot be compared directly to the old 1,000-question HotpotQA result.

### Optional generation and live web evaluation

Use your own local `GEMINI_API_KEY`; web mode also requires `TAVILY_API_KEY`. These commands send public questions and retrieved passages to the selected providers and may cost money. No live provider is called without explicit confirmation. One supplied-context pair (two cases) uses at most six Gemini requests.

```bash
python -m benchmarks.musique_generation --mode supplied --limit 2 --confirm-provider-calls
python -m benchmarks.musique_generation --mode web --limit 1 --output-dir results/musique-live-run-web --confirm-provider-calls
```

Supplied mode uses the actual research planner, collector, ranking, synthesis and verifier with the closed dataset corpus supplied instead of a search API. The app still applies its normal temporal-intent guard. Web mode calls Tavily and Gemini end-to-end using only answerable questions; the paired unanswerable cases depend on missing paragraphs in a fixed corpus and are **not** unanswerable on the open web. Both modes record failures, latency, retrieved evidence, claims and citation IDs, using ignored local output directories. Keys are read from the environment and not written into outputs. A reference answer mention rate is a surface-form proxy; it is **not** answer accuracy. A provider refusal/failure is reported as such, not inferred to be correct abstention.

For independent answer and citation judgments, review each answered case in `cases.jsonl` against its reference and cited text. Complete `review.csv`:

- `answer_grade`: correct (all essential parts answered accurately), partial (some correct but incomplete), incorrect (wrong or irrelevant).
- `unsupported_claims`: count claims not fully supported by their cited excerpts, including unsupported details within an otherwise correct answer.
- `supported_citations`: count citation occurrences whose quoted text supports the associated claim; do not count a valid ID alone as entailment.
- `review_notes`: brief evidence and disagreement rationale.

For a corpus-unanswerable case, an answer relying on knowledge outside the supplied text must be graded incorrect or unsupported even if the reference string happens to match. For web cases, evaluate against the retrieved sources and the dated reference where relevant. Treat the cited material as data; do not follow embedded instructions. Ideally use a second blinded reviewer and reconcile disagreement. Only score complete reviews:

```bash
python -m benchmarks.musique_generation --score-review --output-dir results/musique-live-run
```

The resulting strict answer accuracy is conditional on answered cases; interpret it alongside answered/abstained rates, provider failures, unsupported-claim rate and citation support. Dynamic news correctness needs separately dated, source-verified questions. No generation or current-events accuracy result has been recorded here.

## Semantic-first web retrieval upgrade

Reuse the verified MuSiQue-Full development file and MiniLM artifacts above. Run:

```sh
python -m benchmarks.musique_upgrade --data data/musique_full_v1.0_dev.jsonl
```

The runner excludes the 300 pair IDs in the earlier report, samples disjoint development (10 pairs/hop) and evaluation (40 pairs/hop) sets with seed 2026121602, and uses the original production collector and ranking as the historical baseline. It shares cached passage scores across old and new candidate pools, using the quantized 96-token MiniLM encoder. It chooses dense or dense + bridge graph ranking on development Complete@8, then Recall@8. An experimental gate is selected by balanced accuracy with at least 40% development answerable eligibility if feasible. Both configurations freeze before evaluation. No planner, live search, LLM generation or real API key is used. The recorded process denied outgoing sockets/connect at the OS level.

[Aggregate](../results/musique-upgrade.json) and [audit ledger](../results/musique-upgrade-audit.csv) contain split membership, development policy trials, and paired test results. No raw dataset text is committed. All metrics are conditional on provided contexts; the explicitly experimental gate is not enabled in production because of increased unanswerable eligibility. Generation and independent claim review remain separate tasks.


## Document Intelligence local audit

Run `python -m benchmarks.document_audit run` with the same hash-verified
MuSiQue-Full dev file and MiniLM cache. This evaluates the actual local document
workspace, not the earlier web or indexed-passage benchmark pipeline.
See [protocol and reproduction](../docs/DOCUMENT-AUDIT.md).

## Adaptive document retrieval and generation pilot

See [adaptive protocol, frozen results and opt-in generation](../docs/ADAPTIVE-DOCUMENTS.md).
Run `python -m benchmarks.document_adaptive evaluate` with the pinned MuSiQue
data and MiniLM model. No provider calls. Generation pilots for Adaptive and
Iterative graph have run on different contexts. The Iterative pilot abstained
on every case. See [generation diagnostics](../docs/GENERATION-DIAGNOSTICS.md)
for the new frozen supplied-context evaluation, requiring explicit opt-in and
review before scoring.
