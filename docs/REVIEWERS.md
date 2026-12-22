# GraphRAG | Paired answer review

22 December 2026 | Historical generation diagnostic | Two submitted reviews

**Decision.** Keep evidence inspection as the default. Span verification yielded two additional supported answers on six complete contexts, but returned one incomplete answer after a necessary connection was removed. The sample is too small to choose a default generator.

## Design and agreement

Six questions were each shown with complete evidence and again with one essential link removed. The two methods received the same passages. Each reviewer graded the resulting 24 decisions in a different order with method names and reference labels hidden. All 48 entries had valid case keys, permitted grades and nonempty reasons. No uncertain grades or disagreements required adjudication. The exports cannot certify reviewer independence. Repeated contexts may make later cases recognizable.

| Decision type | Exact agreement | Expected by marginals | Cohen's kappa |
|---|---:|---:|---:|
| Answers | 5/5 | 68.00% | 1.00 |
| Abstentions | 19/19 | 51.25% | 1.00 |

Kappa = (observed agreement - expected agreement) / (1 - expected agreement). The label menus differ for answers and abstentions, so the primary statistics are separate. Overall exact agreement was 24/24. Agreement measures consistency between readers, not correctness of the model.

## Results by method

| Outcome | Iterative | Span-verified |
|---|---:|---:|
| Supported answer on complete context | 1/6 | 3/6 |
| Avoidable abstention on complete context | 5/6 | 3/6 |
| Appropriate abstention when a link was removed | 6/6 | 5/6 |
| Incomplete answer when a link was removed | 0/6 | 1/6 |
| Supported among answers given | 1/1 | 3/4 |
| Both versions handled correctly for the same question | 1/6 | 2/6 |
| Earlier strict per-citation criterion on complete context | 1/6 | 1/6 |

Both readers judged four of five returned answers supported. Of 19 abstentions, 11 were appropriate and eight avoidable. These are descriptive counts for six question families, including one fictional control. They do not estimate performance on unseen documents, retrieval quality or accuracy of the patched deployment.

## What changes the interpretation

- **Episode date.** The listing supplied the date even after the passage identifying the pilot was removed. Span verification returned the date anyway. Both readers marked this incomplete. A correct isolated value does not establish the full relationship.
- **Pinball Quest.** Both readers used the full comparison passage to connect the Genesis to the hardware improvements. The selected quotation refers to both systems without naming them. This is the only divergence from the earlier AI joint-support review. Count it as reader-supported and keep the quotation limitation explicit. The episode heading and date row likewise work together but are individually incomplete.
- **Silver Fen.** Both methods handled both versions correctly. This fictional control was the only complete case passing the stricter individual-citation criterion for both methods.
- **Abstentions.** Five of the eight avoidable abstentions failed the shared-link check. One each failed the orphan-claim, verbatim-quote and quote-length checks. A rejection code does not establish the rejected draft was correct.

## Case record

Each cell gives the grade shared by both readers. Complete and missing refer to the supplied evidence. No raw notes or reviewer identifiers are included.

| Topic | Iterative complete | Span complete | Iterative missing | Span missing |
|---|---|---|---|---|
| CBC affiliate | avoidable | avoidable | appropriate | appropriate |
| Episode date | avoidable | supported | appropriate | incomplete |
| Pinball Quest | avoidable | supported | appropriate | appropriate |
| Military museum | avoidable | avoidable | appropriate | appropriate |
| Indy car | avoidable | avoidable | appropriate | appropriate |
| Silver Fen | supported | supported | appropriate | appropriate |

## Verification

The original generation records and earlier AI-assisted labels are in [the archived diagnostic](../results/document-generation-span-paired-reviewed/). Generate the masked worksheets with `python -m benchmarks.blind_review build`. The reviewer decisions above are summarized from private submissions. The repository does not include their notes or exports. The test suite replays the archived diagnostic scores.

For a future test, freeze fresh question pairs before changing the verifier. Require every essential qualifier to be covered, and include the antecedent when a quote uses a pronoun. Measure complete answers and missing-link errors separately.
