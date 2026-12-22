> The bullets below refer to the **older mixed-hop experiment**. For current two-hop results, scope and counterexamples see the [validation report](VALIDATION-REPORT.md). Do not combine the two 120-question samples.

# GraphRAG | Resume and interview guide

## 09 / Portfolio positioning

### Resume copy | ASCII

**GraphRAG | Multi-Hop Evidence Retrieval**

*Tracing relationships across documents and retrieving supporting passages for multi-hop questions*

- Built a FastAPI document search tool combining TF-IDF, MiniLM embeddings and NetworkX relationship graphs.
- Raised Complete@5 from 26.67% to 50.83% by enabling passage links on 120 MuSiQue dev questions.
- Evaluated five retrieval methods on 180 questions and added regression tests for citations and abstentions.

Use first-person ownership only for work you can explain and substantiate. The archive includes reconstructed and assisted code. Be explicit about who designed, implemented, reviewed and ran each part. Use the 120-question comparison as the main claim. The 180 questions comprise two distinct cohorts, not one combined accuracy score.

### Thirty-second pitch

"I investigated whether a small document search system could retrieve every source needed for a multi-step question. I compared an iterative ranker against the same ranker with its passage links removed. On 120 questions it recovered every supporting paragraph 61 times with links and 32 without them. I also found that some links cause drift and that exact citations can still support the wrong conclusion. That's why the default interface exposes evidence and keeps generation optional."

### Two-minute walkthrough

"Imagine a risk analyst asking which reservoir a parent company's plant depends on. One document names the subsidiary, another names the plant and a third gives the water source. A keyword search may find the parent but miss the plant. I maintain two separate graphs. Explicit relationships can support a short, cited path. Shared mentions can help find another passage, even when we cannot prove a relationship.

"I combine TF-IDF with a compact CPU encoder and expand from selected evidence. To isolate the contribution of links I removed all adjacency lists and kept the scoring policy, inputs and budget fixed. On the same 120 questions, links gained 30 complete evidence sets and lost one. I then checked overlap and found earlier supporting text on 104 questions. A separate filtered two-hop cohort still favored links. I cannot extrapolate that to four hops or enterprise data.

"Finally, I tested whether better retrieval meant correct answers. In a small historical paired generation review, each method produced just one fully grounded answer out of six answerable cases. I would use this as an evidence review tool today. The next step is a blinded test with analysts on representative documents."

## 10 / Technical cross-questions

### Why call this GraphRAG if answers are optional?

The application retrieves graph-linked evidence and optionally conditions a generator on it. It also has a separate deterministic path reader. The main experiment evaluates retrieval alone. If asked whether it replicates Microsoft's pipeline, say no. It uses local mention expansion and extractive community reports rather than hierarchical global synthesis.

### Why not just use a vector store? Would HNSW help?

A high similarity score often finds the starting entity but misses the bridge. Following a document mention can reveal a source with few words in common with the question. The supplied pools contain about 20 paragraphs. An approximate nearest-neighbor index adds little there. For a large corpus, measure first-stage ANN recall separately from graph reranking and final answer quality.

### How do you know the graph caused the gain?

Removing adjacency from the same prepared features removes frontier bonuses and the derived queries. Relative to that controlled condition, the full method improved complete coverage by 29/120. Comparing it only to TF-IDF would also change neural scoring, heading handling and clause coverage. I cannot separate probe wording from link strength without another intervention.

### Why Complete@5 instead of ordinary recall?

A four-hop question with three gold passages found earns 75% recall but zero complete credit. The answer may depend entirely on the missing source. Complete coverage is a better diagnostic for that failure but still overstates sufficiency when only part of a gold passage is retrieved. Sentence-level support and answer grading are needed.

### What does the confidence interval mean?

I compute a difference for each question in {-1, 0, 1}, resample pairs within hop strata and take the 2.5th and 97.5th percentiles of 10,000 mean differences. The main estimate is +24.17 points. A 95% interval describes uncertainty under the sampling procedure. It does not guarantee the next corpus will show that gain. Repeated passages can induce dependence.

### Why not compare percentages from different pilots directly?

Different questions change difficulty. Use the same IDs, provider version, evidence budgets, prompts where applicable and review rubric. Keep unanswered cases in the denominator. In the secondary two-hop cohort the paired comparison with Adaptive has nine wins and two losses, exact p about 0.065. I would not claim a decisive win over Adaptive there.

## 11 / Engineering and failure scenarios

### A passage says profit changed by -5%. The answer says 5%. Can this slip through?

The earlier numeric check dropped the sign. The updated guard preserves the sign, decimal and percent token and checks the final target too. That is still a lexical filter. It cannot detect all changes in units, swapped entities, accounting notation or selective quotation. Review the full source and test the exact failure case.

### Two sources disagree. Which one wins?

For a recognized contradiction on a requested typed edge the deterministic reader refuses to complete the path. Multiple competing edges also trigger abstention. Dates and ambiguous entities need explicit resolution policies. Do not silently resolve conflicts by choosing the most similar passage.

### What if the generator cites the right sentence but answers the wrong question?

The historical episode example had a valid date but did not establish the required connection to a pilot episode. The app checks that certain named anchors appear in a claim and a supporting quote. That catches the known case. It can reject aliases and cannot prove entailment. A blinded test on new cases is still necessary.

### Which optimization mattered? How did you measure it?

The lexical path repeatedly fitted the same vocabulary and transformed probes one at a time. Reusing an index-local matrix and batching queries reduced warm lexical medians from about 16-19 ms to 2-3 ms over two runs per build. The ranking digests matched. Neural feature extraction dominates cold queries. I would measure first-query latency, steady-state p95, memory and saturation independently.

### What happens when a model or service is unavailable?

Local document modes expose a lexical fallback. The neural experiment stops rather than publishing fallback metrics. A provider error must preserve retrieved evidence without being credited as a correct abstention. Optional extraction, web research and model review have different failure modes. The private index path preserves its last complete snapshot after a failed rebuild.

### How would you scale this to a million documents?

Separate ingestion from serving. Build an inverted mention index and a first-stage lexical and vector retrieval service. Apply graph expansion only to bounded candidates. Filter every retrieved neighbor by authorization and preserve document version and offset. Measure lost first-stage support, latency and dollars per correctly grounded response before adding infrastructure. None of this scale was demonstrated here.

### What would make you remove the graph?

If a simpler hybrid system matched complete coverage and grounded answer quality on representative data, while costing less or responding faster, I would choose it. The graph is justified only where it reliably retrieves otherwise missed evidence.
