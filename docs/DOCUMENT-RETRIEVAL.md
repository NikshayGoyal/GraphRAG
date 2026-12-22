# Document Intelligence: evidence paths and hybrid retrieval

This local workspace upgrade replaces the token-level co-occurrence clique with
conservative explicit sentence-level relationships and adjacent named co-mentions.
No new dependency is required.

## Workflow

1. Index up to five documents. Typed evidence links retain original passages.
   The local extractor is a limited pattern matcher, not neural NER or relation
   extraction. Gemini extraction remains optional; its model-extracted candidates
   require source review and are not eligible for deterministic path answers.
2. **Semantic + graph** combines TF-IDF, MiniLM cosine similarity from overlapping
   windows, and a bounded typed graph traversal. If the verified local model is
   unavailable or busy, the UI explicitly reports lexical/graph fallback.
   Scores are ranking heuristics, not confidence probabilities.
3. Supported exact questions can be parsed into up to four directional
   relationship steps. A complete, unique path must be retained within the same
   passage/character budget. Missing steps, recognized explicit contradictions,
   ambiguity and inadequate budgets do not produce a deterministic answer.
4. A deterministic answer displays its exact source sentences and a focused graph.
   The full graph is also accessible; where typed links are present, co-mentions
   are omitted from its default visualization (available in exported evidence).
   Optional Gemini generation is separately identified and uses the existing
   exact-quotation and second-model review. It cannot override a recognized
   ambiguous, missing or contradicted deterministic chain.

## Reproducible local checks

The three fictional reports previously yielded 16 nodes and 53 links.
Rebuilding them with this extractor yields six nodes and five explicit links.
The known reservoir question yields Echo Reservoir via:
Aster Holdings --owns--> Boreal Components --operates--> Cedar Plant
--depends_on_water_from--> Echo Reservoir.
All three source sentences are retained and inspectable. Renamed-entity,
four-hop, reversed-edge, conflicting, ambiguous, insufficient-budget,
unrecognized-query and mocked semantic-fallback regression cases are covered
by `tests/test_document_graph.py`. The installed, hash-verified MiniLM
model was also exercised against the sample collection locally.

These are synthetic regression checks, not an independent quality benchmark.
The existing HotpotQA and MuSiQue results belong to their original retrieval
pipelines and are unchanged. The new ranking weights and threshold are heuristic
choices and have not been tuned or evaluated on an independent corpus.

## Boundaries

The local parser only recognizes supported complete sentence and question
patterns. It does not resolve arbitrary entity aliases or coreference, infer
entity types from context, fully interpret negation/temporality, classify
intermediate role descriptions, establish real-world truth, or understand all
domains. Even when an exact quote is present, context can change its meaning.
Ambiguous or unrecognized queries may need clarification, manual evidence
review or optional model synthesis. A model checking another model's claims is
not independent verification. No live-provider accuracy evaluation was run.
