# Local recovery record

- Baseline: archive of b4bee7508c1f43c556764576bd2a3f182d6eef7e.
- Preserved historical engine, pipelines, CLI, Streamlit, HotpotQA runners/results and source provenance.
- Integrated recovered UI, public web research/selector/API, semantic encoder, MuSiQue and fresh answer-quality evaluation.
- Recreated FastAPI routes, document sessions/graph extraction/passage retrieval and bounded semantic-match endpoint. Missing news calendar and special-source adapters return explicit unavailable responses. The UI sends such questions to optional user-key live web research instead.
- Added mandatory exact quote matching, numeral guard and second model review to standard document synthesis paths; invalid or incomplete claims abstain, provider failures are explicit. Historical benchmark generation scripts are separate experiments, not the current app.
- No actual Gemini or Tavily calls were made during tests. Real MiniLM inference succeeded. No external Git repository was created, modified or published.
- Excluded model weights and benchmark datasets from transfer archive to keep it small; model download verifies hash, data instructions in benchmark README.
- The user retains the original Windows checkout including untracked older exploratory scripts; do not overwrite that checkout.
