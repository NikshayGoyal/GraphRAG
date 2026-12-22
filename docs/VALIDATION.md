> Historical record. See [release checks](RELEASE-CHECKLIST.md) and [subsequent reviewer results](REVIEWERS.md) for updates.

# Historical validation record

These observations predate the December 21 audit. For current results see [audit](AUDIT.md).

# Local validation

## Recorded results

Historical HotpotQA and MuSiQue reports are preserved in `results/`. They are retrieval experiments on supplied candidate passages, not open-domain answer quality. The MuSiQue 600-context audit and separate 240-context upgrade audit are reproduced by the recovered runners; see [benchmarks](../benchmarks/README.md).

The fresh pilot uses six answerable and six unanswerable contexts excluded from all earlier experiments; see [answer quality](ANSWER-QUALITY.md). Complete@8 was 3/6 answerable; strict gate allowed 0/6 answerable and 0/6 unanswerable. The experimental relaxation admitted 1/6 answerable and 2/6 unanswerable; not enabled in the HTTP service. No generated-answer accuracy or hallucination rate was measured.

## Reconstructed local application

Test suite covers endpoints, authorization, isolation, expiry, resource limits, model-quote validation, provider failures, rankings, historical benchmark runners and Streamlit. Generation is mocked in tests. The real quantized MiniLM model also ran locally and correctly scored the relevant retrieval-augmented generation candidate higher than an unrelated clothing candidate. JavaScript files pass syntax checks; event intent is exercised in Node.

A full interactive Chromium test was attempted but the execution environment has a launcher without the browser binary. Browser layout and complete click flows must still be verified on Windows. Live public Wikipedia/Wikidata/Tavily/Gemini calls were not exercised in this recovery. Standalone news and purpose-built directories are not reconstructed and fail explicitly; the supported optional path is BYOK live web research. No claim of production readiness.

Local-only default. Do not expose the development server or document endpoints to the internet. PDF/DOCX parsing of untrusted documents requires stronger isolation before hosting arbitrary users.

### Recovery test run

Python 3.12, FastAPI 0.167.0, Uvicorn 0.56.0, prometheus-client 0.26.0, pandas 2.3.3, NetworkX 3.7: `90 passed`, 4 subtests passed. One dependency deprecation warning (Starlette TestClient/httpx). Actual CPU MiniLM match scores: 0.0842 for unrelated clothing, 0.8987 for the relevant retrieval-augmented generation passage; this is a smoke test, not an accuracy measurement. Bundled/concatenated JavaScript syntax checks passed.
