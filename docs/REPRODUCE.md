# Reproduce the audit

Start from the [README](../README.md). Use a new directory, Python 3.12 and one process. No keys are needed. The Linux x86-64 audit used Python 3.12.16. For direct version constraints on Windows use requirements-dev.txt and constraints-audit.txt. For Linux use the complete package snapshot below. The lock records versions, not wheel hashes.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-audit-linux-py312.lock
python -m pip check
python -m pytest -q
python -m benchmarks.link_audit check
python -m benchmarks.link_audit check --transfer
python evaluate.py --output evaluation_results.json
python -m uvicorn api:app --host 127.0.0.1 --port 8001
```

The checks recompute metrics from stored selections. They do not download data, run the encoder or invoke a generation provider. Tests re-score both archived generation ledgers in temporary directories. The simple synthetic evaluation covers six hand-authored examples and is a smoke check.

## Recompute the rankings

Use the [dataset links](../benchmarks/README.md). Download the exact full v1.0 MuSiQue dev JSONL as data/musique_full_v1.0_dev.jsonl, and the distractor HotpotQA file as data/hotpot_dev.json. Preserve the bytes. From the root of the checkout, with the environment active:

```bash
python -m src.semantic
python -m benchmarks.hotpot heldout
python -m benchmarks.link_audit run --out output/replay-links
python -m benchmarks.link_audit check --out output/replay-links
python -m benchmarks.link_audit run --transfer --out output/replay-transfer
python -m benchmarks.link_audit check --transfer --out output/replay-transfer
python -m benchmarks.warm_latency
```

On Windows replace python with `& $py` when using the README variable. Choose new output paths for every run. Do not invoke freeze on existing manifests. Download/setup needs a network connection. For offline experiments after setup, isolate the runtime from the network. Our Linux CPU runs denied socket access at OS level. No paid credentials are used by these commands.

Run this from the checkout to compare saved and reproduced rankings, ignoring wall time:

```python
import json
from pathlib import Path
def read_rows(path):
    return [{k:v for k,v in json.loads(line).items() if k != "feature_ms"}
            for line in Path(path, "pairs.jsonl").read_text().splitlines()]
for group in ("links", "transfer"):
    if read_rows("results/"+group) != read_rows("output/replay-"+group):
        raise ValueError("Inspect drift in "+group)
```

The earlier 60-question comparison is described in [Iterative documents](ITERATIVE-DOCUMENTS.md). To re-run evaluation without reselecting a policy, copy results/document-iterative-manifest.json and results/document-iterative-policy.json to a fresh output/legacy directory, then run `python -m benchmarks.document_iterative evaluate --out output/legacy`. Interpret the timing fields as ranking over shared prepared features. For the lexical microbenchmark run benchmarks/warm_latency.py against each source tree with that tree first on PYTHONPATH. Compare the selection_hash before comparing times.

## Optional checks

- Browser smoke in a disposable environment: install Playwright, install its chromium browser or set CHROMIUM_BIN to a compatible executable, then run `python -m benchmarks.browser_smoke`. It starts an ephemeral loopback service, uses only fictional documents and forces the no-model path.
- Optional PDF check requires ReportLab and the MuSiQue file. Run `python -m benchmarks.document_pdf_smoke --out pdf-check.json`. This uses generated pages.
- Local container: check Docker Desktop is using Linux containers, then run `docker compose up --build -d`. Visit http://127.0.0.1:8000/health and /benchmarks. Test both sample questions, then use `docker compose down`. The private index volume persists. No Docker run is claimed in this audit.
- The [archived diagnostic protocol](GENERATION-DIAGNOSTICS.md) documents opt-in paid actions. Do not send confidential files to a provider. Reproduction of archived labels is different from generating new answers.
- The CI matrix is a configuration, not evidence of remote success. Run on a review branch before publishing. Use fresh manifests for any new experiments and exclude both current cohorts in addition to previously used IDs.
