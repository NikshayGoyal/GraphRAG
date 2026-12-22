"""CPU-only MiniLM inference shared by the retrieval benchmark and public explorer."""
import hashlib
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

HASHES = {
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "model_quint8_avx2.onnx": "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
}
FOLDER = Path(os.getenv("MINILM_DIR", "cache/minilm"))
LOCK = Lock()


def download(folder):
    import urllib.request
    folder.mkdir(parents=True, exist_ok=True)
    root = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/"
    for name, digest in HASHES.items():
        path = folder / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        url = root + ("onnx/" if name.endswith(".onnx") else "") + name
        with urllib.request.urlopen(url, timeout=90) as response:
            data = response.read(26000000)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Unexpected MiniLM artifact " + name)
        path.write_bytes(data)


def load_encoder(folder, limit=256, threads=2):
    import onnxruntime as ort
    # CPU inference should not collect runtime telemetry.
    ort.disable_telemetry_events()
    from tokenizers import Tokenizer

    for name, digest in HASHES.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected MiniLM artifact " + name)
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=limit)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    model = ort.InferenceSession(str(folder / "model_quint8_avx2.onnx"), options,
                                 providers=["CPUExecutionProvider"])
    return tokenizer, model


def encode_vectors(encoder, texts):
    import numpy as np
    tokenizer, model = encoder
    batch = tokenizer.encode_batch(texts)
    mask = np.array([x.attention_mask for x in batch], dtype=np.int64)
    inputs = {"input_ids": np.array([x.ids for x in batch], dtype=np.int64),
              "attention_mask": mask, "token_type_ids": np.zeros_like(mask)}
    hidden = model.run(None, inputs)[0]
    pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
    vectors = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
    return vectors


def similarities(encoder, question, candidates):
    vectors = encode_vectors(encoder, [question, *candidates])
    return vectors[1:] @ vectors[0]


@lru_cache(maxsize=1)
def public_encoder():
    return load_encoder(FOLDER, limit=96, threads=1)


if __name__ == "__main__":
    download(FOLDER)
