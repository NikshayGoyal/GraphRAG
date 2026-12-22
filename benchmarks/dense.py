"""Compare three rankers on identical HotpotQA candidates without API calls."""
import argparse
import hashlib
from pathlib import Path
from statistics import mean

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from benchmarks.hotpot import build_index, split
from src.search import retrieve


def load_encoder(folder):
    ort.disable_telemetry_events()
    hashes = {
        'tokenizer.json': 'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037',
        'model_quint8_avx2.onnx': 'b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21',
    }
    for name, digest in hashes.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected model file: {name}')
    tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    model = ort.InferenceSession(str(folder / 'model_quint8_avx2.onnx'), options,
                                 providers=['CPUExecutionProvider'])
    return tokenizer, model


def dense_top_five(encoder, question, chunks):
    tokenizer, model = encoder
    batch = tokenizer.encode_batch([question] + [c['text'] for c in chunks])
    mask = np.array([x.attention_mask for x in batch], dtype=np.int64)
    inputs = {'input_ids': np.array([x.ids for x in batch], dtype=np.int64),
              'attention_mask': mask, 'token_type_ids': np.zeros_like(mask)}
    hidden = model.run(None, inputs)[0]
    pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
    vectors = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
    scores = vectors[1:] @ vectors[0]
    found = set()
    remaining = 12000
    for i in sorted(range(len(chunks)), key=lambda i: (-scores[i], chunks[i]['id'])):
        size = len(chunks[i]['text'])
        if size <= remaining:
            found.add(chunks[i]['id'])
            remaining -= size
        if len(found) == 5:
            break
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--limit', type=int, default=1000)
    args = parser.parse_args()
    if not 1 <= args.limit <= 1000:
        parser.error('limit must be between 1 and 1000')
    encoder = load_encoder(args.folder)
    results = {name: [] for name in ('TF-IDF baseline', 'Graph + text', 'MiniLM')}
    for item in split(43)[:args.limit]:
        index = build_index(item)
        required = {title for title, _ in item['supporting_facts']}
        for mode, rows in results.items():
            if mode == 'MiniLM':
                ids = dense_top_five(encoder, item['question'], index['chunks'])
            else:
                ranked = retrieve(item['question'], index, mode, top_k=5, hops=1)
                ids = {chunk['id'] for chunk in ranked['evidence']}
            rows.append((len(ids & required) / len(required), required <= ids))
    for mode, rows in results.items():
        recall, complete = zip(*rows)
        print(f'{mode} seed=43 n={len(rows)} Recall@5={mean(recall):.2%} Complete@5={mean(complete):.2%}')


if __name__ == '__main__':
    main()
