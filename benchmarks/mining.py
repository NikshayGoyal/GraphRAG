"""Score recorded or freshly extracted edges on the three mining documents."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import load_dotenv

from pipeline import build_index
from src.chunking import chunk_documents, parse_document
from src.gemini_client import GeminiClient
from src.graph_builder import build_knowledge_graph
from src.search import retrieve

# Reconstruct the recorded API edges. Original entity descriptions were unavailable.
RECORDED = {
    'mine_operations.txt': [('Arctic Mining', 'operates', 'Silver Ridge Mine'),
                            ('Silver Ridge Mine', 'produces', 'Copper')],
    'water_supply.txt': [('Silver Ridge Mine', 'depends_on', 'Blue Lake Reservoir')],
    'risk_report.txt': [('Blue Lake Reservoir', 'threatens', 'Copper Production')],
}
EXPECTED = {
    ('ARCTIC MINING', 'operates', 'SILVER RIDGE MINE'),
    ('SILVER RIDGE MINE', 'produces', 'COPPER'),
    ('SILVER RIDGE MINE', 'depends_on', 'BLUE LAKE RESERVOIR'),
    ('SEASONAL DROUGHT', 'threatens', 'COPPER PRODUCTION'),
}
QUESTION = 'What environmental risk threatens copper production at the mine operated by Arctic Mining?'


def replay(documents):

    chunks = chunk_documents(documents)
    extractions = []
    for chunk in chunks:
        edges = RECORDED[chunk['source']]
        names = sorted({n for source, _, target in edges for n in (source, target)})
        extractions.append({
            'chunk_id': chunk['id'],
            'entities': [dict(name=n, description=n, type='unknown') for n in names],
            'relationships': [dict(source=s, predicate=p, target=t, description=p) for s, p, t in edges],
        })
    return dict(chunks=chunks, graph=build_knowledge_graph(extractions))


def score(index):
    actual = {(s, p, t) for s, t, p in index['graph'].edges(keys=True)}
    result = {'expected_edges': len(EXPECTED), 'extracted_edges': len(actual),
              'matched_edges': len(actual & EXPECTED), 'missing': sorted(EXPECTED - actual),
              'unexpected': sorted(actual - EXPECTED)}
    for mode in ('TF-IDF baseline', 'Graph + text'):
        rows = retrieve(QUESTION, index, mode, top_k=3)['evidence']
        result[mode] = [row['source'] for row in rows]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--live', action='store_true', help='Send three documents to Gemini')
    args = parser.parse_args()
    documents = [parse_document(name, (Path('data/documents') / name).read_bytes()) for name in RECORDED]
    if args.live:
        load_dotenv('.env')
        if not os.getenv('GEMINI_API_KEY'):
            parser.error('Set GEMINI_API_KEY for live extraction')
        with TemporaryDirectory() as folder:
            index = build_index(documents, Path(folder), GeminiClient(os.environ['GEMINI_API_KEY']))
            if index['status'] != 'complete':
                raise SystemExit(index['failures'])
    else:
        index = replay(documents)
    print(json.dumps({'mode': 'live' if args.live else 'replay', **score(index)}, indent=2))


if __name__ == '__main__':
    main()
