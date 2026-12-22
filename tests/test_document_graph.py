"""Local deterministic and mocked dense regression cases (no provider calls)."""
import pytest
from src.chunking import parse_document
from src.document_api import build, parse_inputs
from src.document_retrieval import document_search
from src.document_graph import local_extract, trace_plan

QUESTION = ('Which reservoir supports the plant operated by '
            'the company owned by Aster Holdings?')

def collection(*texts):
    return build([parse_document(f'part-{i}.txt', text.encode()) for i,text in enumerate(texts)], None)

def query(index, question=QUESTION, **kwargs):
    return document_search(question,index,mode='Graph + text',**kwargs)

def test_sample_exact_path_and_graph():
    idx=build(parse_inputs({'sample':True}),None)
    assert idx['stats']['entities']==6
    assert idx['stats']['relationships']==5
    assert 'OWNS' not in idx['graph'] and 'DEPENDS' not in idx['graph']
    run=query(idx)
    assert run['answer'] is None # deterministic path, never a model claim
    path=run['reasoning']
    assert path['status']=='supported' and path['answer']=='Echo Reservoir'
    assert [step['predicate'] for step in path['steps']]==['owns','operates','depends_on_water_from']
    assert len({s['document'] for s in path['steps']})==3
    for step in path['steps']:
        source=next(c for c in run['evidence'] if c['id']==step['chunk_id'])
        assert step['quote'] in source['text']
    assert query(idx,top_k=2)['reasoning']['status']=='budget_limited'

def test_new_names_reverse_and_four_hops():
    idx=collection('Northwind Group owns Alpine Systems.',
                   'River Plant is operated by Alpine Systems.',
                   'River Plant draws water from Silver Reservoir.',
                   'Silver Reservoir is located in Coastal Region.',
                   'Decoy Group owns Other Company. Other Company operates False Plant.')
    q='Which reservoir supports the plant operated by the company owned by Northwind Group?'
    assert query(idx,q)['reasoning']['answer']=='Silver Reservoir'
    assert query(idx,'Who operates River Plant?')['reasoning']['answer']=='Alpine Systems'
    assert query(idx,'Which reservoir does the plant operated by the company owned by Northwind Group draw water from?')['reasoning']['answer']=='Silver Reservoir'
    # Four typed edges; the third nest is written as a role + relation and
    # deliberately tests traversal depth independently of the sample names.
    idx=collection('Northwind Group owns Alpine Systems.',
                   'Alpine Systems owns Coastal Energy.',
                   'Coastal Energy operates River Plant.',
                   'River Plant draws water from Silver Reservoir.')
    q='Which reservoir supports the plant operated by the company owned by the company owned by Northwind Group?'
    r=query(idx,q)['reasoning']
    assert r['status']=='supported' and len(r['steps'])==4

@pytest.mark.parametrize('texts,status',[
    (('Aster Holdings owns Boreal Components.','Boreal Components operates Cedar Plant.'),'insufficient'),
    (('Aster Holdings owns Boreal Components.','Boreal Components operates Cedar Plant.','Cedar Plant depends on water from Blue Reservoir.','Cedar Plant depends on water from Green Reservoir.'),'ambiguous'),
    (('Aster Holdings owns Boreal Components.','Boreal Components operates Cedar Plant.','Cedar Plant depends on water from Echo Reservoir.','Boreal Components does not operate Cedar Plant.'),'insufficient'),
    (('Aster Holdings owned Boreal Components.','Boreal Components operates Cedar Plant.','Cedar Plant depends on water from Echo Reservoir.'),'insufficient'),
    (('Aster Holdings and Boreal Components attended a meeting.','Boreal Components operates Cedar Plant.','Cedar Plant depends on water from Echo Reservoir.'),'insufficient'),
    (('Aster Holdings owns Boreal Components.','Boreal Components operates Cedar Plant.','Cedar Plant depends on water from Echo Reservoir.','Aster Holdings owns Blue Company.'),'ambiguous'),
])
def test_fail_closed(texts,status):
    idx=collection(*texts)
    result=query(idx)
    assert result['reasoning']['status']==status
    assert 'answer' not in result['reasoning']
    assert result['answer'] is None

def test_no_llm_override_when_contested():
    idx=collection('Aster Holdings owns Boreal Components.',
                   'Boreal Components operates Cedar Plant.',
                   'Cedar Plant depends on water from Echo Reservoir.',
                   'Aster Holdings does not own Boreal Components.')
    class NoCall:
        def complete(self,*args): pytest.fail('provider must not override contradicted path')
    r=query(idx,client=NoCall())
    assert r['answer']['abstain'] and r['status']=='abstained'
    assert any(e['contested'] for e in r['edges'])

def test_unsupported_and_no_invented_verbs():
    idx=collection('Northwind Group owns Alpine Systems.',
                   'Northwind Group and Alpine Systems met Cedar Plant.')
    assert trace_plan('What was Northwind Group revenue in 2025?',idx)['status']=='unsupported'
    r=local_extract({'id':'x','text':'The New Company might own Other Company. Sales are strong. OWNS DEPENDS INTERRUPT.'})
    assert all(e['name'] not in ('OWNS','DEPENDS','INTERRUPT') for e in r['entities'])
    assert all(e['predicate']=='co_occurs_with' for e in r['relationships'])

def test_dense_score_fallback_and_active(monkeypatch):
    idx=collection('Cedar Plant manufactures battery packs.','A completely separate text about a meadow.')
    monkeypatch.setattr('src.document_retrieval.dense_scores',lambda q,i:([.68,.02],'MiniLM active'))
    r=document_search('electrochemical storage',idx)
    assert r['semantic_status']=='MiniLM active'
    assert r['evidence'] and r['evidence'][0]['source']=='part-0.txt'
    assert any('MiniLM cosine' in s for s in r['evidence'][0]['reasons'])
    assert r['reasoning']['status']=='unsupported'
    monkeypatch.setattr('src.document_retrieval.dense_scores',lambda q,i:(None,'MiniLM unavailable; lexical and graph fallback'))
    r=document_search('Cedar Plant',idx)
    assert r['semantic_status'].startswith('MiniLM unavailable')
    assert r['evidence']
