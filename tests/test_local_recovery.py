import base64
import json
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from src.document_api import SESSIONS, LOCK, drop_expired
from src.document_answers import verified_answer
import api

@pytest.fixture
def client(monkeypatch):
    # Reject every unexpected external call.
    import httpx
    original = httpx.Client.send
    def local_only(self, request, *args, **kwargs):
        if request.url.host != 'testserver':
            pytest.fail('unexpected provider call')
        return original(self, request, *args, **kwargs)
    monkeypatch.setattr(httpx.Client,'send',local_only)
    with TestClient(api.app) as c:
        yield c

def auth(data):
    return {'X-Document-Session':data['session']}

def test_pages_and_reports(client):
    for route, title in [('/explore','Public Graph'),('/documents','Document Intelligence'),('/benchmarks','Benchmark Lab'),('/samples','Sample reports')]:
        resp = client.get(route)
        assert resp.status_code==200 and title in resp.text
        assert 'github.com/NikshayGoyal/GraphRAG-Engine' not in resp.text
    assert 'Semantic-first web retrieval upgrade' in client.get('/benchmarks').text
    assert 'Multi-hop retrieval and answerability audit' in client.get('/benchmarks').text
    assert client.get('/demo?format=json&q=xyzzyquux').json()['results'][1]['evidence']==[]

def test_samples_index_search_and_isolation(client):
    data=client.post('/documents/index',json={'sample':True}).json()
    assert data['stats']['documents']==3
    links={(e['source'],e['predicate'],e['target']) for e in data['graph']['edges']}
    assert ('ASTER HOLDINGS','owns','BOREAL COMPONENTS') in links
    assert ('BOREAL COMPONENTS','operates','CEDAR PLANT') in links
    assert ('CEDAR PLANT','depends_on_water_from','ECHO RESERVOIR') in links
    result=client.post('/documents/search',headers=auth(data),json={'question':'Which reservoir supports the plant operated by the company owned by Aster Holdings?','top_k':5}).json()
    assert len(result['result']['evidence'])==3 and result['result']['answer'] is None
    passage=result['result']['evidence'][0]
    assert client.get('/documents/passage/'+passage['id'],headers=auth(data)).json()['text']==passage['text']
    assert client.post('/documents/search',json={'question':'Aster Holdings'}).status_code==404
    files=[{'name':'private.txt','data':base64.b64encode(b'Quasar Labs operates Vector Facility.').decode()}]
    other=client.post('/documents/index',json={'files':files}).json()
    assert other['session']!=data['session']
    assert client.get('/documents/passage/'+passage['id'],headers=auth(other)).status_code==404
    assert client.delete('/documents/session',headers=auth(data)).status_code==200
    assert client.post('/documents/search',headers=auth(data),json={'question':'Aster'}).status_code==404
    assert client.post('/documents/search',headers=auth(other),json={'question':'Quasar'}).status_code==200
    with LOCK:
        for key,(_,idx) in list(SESSIONS.items()):
            SESSIONS[key]=(time.monotonic()-1,idx)
        drop_expired()
    assert client.post('/documents/search',headers=auth(other),json={'question':'Quasar'}).status_code==404

def test_bad_upload_and_limits(client):
    for body in ({'sample':True,'files':[]},{'files':[{'name':'../x.txt','data':'YQ=='}]},
                 {'files':[{'name':'bad.pdf','data':'YQ=='}]}, {'files':[{'name':'bad.txt','data':'!!!'}]},
                 {'files':[{'name':'a.txt','data':'YQ=='}]*2}):
        assert client.post('/documents/index',json=body).status_code==422
    assert client.post('/documents/index',content='a').status_code==415
    assert client.post('/documents/index',content='x'*(9*1024**2),headers={'Content-Type':'application/json'}).status_code==413
    assert not SESSIONS

def test_public_match_and_explicit_missing_routes(client):
    with patch('src.public_api.semantic.public_encoder',return_value=object()), patch('src.public_api.semantic.similarities',return_value=[.1,.8]):
        resp=client.post('/public/match',json={'question':'RAG','candidates':['clothing','retrieval augmented generation']})
        assert resp.json()['scores']==[.1,.8]
    assert client.post('/public/match',json={'question':'','candidates':['test']}).status_code==422
    assert client.post('/public/news',json={'topic':'event','window_days':7}).status_code==503
    assert client.get('/public/sources/departments').status_code==503
    assert client.post('/public/web',json={'question':'test'}).status_code==422

@pytest.mark.parametrize('claim, check, expected', [
    ({'text':'Alpha owns Beta.','quotes':[{'id':'a','text':'Alpha owns Beta.'}]},{'supported':['C1'],'answers_question':True},False),
    ({'text':'Alpha owns Beta.','quotes':[{'id':'a','text':'Alpha owns Beta.'}]},{'supported':['C1'],'answers_question':False},True),
    ({'text':'Alpha owns Beta.','quotes':[{'id':'a','text':'Alpha owns Beta.'}]},{'supported':['C1','C1'],'answers_question':True},True),
    ({'text':'Alpha owns Beta.','quotes':[{'id':'a','text':'Fabricated sentence.'}]},{'supported':['C1'],'answers_question':True},True),
    ({'text':'Alpha owns 12 companies.','quotes':[{'id':'a','text':'Alpha owns Beta.'}]},{'supported':['C1'],'answers_question':True},True),
    ({'text':'Alpha owns Beta.','quotes':[{'id':'unknown','text':'Alpha owns Beta.'}]},{'supported':['C1'],'answers_question':True},True),
])
def test_answer_verification(claim,check,expected):
    class Client:
        def __init__(self): self.rows=[{'abstain':False,'claims':[claim]},check]
        def complete(self,_): return self.rows.pop(0)
    assert verified_answer('Who owns Beta?',[{'id':'a','text':'Alpha owns Beta.'}],Client())['abstain'] is expected

def test_pdf_docx_markdown_upload(client):
    import io
    from docx import Document
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    doc = Document()
    doc.add_paragraph('Orbit Labs operates Delta Facility.')
    b = io.BytesIO(); doc.save(b)
    writer = PdfWriter()
    page = writer.add_blank_page(width=612,height=792)
    font = DictionaryObject({NameObject('/Type'):NameObject('/Font'),
                             NameObject('/Subtype'):NameObject('/Type1'),
                             NameObject('/BaseFont'):NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'):DictionaryObject({NameObject('/F1'):font})})
    content=DecodedStreamObject()
    content.set_data(b'BT /F1 12 Tf 72 720 Td (Delta Facility depends on Lake North.) Tj ET')
    page[NameObject('/Contents')]=writer._add_object(content)
    pdf=io.BytesIO();writer.write(pdf)
    files=[('report.docx',b.getvalue()),('water.pdf',pdf.getvalue()),('overview.md',b'# Orbit Labs\nOrbit Labs reports production volume.')]
    response=client.post('/documents/index',json={'files':[{'name':name,'data':base64.b64encode(raw).decode()} for name,raw in files]})
    assert response.status_code==200,response.text
    data=response.json()
    result=client.post('/documents/search',headers=auth(data),json={'question':'Delta Facility Lake North','top_k':5}).json()['result']
    assert any(e['source']=='water.pdf' and e['page']==1 and 'Lake North' in e['text'] for e in result['evidence'])
    assert any(e['source']=='report.docx' and 'Orbit Labs' in e['text'] for e in result['evidence'])
