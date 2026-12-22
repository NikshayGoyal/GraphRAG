"""Workspace-specific hybrid retrieval, without changing recorded benchmarks."""
import time
from .search import run_search, lexical_scores, words
from .document_graph import trace_plan
from .extraction import ProviderError

DOCUMENT_MODES=('Span-verified graph','Iterative graph','Adaptive graph','Semantic + graph','Graph + text','TF-IDF baseline','Community + text')
MAX_CONTEXT=12000
VERSION='document-hybrid-path-v1'

def passage_vectors(index):
    """Cache local, bounded 42-word windows inside the expiring workspace."""
    from . import semantic
    import numpy as np
    if '_dense_cache' not in index:
        windows, offsets=[],[]
        for chunk in index['chunks']:
            tokens=chunk['text'].split()
            start=len(windows)
            for i in range(0,max(1,len(tokens)),34):
                window=' '.join(tokens[i:i+42])
                if window: windows.append(window)
                if i+42>=len(tokens): break
            offsets.append((start,len(windows)))
        encoder=semantic.public_encoder()
        if not windows: return [], []
        vectors=np.vstack([semantic.encode_vectors(encoder,windows[i:i+16]) for i in range(0,len(windows),16)])
        index['_dense_cache']=(vectors,offsets)
    return index['_dense_cache']

def dense_scores(question,index):
    from . import semantic
    import numpy as np
    if not semantic.LOCK.acquire(False):
        return None,'Model busy; lexical and graph fallback'
    try:
        vectors,offsets=passage_vectors(index)
        if not len(vectors): return [],'MiniLM active'
        q=semantic.encode_vectors(semantic.public_encoder(),[question])[0]
        similarities=vectors @ q
        result=[float(np.max(similarities[a:b])) if b>a else 0.0 for a,b in offsets]
        if not np.all(np.isfinite(result)): return None,'Invalid model scores; lexical and graph fallback'
        return result,'MiniLM active'
    except Exception:
        return None,'MiniLM unavailable; lexical and graph fallback'
    finally:
        semantic.LOCK.release()

def fuse(question,index,top_k,mode):
    chunks=index['chunks']; graph=index['graph']
    lexical=lexical_scores(question,[c['text'] for c in chunks])
    dense,semantic_status=(dense_scores(question,index) if mode=='Semantic + graph' else (None,'Not requested'))
    ids=[c['id'] for c in chunks]
    reasons={cid:[] for cid in ids}
    score={cid:float(x) for cid,x in zip(ids,lexical)}
    for cid,x in zip(ids,lexical):
        if x>0: reasons[cid].append(f'Lexical {x:.3f}')
    if dense is not None:
        for cid,x in zip(ids,dense):
            # Weak semantic matches must not create graph seeds or results.
            if x>=.35:
                score[cid]+=.65*x
                reasons[cid].append(f'MiniLM cosine {x:.3f}')
    # Seed on literal complete entity mention, not an arbitrary matching verb.
    normalized=' '.join(question.upper().split())
    import re
    seeds=[name for name in graph if re.search(r'(?<!\w)'+re.escape(name)+r'(?!\w)',normalized)]
    if not seeds:
        # A bounded seed from actual ranked passages, not a clique of graph nodes.
        candidates=[cid for cid in sorted(ids,key=lambda c:(-score[c],c))[:2] if score[cid]>0]
        for name,attrs in graph.nodes(data=True):
            if set(attrs['chunk_ids']) & set(candidates):
                seeds.append(name)
                if len(seeds)>=6: break
    queue=[(name,0) for name in sorted(seeds)[:6]]
    seen={x[0] for x in queue}
    bonus={cid:0.0 for cid in ids}
    while queue:
        name,depth=queue.pop(0)
        for cid in graph.nodes[name]['chunk_ids']:
            if cid in score: bonus[cid]=max(bonus[cid],.25/(depth+1))
        if depth>=3: continue
        edges=list(graph.out_edges(name,keys=True,data=True))+list(graph.in_edges(name,keys=True,data=True))
        edges.sort(key=lambda e:(e[2]=='co_occurs_with',-len(words(question)&words(e[2].replace('_',' '))),e[0],e[1],e[2]))
        for a,b,p,attrs in edges[:8]:
            # Co-mentions can be displayed as hints but cannot propagate facts
            # or fuel bridge traversal.
            if p=='co_occurs_with' or (a,p,b) in index.get('denied',set()): continue
            for cid in attrs['chunk_ids']:
                if cid in score: bonus[cid]=max(bonus[cid],.32/(depth+1))
            neighbor=b if a==name else a
            if neighbor not in seen and len(seen)<40:
                seen.add(neighbor);queue.append((neighbor,depth+1))
    for cid,x in bonus.items():
        if x>0:
            score[cid]+=x;reasons[cid].append(f'Bounded graph boost {x:.3f}')
    byid={c['id']:c for c in chunks}
    trace=trace_plan(question,index)
    required=list(dict.fromkeys(step['chunk_id'] for step in trace.get('steps',[])))
    if required and (len(required)>top_k or sum(len(byid[c]['text']) for c in required)>MAX_CONTEXT):
        trace={'status':'budget_limited','note':'The complete path requires more evidence than the selected passage budget.'}
        required=[]
    evidence=[];used=0
    # A complete path must retain each actual source under the same k/context budget.
    ranking=required+[cid for cid in sorted(ids,key=lambda c:(-score[c],c)) if cid not in required]
    for cid in ranking:
        chunk=byid[cid]
        if (score[cid]<=0 and cid not in required) or used+len(chunk['text'])>MAX_CONTEXT:continue
        if cid in required: reasons[cid].append('Required source for explicit relationship path')
        evidence.append({**chunk,'score':round(score[cid],6),'reasons':reasons[cid]})
        used+=len(chunk['text'])
        if len(evidence)==top_k:break
    found={x['id'] for x in evidence}
    if required and not set(required)<=found:
        trace={'status':'budget_limited','note':'The complete path was not retained in the evidence budget.'}
    # Return all cited typed edges before sentence-level co-mentions; graph UI
    # can display the separate focused path, without hiding source context.
    graph_edges=[]
    for a,b,p,attrs in graph.edges(keys=True,data=True):
        citations=[cid for cid in attrs['chunk_ids'] if cid in found]
        if citations:
            graph_edges.append({'source':a,'target':b,'predicate':p,'chunk_ids':citations,
                                'contested':(a,p,b) in index.get('denied',set())})
    graph_edges.sort(key=lambda e:(e['predicate']=='co_occurs_with',e['source'],e['target'],e['predicate']))
    return {'evidence':evidence,'edges':graph_edges,'communities':[],'context_chars':used,
            'retrieval_version':VERSION,'semantic_status':semantic_status,'reasoning':trace}

def adaptive_fuse(question,index,top_k,policy=None,prepared=None,planned=None,*,iterative=False):
    from . import adaptive_retrieval as adaptive
    data=prepared if prepared is not None else adaptive.features(question,index,passage_vectors,planned)
    trace=trace_plan(question,index)
    required=list(dict.fromkeys(s['chunk_id'] for s in trace.get('steps',[])))
    byid={c['id']:c for c in index['chunks']}
    if required and (len(required)>top_k or sum(len(byid[c]['text']) for c in required)>MAX_CONTEXT):
        trace={'status':'budget_limited','note':'The complete path requires more evidence than the selected passage budget.'}
        required=[]
    if iterative:
        from . import iterative_retrieval as engine
        selected_policy=policy or engine.SELECTED
        evidence,bridges,_,rounds=engine.rank(data,question,selected_policy,top_k,MAX_CONTEXT,required)
    else:
        engine=adaptive
        selected_policy=policy or adaptive.SELECTED
        evidence,bridges,_=adaptive.rank(data,selected_policy,top_k,MAX_CONTEXT,required)
        rounds=None
    found={e['id'] for e in evidence}
    if required and not set(required)<=found:
        trace={'status':'budget_limited','note':'The complete path was not retained in the evidence budget.'}
    edges=[]
    for a,b,p,attrs in index['graph'].edges(keys=True,data=True):
        ids=[cid for cid in attrs['chunk_ids'] if cid in found]
        if ids:
            edges.append({'source':a,'target':b,'predicate':p,'chunk_ids':ids,
                          'contested':(a,p,b) in index.get('denied',set())})
    edges.sort(key=lambda e:(e['predicate']=='co_occurs_with',e['source'],e['target'],e['predicate']))
    return {'evidence':evidence,'edges':edges,'communities':[],'context_chars':sum(len(e['text']) for e in evidence),
            'retrieval_version':engine.VERSION,'semantic_status':data['status'],'reasoning':trace,
            'retrieval_probes':data['probes'],'retrieval_bridges':bridges,
            'retrieval_policy':selected_policy,**({'retrieval_rounds':rounds} if iterative else {})}

def document_search(question,index,mode='Semantic + graph',client=None,top_k=5):
    if mode not in DOCUMENT_MODES or not 1<=top_k<=20: raise ValueError('Invalid retrieval settings')
    start=time.perf_counter()
    result={'query':question,'mode':mode,'index_id':index['index_id'],'top_k':top_k,'max_chars':MAX_CONTEXT,
            'generation':'live' if client else 'retrieval_only','status':'retrieved','answer':None,'provider_events':[]}
    event_start=len(getattr(client,'events',[])) if client else 0
    if mode in ('TF-IDF baseline','Community + text'):
        result.update(run_search(question,index,mode,top_k=top_k))
        result['generation']='live' if client else 'retrieval_only'
    elif mode in ('Adaptive graph','Iterative graph','Span-verified graph'):
        planned=None
        attempted=bool(client and trace_plan(question,index).get('status')=='unsupported')
        if attempted:
            from .document_answers import plan_queries
            planned=plan_queries(question,client)
        result.update(adaptive_fuse(question,index,top_k,planned=planned,iterative=mode in ('Iterative graph','Span-verified graph')))
        result['query_planner']='Gemini-assisted probes' if planned else ('Local clause probes · model plan unavailable' if attempted else 'Local clause probes')

    else:
        result.update(fuse(question,index,top_k,mode))
    result['retrieval_seconds']=time.perf_counter()-start
    if client:
        result['verification_diagnostics']={}
        trace=result.get('reasoning',{})
        if trace.get('status') in ('ambiguous','insufficient','budget_limited'):
            result['verification_diagnostics']={'stage':'local_path','code':trace['status']}
            result['answer']={'abstain':True,'claims':[],'reason':trace['note']}
            result['status']='abstained'
            result['seconds']=time.perf_counter()-start
            result['provider_events']=getattr(client,'events',[])[event_start:]
            return result
        try:
            from .document_answers import verified_answer
            if mode=='Span-verified graph':
                from .span_answers import verified_span_answer
                result['answer']=verified_span_answer(question,result['evidence'],client,result['verification_diagnostics'])
                # Application-only conservative gate. Preserve the evaluated
                # span generator unchanged for reproducible benchmark replay.
                from .question_anchor_guard import missing_anchors,VERSION as ANCHOR_VERSION
                if not result['answer']['abstain']:
                    missing=missing_anchors(question,result['answer']['claims'])
                    result['answer']['application_gate_version']=ANCHOR_VERSION
                    if missing:
                        result['verification_diagnostics']={'stage':'application_guard','code':'explicit_anchor_missing','missing_anchors':missing}
                        result['answer']={'abstain':True,'claims':[],'reason':'A named question reference was not established by the cited answer chain. Inspect evidence or rephrase the question.',
                                          'verification_version':result['answer']['verification_version'],'application_gate_version':ANCHOR_VERSION}

            elif mode=='Iterative graph':
                from .chain_answers import verified_chain_answer
                result['answer']=verified_chain_answer(question,result['evidence'],client,result['verification_diagnostics'])
            else:
                result['answer']=verified_answer(question,result['evidence'],client,result['verification_diagnostics'])
            result['status']='abstained' if result['answer']['abstain'] else 'answered'
        except (ProviderError,ValueError) as e:
            result.update(status='error',error_code=getattr(e,'code','invalid_citations'),error='Answer generation failed; evidence remains available.')
        result['provider_events']=getattr(client,'events',[])[event_start:]
    result['seconds']=time.perf_counter()-start
    return result
