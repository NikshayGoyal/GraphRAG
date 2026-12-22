"""Evidence-conditioned multi-round retrieval. Mention links are discovery hints, never facts."""
import numpy as np
from . import adaptive_retrieval as a

VERSION="document-iterative-bridge-v1"
# base relevance, frontier score, newly covered clause score, duplicate-title penalty
POLICIES={
    "balanced":(.85,.65,.22,.15),
    "bridge":(.65,1.10,.25,.20),
    "diverse":(.85,.85,.35,.35),
}
SELECTED="diverse"  # frozen on 30 development question IDs
MAX_ROUNDS=10
MAX_PROBES_PER_ROUND=4

def rank(data,question,policy=SELECTED,top_k=5,max_chars=12000,required=()):
    chunks=data["chunks"]
    n=len(chunks)
    if not n: return [],[],[],[]
    relevance,frontier_w,coverage_w,duplicate_w=POLICIES[policy]
    lex=np.asarray(data["lex"])
    sem=data["sem"]
    qs=data["probes"]
    qnorm=a.norm(question)
    blend=np.stack([a.unit(row) for row in lex])
    if sem is not None:
        blend=.35*blend+.65*np.stack([a.unit(row) for row in sem])
    full=blend[0]
    clauses=blend[1:] if len(blend)>1 else blend
    base=.78*full+.22*clauses.max(axis=0)
    links=data["links"]
    titles=[a.heading(c["text"]) for c in chunks]
    # Prefer an exact source heading in the question over general semantic overlap.
    base=base+np.array([.20 if t and a.contains(qnorm,t) else 0.0 for t in titles])
    # Reuse corpus TF-IDF across the round-specific bridge probes.
    vectorizer, matrix = data.get("tfidf") or a.lexical_index([c["text"] for c in chunks])
    selected=[]; evidence=[]; bridges=[]; rounds=[]; used=0
    covered=np.zeros(len(clauses)); required=list(dict.fromkeys(required))
    # A phrase can be retried under a different unresolved clause, but probes
    # and candidate edges are always bounded and drawn from retrieved text.
    cache={}
    for pos in range(min(top_k,MAX_ROUNDS)):
        remaining=[i for i,c in enumerate(chunks) if i not in selected and used+len(c["text"])<=max_chars]
        if not remaining: break
        clause_ix=int(np.argmin(covered))
        clause=qs[clause_ix+1] if len(qs)>1 else qs[0]
        # Build the next frontier only from passages already selected. Prefer
        # new mentions rather than repeatedly querying an entity in the original query.
        frontier={}
        for j in selected:
            for i,(w,entity,kind) in links[j].items():
                if i not in remaining: continue
                novelty=0.72 if a.contains(qnorm,entity) else 1.0
                strength=w*novelty
                old=frontier.get(entity)
                if old is None or strength>old[0]:
                    frontier[entity]=(strength,j,kind)
        entities=sorted(frontier,key=lambda e:(-frontier[e][0],-len(e.split()),e))[:MAX_PROBES_PER_ROUND]
        fresh = list(dict.fromkeys(f"{e} {clause}"[:350] for e in entities
                                   if f"{e} {clause}"[:350] not in cache))
        if fresh:
            matches = ((matrix @ vectorizer.transform(fresh).T).toarray().T
                       if matrix is not None else np.zeros((len(fresh), n)))
            cache.update((q, a.unit(row)) for q, row in zip(fresh, matches))
        dynamic=np.zeros(n); via={}
        probes=[]
        for entity in entities:
            probe=f"{entity} {clause}"[:350]
            probes.append({"mention":entity,"query":probe,"from_chunk":chunks[frontier[entity][1]]["id"]})
            scores=cache[probe]
            # Only an actual source mention may contribute a graph bonus.
            # Other lexical matches do not become inferred edges.
            for j in selected:
                for i,(w,e,kind) in links[j].items():
                    if e!=entity or i not in remaining: continue
                    novelty=.72 if a.contains(qnorm,e) else 1.0
                    signal=w*novelty*(.55+.45*scores[i])
                    if signal>dynamic[i]:
                        dynamic[i]=signal;via[i]=(j,w,e,kind)
        candidates=[]
        for i in remaining:
            if dynamic[i]<=0 and lex[:,i].max()<=0 and (sem is None or sem[:,i].max()<.29):
                continue
            gain=float(np.maximum(clauses[:,i]-covered,0).max())
            # Penalize repeated equivalent headings and same-page overlap,
            # rather than flooding the evidence budget with near duplicates.
            dup=any((titles[i] and titles[i]==titles[j]) or
                    (chunks[i]["document_id"]==chunks[j]["document_id"] and
                     chunks[i]["page"] is not None and chunks[i]["page"]==chunks[j]["page"]) for j in selected)
            score=float(relevance*base[i]+frontier_w*dynamic[i]+coverage_w*gain-duplicate_w*dup)
            candidates.append((score,i,gain))
        forced=required[pos] if pos<len(required) else None
        if forced is not None:
            i=next((i for i in remaining if chunks[i]["id"]==forced),None)
            if i is None: break
            score,i,gain=next((r for r in candidates if r[1]==i),(float(base[i]),i,0.0))
        elif candidates:
            score,i,gain=max(candidates,key=lambda r:(r[0],-r[1]))
        else: break
        c=chunks[i]
        reasons=[f"Original query / clause relevance {base[i]:.3f}"]
        if sem is not None: reasons.append(f"MiniLM cosine {sem[0,i]:.3f}")
        if gain>0: reasons.append("New clause coverage")
        if forced is not None: reasons.append("Required source for explicit relationship path")
        if i in via:
            j,w,entity,kind=via[i]
            bridges.append({"from_chunk":chunks[j]["id"],"to_chunk":c["id"],"mention":entity,
                            "kind":kind,"weight":w,"note":"Evidence-conditioned retrieval hint only; not a factual relation."})
            reasons.append(f"Expanded frontier via {entity}")
        rounds.append({"round":pos+1,"selected_chunk":c["id"],"probes":probes,
                       "bridge":via[i][2] if i in via else None})
        evidence.append({**c,"score":round(score,6),"reasons":reasons})
        selected.append(i);used+=len(c["text"]);covered=np.maximum(covered,clauses[:,i])
    return evidence,bridges,selected,rounds
