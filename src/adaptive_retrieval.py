"""Bounded query-conditioned evidence graph. Mention links are not factual triples.

Use a separate passage graph for discovery; do not change the local typed
relationship extractor or its deterministic answer safety policy.
"""
from collections import Counter
import math
import re
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from . import semantic
from sklearn.feature_extraction.text import TfidfVectorizer

VERSION = "document-adaptive-evidence-v1"
# Common name/heading fragments that should never drive bridge expansion.
STOP = set(ENGLISH_STOP_WORDS) | {"also","however","during","first","second","third","last","united","new",
    "history","overview","introduction","conclusion","references","chapter","section","figure","table","page",
    "university","city","district","county","country","state","group","company","film","book","school","team"}
TOKEN = re.compile(r"[\w]+", re.UNICODE)
NAME = re.compile(r"\b(?:[A-Z][\w'-]*)(?:\s+(?:(?:of|the|and|de|van|von|in)\s+)?[A-Z][\w'-]*){0,5}\b")
# Clause fragments are retrieval-only probes, not answered subquestions.
CLAUSE = re.compile(r"\b(?:whose|which|who|where|when|that|of the|in which|by the|from the|with the|and the)\b", re.I)

def norm(text):
    return " ".join(TOKEN.findall(text.casefold()))

def terms(text):
    return {t for t in TOKEN.findall(text.casefold()) if len(t)>2 and t not in STOP and not t.isdigit()}

def names(text):
    """Bounded capitalization/name heuristic; deliberately not an NER model."""
    result=set()
    for match in NAME.finditer(text):
        phrase=norm(match.group())
        ws=phrase.split()
        while ws and ws[0] in STOP: ws.pop(0)
        if not ws or len(ws)>6: continue
        phrase=" ".join(ws)
        if terms(phrase): result.add(phrase)
        # Surnames and single-token name aliases are only weak links; no entity merging.
        if len(ws)>1 and len(ws[-1])>=4 and ws[-1] not in STOP:
            result.add(ws[-1])
    return result

def heading(text):
    # Only a short first line separated from prose is considered a heading.
    first,sep,_=text.partition("\n\n")
    if sep and 1<=len(first.split())<=12 and len(first)<=110 and not first.endswith((".", "?", "!")):
        # Ignore bracketed disambiguation only for matching; keep source text.
        return norm(re.sub(r"\([^)]*\)\s*$","",first))
    return ""

def probes(question):
    """Full question plus up to three distinct clause-focused retrieval probes."""
    parts=[p.strip(" ?,.") for p in CLAUSE.split(question) if len(terms(p))>=2]
    full=question.strip()
    out=[full]
    for part in parts:
        if norm(part)!=norm(full) and norm(part) not in {norm(x) for x in out}:
            out.append(part)
        if len(out)>=4: break
    return out

def contains(haystack,needle):
    return bool(needle and (" "+needle+" ") in (" "+haystack+" "))

def build_links(chunks):
    """Sparse mention graph over passages. Do not label edges as relations."""
    texts=[c["text"] for c in chunks]
    normalized=[norm(t) for t in texts]
    mentions=[names(t) for t in texts]
    titles=[heading(t) for t in texts]
    # Include heading mentions for all passages, case-insensitively, to resolve
    # a lower-case reference to a known heading. Very short headings are ignored.
    title_set={t for t in titles if len(t)>=4 and terms(t)}
    for i,txt in enumerate(normalized):
        mentions[i].update(t for t in title_set if contains(txt,t))
    frequencies=Counter(e for m in mentions for e in m)
    n=len(texts); adj=[{} for _ in texts]
    for i in range(n):
        for j in range(i+1,n):
            if (chunks[i]["document_id"]==chunks[j]["document_id"] and chunks[i]["page"]==chunks[j]["page"]
                and max(chunks[i]["start_char"],chunks[j]["start_char"])<min(chunks[i]["end_char"],chunks[j]["end_char"])):
                # Adjacent overlapping chunks may assist context, but should not
                # crowd out evidence from a different page.
                continue
            candidates=[]
            for title,target in ((titles[i],j),(titles[j],i)):
                if title and title in title_set and contains(normalized[target],title):
                    freq=frequencies[title]
                    if freq<=max(3,n//2): candidates.append((1.0 if len(title.split())>1 else .80,title,"heading mention"))
            for e in mentions[i]&mentions[j]:
                f=frequencies[e]
                if f>max(3,n//3): continue
                weight=(.78 if len(e.split())>1 else .42) * (1/math.sqrt(max(1,f-1)))
                candidates.append((weight,e,"shared named mention"))
            if candidates:
                weight,entity,kind=max(candidates,key=lambda x:(x[0],len(x[1]),x[1]))
                adj[i][j]=(weight,entity,kind)
                adj[j][i]=(weight,entity,kind)
    # Bound graph degree deterministically.
    return [dict(sorted(a.items(),key=lambda x:(-x[1][0],x[0]))[:8]) for a in adj]

def unit(values):
    arr=np.asarray(values,dtype=float)
    if not len(arr): return arr
    lo,hi=float(arr.min()),float(arr.max())
    return (arr-lo)/(hi-lo) if hi-lo>1e-9 else np.zeros_like(arr)

def lexical_index(texts):
    """Fit once per immutable document workspace; empty vocabulary is legitimate."""
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    try:
        return vectorizer, vectorizer.fit_transform(texts)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
        return None, None


def features(question,index,passage_vectors,planned=None):
    chunks=index["chunks"]; texts=[c["text"] for c in chunks]
    if "_adaptive_links" not in index: index["_adaptive_links"]=build_links(chunks)
    links=index["_adaptive_links"]
    qs=probes(question)
    if planned:
        # Prefer validated model proposals, preserving the original question.
        combined=[question.strip(),*planned,*qs[1:]]
        qs=list(dict.fromkeys(combined))[:4]
    key = tuple(texts)
    if index.get("_adaptive_texts") != key:
        index["_adaptive_tfidf"] = lexical_index(texts)
        index["_adaptive_texts"] = key
    vectorizer, matrix = index["_adaptive_tfidf"]
    lex = ((matrix @ vectorizer.transform(qs).T).toarray().T
           if matrix is not None else np.zeros((len(qs), len(texts))))
    sem=None; status="Model busy; adaptive lexical fallback"
    if semantic.LOCK.acquire(False):
        try:
            vectors,offsets=passage_vectors(index)
            qv=semantic.encode_vectors(semantic.public_encoder(),qs)
            sem=np.array([[float(np.max(vectors[a:b]@q)) if b>a else 0.0 for a,b in offsets] for q in qv])
            if not np.all(np.isfinite(sem)): raise ValueError("Invalid score")
            status="MiniLM active · clause probes"
        except Exception:
            sem=None; status="MiniLM unavailable; adaptive lexical fallback"
        finally:
            semantic.LOCK.release()
    return {"tfidf":(vectorizer, matrix),"lex":lex,"sem":sem,"status":status,"links":links,"probes":qs,"chunks":chunks}

# Named candidate policies are frozen before development selection. No gold
# labels, corpus IDs, or answer strings enter any ranking function.
POLICIES={
    "balanced":(.35,.15,.28,.12),
    "bridge":(.30,.20,.55,.13),
    "semantic":(.65,.20,.32,.12),
    "lexical":(.15,.10,.42,.08),
}
SELECTED="semantic" # frozen development winner

def rank(data,policy=SELECTED,top_k=5,max_chars=12000,required=()):
    dense_w,clause_w,bridge_w,novelty_w=POLICIES[policy]
    chunks=data["chunks"]; n=len(chunks)
    if not n: return [],[],[]
    lex=data["lex"]; sem=data["sem"]
    q=unit(lex[0])
    if sem is not None:
        # Blend normalized query-relative ranks and raw semantic signal
        # to avoid assigning high confidence to unrelated passages.
        q=(1-dense_w)*q+dense_w*unit(sem[0])
    if len(lex)>1:
        probe=np.vstack([unit(x) for x in lex[1:]])
        if sem is not None:
            probe=(1-dense_w)*probe+dense_w*np.vstack([unit(x) for x in sem[1:]])
        base=(1-clause_w)*q+clause_w*probe.max(axis=0)
    else:
        probe=np.empty((0,n)); base=q
    # Personalized two-step propagation from the top question anchors; a
    # secondary passage can be promoted even with low direct query similarity.
    links=data["links"]; strength=np.zeros(n); incoming={}
    roots=sorted(range(n),key=lambda i:(-q[i],i))[:3]
    for root in roots:
        if q[root]<=0: continue
        frontier=[(root,float(q[root]),{root})]
        for depth in range(2):
            next_frontier=[]
            for src,signal,seen in frontier:
                for dst,(w,entity,kind) in links[src].items():
                    if dst in seen: continue
                    value=signal*w*(.88 if depth==0 else .65)
                    if value>strength[dst]:
                        strength[dst]=value; incoming[dst]=(src,entity,kind)
                    if value>=.13:
                        next_frontier.append((dst,value,seen|{dst}))
            frontier=sorted(next_frontier,key=lambda x:(-x[1],x[0]))[:16]
    initial=base+bridge_w*strength
    covered=np.zeros(len(probe))
    selected=[]; reasons=[]; bridges=[]; used=0
    required=list(dict.fromkeys(required))
    for position in range(top_k):
        scored=[]
        for i,c in enumerate(chunks):
            if i in selected or used+len(c["text"])>max_chars: continue
            if sem is not None and lex[0,i]<=0 and max(sem[:,i])<.29 and strength[i]<=0: continue
            if sem is None and lex[:,i].max()<=0 and strength[i]<=0: continue
            improvement=float(np.maximum(probe[:,i]-covered,0).max()) if len(probe) else 0.0
            # Strong mention link from a selected passage supports a bridge;
            # duplicate chunks from same page are penalized, not banned.
            candidates=[(links[j][i],j) for j in selected if i in links[j]]
            best=max(candidates,key=lambda x:(x[0][0],-x[1])) if candidates else None
            link_bonus=best[0][0]*bridge_w*.40 if best else 0.0
            duplicate=any(chunks[j]["document_id"]==c["document_id"] and chunks[j]["page"]==c["page"] and
                          max(chunks[j]["start_char"],c["start_char"])<min(chunks[j]["end_char"],c["end_char"]) for j in selected)
            score=float(initial[i]+novelty_w*improvement+link_bonus-.18*duplicate)
            scored.append((score,i,best,improvement))
        forced=required[position] if position<len(required) else None
        if forced is not None:
            i=next((i for i,c in enumerate(chunks) if c["id"]==forced),None)
            if i is None or i in selected or used+len(chunks[i]["text"])>max_chars: break
            choice=next((s for s in scored if s[1]==i),(float(initial[i]),i,None,0.0))
        elif scored:
            choice=max(scored,key=lambda x:(x[0],-x[1]))
        else: break
        score,i,best,improvement=choice
        c=chunks[i]; selected.append(i); used+=len(c["text"])
        parts=[f"Lexical {lex[0,i]:.3f}"]
        if sem is not None: parts.append(f"MiniLM cosine {sem[0,i]:.3f}")
        if strength[i]>0: parts.append(f"Mention propagation {strength[i]:.3f}")
        if improvement>0: parts.append("Additional clause coverage")
        if forced is not None: parts.append("Required source for explicit relationship path")
        if best:
            (w,entity,kind),j=best
            bridges.append({"from_chunk":chunks[j]["id"],"to_chunk":c["id"],"mention":entity,"kind":kind,"weight":w,
                            "note":"Retrieval hint only; not a factual relation."})
            parts.append(f"Bridge via {entity}")
        if len(probe): covered=np.maximum(covered,probe[:,i])
        reasons.append({**c,"score":round(score,6),"reasons":parts})
    return reasons,bridges,selected
