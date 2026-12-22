"""Conservative local entity/relationship extraction and bounded symbolic query paths.

Only explicit, whole-sentence patterns may become factual links. Named
co-mentions are separate retrieval hints. This is not a general NER/IE model.
"""
import re
from .graph_builder import canonical
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

CAP_WORD = r"[A-Z][\w'-]*"
NAME = CAP_WORD + r"(?:[ \t]+" + CAP_WORD + r"){0,5}"
# Restricted lower-case noun phrases only for explicitly named products; no
# arbitrary sentence fragments, adverbs, negation or subordinate clauses.
PRODUCT = r"[a-z][a-z-]*(?: [a-z][a-z-]*){0,3}"
PATTERNS = [
    ('owns', 'owns|owned', False, False),
    ('owns', 'is owned by|was owned by', True, False),
    ('operates', 'operates|operated', False, False),
    ('operates', 'is operated by|was operated by', True, False),
    ('located_in', 'is located in|is based in', False, False),
    ('supplies', 'supplies', False, False),
    ('supplies', 'is supplied by', True, False),
    ('depends_on_water_from', 'depends on water from|draws water from|gets water from', False, False),
    ('depends_on', 'depends on|relies on', False, False),
    ('manufactures', 'manufactures|produces', False, True),
    ('founded', 'founded|established', False, False),
    ('founded', 'was founded by|was established by', True, False),
    ('acquired', 'acquired', False, False),
    ('born_in', 'was born in', False, False),
    ('capital_of', 'is the capital of', False, False),
    ('authored', 'wrote|authored', False, False),
    ('authored', 'was written by|was authored by', True, False),
]
# Past ownership/operation is not a current fact. Keep explicit tense as
# separate predicates instead of treating the two as interchangeable.
PATTERNS = [(p, r, rev, lower) for p,r,rev,lower in PATTERNS if r not in
            ('owns|owned','is owned by|was owned by','operates|operated','is operated by|was operated by')]
PATTERNS[:0] = [('owns','owns',False,False),('owns','is owned by',True,False),
                ('operates','operates',False,False),('operates','is operated by',True,False),
                ('formerly_owned','owned',False,False),('formerly_owned','was owned by',True,False),
                ('formerly_operated','operated',False,False),('formerly_operated','was operated by',True,False)]
COMPILED = [(p, re.compile(r"^(?:" + r"(?i:the)\s+)?" + r"(" + NAME + r")\s+(?i:" + r + r")\s+(?:(?i:the)\s+)?(" + NAME + (r"|" + PRODUCT if lower else "") + r")\s*[.!]?$"), rev, lower)
            for p,r,rev,lower in PATTERNS]
NEGATIVE = [
    ('owns', r'does not own|never owns|no longer owns',False),
    ('owns', r'is not owned by|is no longer owned by',True),
    ('operates',r'does not operate|never operates|no longer operates',False),
    ('operates',r'is not operated by|is no longer operated by',True),
    ('depends_on_water_from',r'does not depend on water from|no longer depends on water from',False),
    ('located_in',r'is not located in|is not based in',False),
    ('supplies',r'does not supply|no longer supplies',False),
    ('depends_on',r'does not depend on|no longer depends on|does not rely on|no longer relies on',False),
    ('supplies',r'is not supplied by|is no longer supplied by',True),
    ('depends_on_water_from',r'does not (?:draw water from|get water from)|no longer (?:draws water from|gets water from)',False),
    ('manufactures',r'does not (?:manufacture|produce)|no longer (?:manufactures|produces)',False),
    ('founded',r'did not (?:found|establish)',False),
    ('founded',r'was not (?:founded|established) by',True),
    ('born_in',r'was not born in',False),
    ('capital_of',r'is not the capital of|is no longer the capital of',False),
    ('authored',r'did not (?:write|author)',False),
    ('authored',r'was not (?:written|authored) by',True),
]
NEG_COMPILED = [(p,re.compile(r"^(?:(?i:the)\s+)?(" + NAME + r")\s+(?i:"+r+r")\s+(?:(?i:the)\s+)?("+NAME+(r"|"+PRODUCT if p=="manufactures" else "")+r")\s*[.!]?$"),rev) for p,r,rev in NEGATIVE]
TERM = re.compile(r"\b" + NAME + r"\b")
STOP = set(ENGLISH_STOP_WORDS) | {'report','reports','chapter','section','document','owns','owned',
    'operates','operated','depends','supplies','manufactures','interrupt','interrupts','production',
    'acquired','founded','located','based','written','wrote','produces','relies','water','none','unknown'}
# If a capitalized phrase contains a connector/verb (e.g. 'OWNS'), avoid
# inventing an entity from it. Named endpoints are checked as well.
def clean_name(name):
    words = name.casefold().split()
    return 1 < len(name) <= 80 and bool(words) and not any(w in STOP for w in words)

def sentences(text):
    # Keep exact source substrings (including punctuation); never reconstruct a quote.
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+",text) if s.strip()]

# Normalize only the negative grammar. Do not rewrite evidence or citations.
CONTRACTIONS = re.compile(r"\b(does|is|did|was)n['\u2019]t\b", re.I)


def local_extract(chunk, page_text=None):
    text = chunk['text']
    entities, relations, denied = {}, [], []
    def add(name):
        if not clean_name(name):
            return False
        entities.setdefault(canonical(name), {'name':name,'type':'source_term','description':name})
        return True
    pieces = sentences(text)
    if page_text is not None and pieces:
        # A window edge is not a sentence delimiter. Keep complete sentences
        # in the overlap, never promote a clipped suffix/prefix to a fact.
        start, end = chunk["start_char"], chunk["end_char"]
        if start and not re.search(r"(?:[.!?]|\n)\s*$", page_text[:start]):
            pieces = pieces[1:]
        if (end < len(page_text) and not text.endswith((".", "!", "?"))
                and not re.match(r"[ \t\r]*\n", page_text[end:])):
            pieces = pieces[:-1]
    for sentence in pieces:
        negative_text = CONTRACTIONS.sub(r"\1 not", sentence)
        for p,regex,reverse in NEG_COMPILED:
            match = regex.fullmatch(negative_text)
            if match:
                a,b=match.groups()
                if reverse: a,b=b,a
                if clean_name(a) and clean_name(b):
                    denied.append((canonical(a),p,canonical(b)))
                break
        typed = False
        for p,regex,reverse,lower in COMPILED:
            match=regex.fullmatch(sentence)
            if not match: continue
            a,b=match.groups()
            if reverse: a,b=b,a
            # Avoid questionable lower-case product spans, e.g. 'packs abroad'.
            if canonical(a)==canonical(b) or not clean_name(a) or not clean_name(b):
                break
            if lower and b.islower() and any(w in {'abroad','today','currently','annually','not','never','allegedly','possibly','may','might','could','only'} for w in b.split()):
                break
            add(a);add(b)
            relations.append({'source':a,'target':b,'predicate':p,'description':sentence,'weight':1})
            typed=True
            break
        if typed:
            continue
        # Preserve meaningful multiword names and acronyms for discovery, with
        # at most one sentence-level co-mention per pair. No chunk-wide clique.
        hits=[]
        for match in TERM.finditer(sentence):
            name=match.group()
            if len(name.split())<2 and not (name.isupper() and len(name)>1):
                continue
            if add(name) and canonical(name) not in {canonical(x) for x in hits}:
                hits.append(name)
            if len(hits)>=4: break
        # Avoid all-pairs on sentence lists: link adjacent mentions only.
        for a,b in zip(hits,hits[1:]):
            if canonical(a)!=canonical(b):
                relations.append({'source':a,'target':b,'predicate':'co_occurs_with','description':sentence,'weight':1})
    direct={frozenset((canonical(r['source']),canonical(r['target']))) for r in relations if r['predicate']!='co_occurs_with'}
    relations=[r for r in relations if r['predicate']!='co_occurs_with' or frozenset((canonical(r['source']),canonical(r['target']))) not in direct]
    return {'chunk_id':chunk['id'],'entities':list(entities.values()),'relationships':relations,'denied':denied}

# The question parser consumes an entire supported relation expression from
# outside to inside, then reverses it into an anchor-to-answer path.
ROLE = r"(?:company|business|organization|organisation|facility|factory|plant|station|reservoir|source|supplier|owner|operator|city|country|place|person|author|founder|product|book|entity|region|location)"
# (predicate, traversal direction, relation wording)
REF = [
    ('owns','out',r'owned by'), ('operates','out',r'operated by'),
    ('owns','in',r'that owns'), ('operates','in',r'that operates'),
    ('supplies','out',r'supplied by'), ('supplies','in',r'that supplies'),
    ('located_in','in',r'located in|based in'),
    ('founded','out',r'founded by'), ('founded','in',r'that founded'),
    ('authored','out',r'written by|authored by'),
]
OUTER = [
    ('depends_on_water_from','out',r'(?:which|what) (?:reservoir|water source) (?:supports|supplies water to|provides water to) (.+)'),
    ('depends_on_water_from','out',r'(?:which|what) (?:reservoir|water source) does (.+) (?:depend on|rely on|draw water from|get water from)'),
    ('owns','out',r'(?:which|what) (?:company|business|organization|organisation|entity) (?:is )?owned by (.+)'),
    ('owns','in',r'(?:who|which (?:company|business|organization|organisation|entity|person)) owns (.+)'),
    ('operates','out',r'(?:which|what) (?:plant|facility|factory|station) (?:is )?operated by (.+)'),
    ('operates','in',r'(?:who|which (?:company|business|organization|organisation|entity|person)) operates (.+)'),
    ('located_in','out',r'where (?:is|are) (.+?) (?:located|based)'),
    ('depends_on','out',r'(?:what|which entity) does (.+) (?:depend on|rely on)'),
    ('manufactures','out',r'what does (.+) (?:manufacture|produce)'),
    ('supplies','out',r'who does (.+) supply'),
    ('supplies','in',r'(?:who|which (?:company|supplier|entity)) supplies (.+)'),
    ('founded','in',r'(?:who|which person) (?:founded|established) (.+)'),
    ('born_in','out',r'where was (.+) born'),
    ('authored','in',r'(?:who|which person) (?:wrote|authored) (.+)'),
    ('capital_of','in',r'(?:what|which city) is the capital of (.+)'),
]
MAX_HOPS=4
MAX_STATES=64

def parse_plan(question, graph):
    q=re.sub(r'\s+',' ',question).strip().rstrip('?').strip()
    def ref(text,depth):
        name=canonical(text)
        if name in graph:
            return name,[]
        if name.startswith('THE ') and name[4:] in graph:
            return name[4:],[]
        if depth>=MAX_HOPS-1:
            return None
        for p,d,phrase in REF:
            m=re.fullmatch(r'(?:the )?'+ROLE+r' (?:is )?(?:'+phrase+r') (.+)',text,re.I)
            if m:
                inner=ref(m[1],depth+1)
                if inner:
                    return inner[0],inner[1]+[(p,d)]
        return None
    for p,d,pattern in OUTER:
        m=re.fullmatch(pattern,q,re.I)
        if m:
            inner=ref(m[1],0)
            if inner and len(inner[1])<MAX_HOPS:
                return {'anchor':inner[0],'hops':inner[1]+[(p,d)],'requires_reservoir':bool(re.match(r'(?:which|what) reservoir\b',q,re.I))}
            return None
    return None

def trace_plan(question,index):
    """Return candidate evidence path only for a complete and unique typed chain."""
    graph=index['graph']
    plan=parse_plan(question,graph)
    if not plan:
        return {'status':'unsupported','note':'No supported exact relationship pattern matched. Retrieved evidence is not an answer.'}
    if index.get('kind')!='local':
        return {'status':'unsupported','note':'Model-extracted links need semantic review; deterministic answers use local explicit relation patterns only.'}
    chunks={c['id']:c for c in index['chunks']}
    denied=set(index.get('denied',()))
    states=[(plan['anchor'],[],{plan['anchor']})]
    for predicate,direction in plan['hops']:
        next_states=[]
        for node,path,seen in states:
            edges=graph.out_edges(node,keys=True,data=True) if direction=='out' else graph.in_edges(node,keys=True,data=True)
            for a,b,p,attrs in sorted(edges,key=lambda e:(e[0],e[1],e[2])):
                target=b if direction=='out' else a
                if p!=predicate or target in seen:
                    continue
                if (a,p,b) in denied:
                    return {'status':'insufficient','note':'Sources explicitly contradict a requested relationship.'}
                choice=None
                for cid in attrs['chunk_ids']:
                    if cid not in chunks: continue
                    for quote in attrs['descriptions']:
                        if quote in chunks[cid]['text']:
                            # Whole-sentence parse already established this relation.
                            choice={'source':a,'target':b,'predicate':p,'from':node,'to':target,
                                    'chunk_id':cid,'document':chunks[cid]['source'],'page':chunks[cid]['page'],'quote':quote}
                            break
                    if choice: break
                if choice:
                    next_states.append((target,path+[choice],seen|{target}))
                if len(next_states)>MAX_STATES:
                    return {'status':'ambiguous','note':'Too many matching paths; narrow the question.'}
        states=next_states
        if len(states)>1:
            return {'status':'ambiguous','note':'More than one explicit relationship matches a step; narrow the question.'}
        if not states:
            return {'status':'insufficient','note':'A requested explicit relationship is missing or contradicted.'}
    if plan['requires_reservoir']:
        states=[s for s in states if 'RESERVOIR' in s[0].split()]
    if not states:
        return {'status':'insufficient','note':'No terminal named reservoir was established.'}
    # Even when several paths reach the same entity, do not invent a unique
    # chain. User can inspect and refine the question.
    if len(states)!=1:
        return {'status':'ambiguous','note':'Multiple matching paths exist; narrow the question.'}
    target,path,_=states[0]
    aliases=graph.nodes[target].get('aliases',[])
    return {'status':'supported','answer':aliases[0] if aliases else target,
            'steps':path,'note':'The named relationship chain is present in the cited passages. This is rule-based evidence matching, not independent fact-checking; role descriptions in the question are not separately classified.'}
