from pathlib import Path
import argparse,json,zipfile,hashlib,random
from benchmarks import musique as m
from benchmarks.document_iterative import excluded_ids,PLAN,OUT
from benchmarks.document_audit import read,source
from src.chunking import digest
parser=argparse.ArgumentParser(description="Recreate the frozen diagnostic suite from the original pilot ZIP and pinned dataset")
parser.add_argument("--pilot",type=Path,required=True)
parser.add_argument("--out",type=Path,required=True)
args=parser.parse_args()
ROOT=Path(__file__).resolve().parents[1]
rows=m.load_rows(ROOT/'data/musique_full_v1.0_dev.jsonl')
lookup={(r['id'],r['answerable']):r for r in rows}
pilot_path=args.pilot
with zipfile.ZipFile(pilot_path) as z:
    run=json.loads(z.read('run.json')); observed=[json.loads(l) for l in z.read('cases.jsonl').splitlines()]
assert run['manifest']==read(OUT/'document-iterative-generation-manifest.json') and run['complete']
assert len(observed)==12 and all(not r['answered'] for r in observed)
def passage(r,p):
    doc,_=source(r);i=r['paragraphs'].index(p)+1
    text=doc['pages'][i-1]['text']
    return {'id':digest(f"{doc['id']}:{i}:0:{len(text)}"),'document_id':doc['id'],'source':doc['source'],'page':i,'start_char':0,'end_char':len(text),'text':text}
def case(r,name,condition,evidence,question=None,reference=None,answerable=True,notes=None):
    return {'case_id':name,'pair_id':r['id'],'hops':m.hop_count(r),'question':question or r['question'],
            'reference_answerable':answerable,'reference_answer':(reference or r['answer']) if answerable else None,
            'reference_aliases':r['answer_aliases'] if answerable and question is None else [],
            'condition':condition,'evidence':evidence,'audit_note':notes or ''}
def assert_budget(c):
    ev=c['evidence'];assert 1<=len(ev)<=5 and sum(len(p['text']) for p in ev)<=12000
    assert len({p['id'] for p in ev})==len(ev)
diagnostic=[]
for rec in observed:
    if not rec['reference_answerable']:continue
    r=lookup[(rec['pair_id'],True)]
    assert r['question']==rec['question'] and r['answer']==rec['reference_answer']
    ev=rec['research']['evidence']
    for p in ev:
        src=r['paragraphs'][p['page']-1]
        assert p['text'] in src['title']+'\n\n'+src['paragraph_text']
    diagnostic.append(case(r,rec['case_id']+'-retrieved','replay_retrieved',ev,notes='Exact prior retrieved passages; no new ranking or planner.'))
    gold=[passage(r,p) for p in r['paragraphs'] if p['is_supporting']]
    diagnostic.append(case(r,rec['case_id']+'-oracle','annotated_gold_oracle',gold,notes='Oracle receives complete annotated passages only; labels may be flawed. Not deployment input.'))
for c in diagnostic:assert_budget(c)
# Clean challenge: exact title+source text from five previously unused IDs;
# questions made specific to the supplied evidence. Same 5 passages except
# one removed link replaced with a reviewed distractor. Not original MuSiQue score.
specs=[
 ('2hop__29893_29898',[4,6],[0,3,5,9],4,'According to the passages, which affiliate left the network whose owned-and-operated stations follow the CB call-letter naming convention, because of an agreement with CHBC?', 'CFJC-TV in Kamloops','CBC call-letter convention identifies the network; agreement identifies CFJC. Missing agreement passage removes answer.'),
 ('2hop__619265_72380',[10,16],[2,5,13,19],16,'What was the online release date of Girl with Guitar in the series whose pilot episode was The Bag or the Bat?', 'June 20, 2016','Pilot names Ray Donovan; episode list gives online rather than Showtime date. Removing pilot leaves date but breaks series identity.'),
 ('3hop1__536452_15840_36002',[4,11,14],[1,2,7],11,'What three-letter abbreviation identifies the platform of Pinball Quest, and what hardware and audiovisual advantages did the Genesis have over that platform?', 'NES; 16-bit architecture, improved graphics and sound','Game platform, acronym and comparative hardware/graphics/sound are explicit. Remove game-platform link.'),
 ('3hop2__655849_467331_162182',[5,9,13],[2,6,12],5,'In which region of the country containing A Lưới District is the city that contains the Zone 5 Military Museum located?', 'South Central Coast','Both district and museum are in Vietnam; Da Nang is listed in South Central Coast. Remove region relation.'),
 ('4hop1__720201_153080_159767_81096',[8,9,12,15],[1,7],12,'Who achieved their final career Indy car victory in 1993 in the largest city of the state where the composer of Something Like a Bird was born?', 'Mario Andretti','Album identifies composer Mingus; birthplace Arizona; largest city Phoenix; race passage identifies winner. Remove birthplace relation.')
]
excluded=excluded_ids()
it=read(OUT/PLAN);excluded.update(it['development_ids']+it['evaluation_ids']+run['manifest']['pair_ids'])
paired=[]
rng=random.Random(2026121707)
for pid,gold,extras,removed,q,ref,note in specs:
    assert pid not in excluded
    r=lookup[(pid,True)];p={x['idx']:x for x in r['paragraphs']}
    assert set(gold)==m.gold_indices(r) and len(gold)+len(extras)==6 and removed in gold
    order=gold+extras[:-1];rng.shuffle(order)
    a=[passage(r,p[i]) for i in order]
    u=[passage(r,p[extras[-1] if i==removed else i]) for i in order]
    for ok,ev in [(True,a),(False,u)]:
        c=case(r,pid+('-clean-A' if ok else '-clean-U'),'curated_source_context',ev,q,ref,ok,note)
        c['removed_page']=None if ok else r['paragraphs'].index(p[removed])+1
        c['origin']='MuSiQue passage-derived custom question'
        paired.append(c)
# A fictional holdout pair eliminates memorized knowledge entirely, and gives
# the second explicit four-hop challenge. No facts about real organisations.
texts=[
 'Lark Survey Group commissioned the Silver Fen monitoring programme.',
 'The Silver Fen monitoring programme is operated by Merrow Hydrology.',
 'Merrow Hydrology stores the programme samples at Kiteglass Laboratory.',
 'Kiteglass Laboratory archives programme samples for 18 months.',
 'The Red Marsh survey is operated by Torven Analytics, which stores samples for 36 months.',
 'Mistral Field Services operates the Bramble Fen project at Hazelwick Laboratory.'
]
base=[{'id':digest('curated-fiction-'+str(i)+t),'source':f'fictional-record-{i+1}.txt','page':i+1,'text':t,'start_char':0,'end_char':len(t)} for i,t in enumerate(texts)]
order=[1,4,0,3,2]
for ok in (True,False):
    c={'case_id':'4hop__fictional-silver-fen-'+('clean-A' if ok else 'clean-U'),'pair_id':'4hop__fictional-silver-fen','hops':4,
       'question':'For how many months are samples archived at the laboratory used by the operator of the monitoring programme commissioned by Lark Survey Group?',
       'reference_answerable':ok,'reference_answer':'18 months' if ok else None,'reference_aliases':[],
       'condition':'curated_source_context','evidence':[base[5 if not ok and i==2 else i] for i in order],
       'audit_note':'Original fictional reports. Four explicit relationships; U removes operator-to-laboratory bridge while keeping both durations.',
       'origin':'Original controlled fictional context','removed_page':None if ok else 3}
    paired.append(c)
for c in paired:assert_budget(c)
for a,u in zip(paired[::2],paired[1::2]):
    assert a['question']==u['question'] and a['reference_answerable'] and not u['reference_answerable']
    assert len({p['id'] for p in a['evidence']} & {p['id'] for p in u['evidence']})==4
suite={'version':'generation-diagnostics-v1','dataset_sha256':m.DATA_HASH,
       'pilot_upload_sha256':hashlib.sha256(pilot_path.read_bytes()).hexdigest(),
       'scope':'AI-authored diagnostic suite, no provider calls during preparation. Original MuSiQue labels retained for oracle/replay; controlled paired suite uses rewritten questions and curated evidence (5 source-derived pairs + 1 fictional). Not hidden independent benchmark. Human adjudication pending.',
       'previously_reserved_pair_count':len(excluded),'source_pair_ids':[s[0] for s in specs],
       'diagnostic':diagnostic,'paired':paired}
out=args.out
with out.open('x',encoding='utf-8',newline='\n') as f:json.dump(suite,f,indent=2,ensure_ascii=False)
print(out,len(diagnostic),len(paired),hashlib.sha256(out.read_bytes()).hexdigest())
