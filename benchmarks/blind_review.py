"""Create offline, method-masked worksheets and compare two independent readers."""
import hashlib
import html
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"results/document-generation-span-paired-reviewed/cases.jsonl"
OPTIONS = ("supported", "incomplete", "incorrect", "uncertain")
ABSTAIN = ("appropriate", "avoidable", "uncertain")


def order(reader):
    cases = [json.loads(x) for x in SOURCE.read_text(encoding="utf8").splitlines()]
    random.Random("GraphRAG-panel-v1-"+reader).shuffle(cases)
    return cases


def token(reader, case):
    return hashlib.sha256((reader+case["case_id"]).encode()).hexdigest()[:16]


def render(reader):
    esc = html.escape
    parts = ["""<!doctype html><html lang="en"><meta charset="utf-8">
<title>GraphRAG | Evidence review</title>
<style>body{font:17px/1.5 system-ui;background:#f2f5f5;color:#163437;margin:auto;max-width:860px;padding:22px}
section{padding:22px;background:white;margin:22px 0;border-radius:12px}h2{font-size:20px}
summary,button,select{cursor:pointer;color:#00625b}button,select,input{font:inherit;padding:8px}
input{width:95%}blockquote{border-left:3px solid #00847c;padding-left:14px}
nav{position:sticky;top:0;background:#14383a;color:white;padding:10px}
button{margin-left:20px}details{margin-bottom:14px}p{white-space:pre-wrap;overflow-wrap:anywhere}</style>
<h1>Evidence review / Reader """+reader+"""</h1>
Judge each response using only its supplied passages. Do not consult another reader or look up answers.
For a response, choose <b>supported</b> if correct, complete and every step follows from its cited quotes taken together.
Choose <b>incomplete</b> for missing links, unresolved references or missing answer parts, and <b>incorrect</b> for contradictions.
For an abstention choose <b>appropriate</b> if the passages lack necessary evidence, otherwise <b>avoidable</b>.
Use <b>uncertain</b> for genuine ambiguity. Give a brief reason and name relevant passage numbers.
Keep this tab open until export. Closing it clears the form.
<form><nav><span id="count">0 / 24</span><button>Export completed review</button></nav>"""]
    for i,c in enumerate(order(reader),1):
        research = c["research"]
        evidence = research["evidence"]
        ids = {p["id"]:n for n,p in enumerate(evidence,1)}
        parts.append(f'<section data-key="{token(reader,c)}"><h2>{i:02} / {esc(c["question"])}</h2>')
        if not c["answered"]:
            if c["status"]!="abstained":
                raise ValueError("Unresolved attempt")
            parts.append("<b>Response withheld</b>")
        for claim in research["claims"]:
            kind = "Answer" if claim["id"] in research["final_claim_ids"] else "Step"
            parts.append(f'<p><b>{kind}</b> {esc(claim["text"])}</p>')
            for ref in claim["citations"]:
                parts.append(f'<blockquote>[{ids[ref["id"]]}] {esc(ref["quote"])}</blockquote>')
        parts.append("<details><summary>Inspect supplied passages</summary>")
        for n,p in enumerate(evidence,1):
            parts.append(f'<p><b>[{n}]</b> {esc(p["text"])}</p>')
        parts.append('</details><label>Judgment <select required><option value="">Select</option>')
        for v in OPTIONS if c["answered"] else ABSTAIN:
            parts.append(f"<option>{v}</option>")
        parts.append('</select></label><p><label>Reason <input required pattern=".*\\S.*"></label></p></section>')
    parts.append("""</form><script>
const reader='"""+reader+"""';
const form=document.querySelector('form');
const rows=()=>Array.from(document.querySelectorAll('section'),el=>({
key:el.dataset.key,grade:el.querySelector('select').value,note:el.querySelector('input').value.trim()}));
form.oninput=()=>document.querySelector('#count').textContent=rows().filter(r=>r.grade&&r.note).length+' / 24';
form.onsubmit=e=>{e.preventDefault();const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([JSON.stringify({reader,rows:rows()})],{type:'application/json'}));
a.download='reader-'+reader+'.json';a.click();};
</script></html>""")
    return "\n".join(parts)


def decode(reader, obj):
    cases = order(reader)
    mapping = {token(reader,c):c for c in cases}
    data = obj["rows"]
    if obj["reader"]!=reader or len(data)!=24 or set(mapping)!={r["key"] for r in data}:
        raise ValueError("Wrong reader, duplicate or missing case")
    result = {}
    for r in data:
        c = mapping[r["key"]]
        if r["grade"] not in (OPTIONS if c["answered"] else ABSTAIN) or not r["note"].strip():
            raise ValueError("Incomplete review")
        result[c["case_id"]] = r
    return result


def compare(a,b):
    mismatch = {i:[a[i],b[i]] for i in a if a[i]["grade"]!=b[i]["grade"]}
    return dict(agreement_count=len(a)-len(mismatch),total=len(a),disagreements=mismatch,
                uncertain=[i for i in a if "uncertain" in (a[i]["grade"],b[i]["grade"])])


if __name__=="__main__":
    if sys.argv[1:] == ["build"]:
        for reader in "AB":
            (ROOT/f"Reader-{reader}.html").write_text(render(reader),encoding="utf8")
    elif len(sys.argv)==3:
        print(json.dumps(compare(*(decode(k,json.loads(Path(p).read_text(encoding="utf8")))
                                   for k,p in zip("AB",sys.argv[1:]))),indent=2))
    else:
        raise SystemExit("Use build or give the paths to A and B JSON files, in order.")
