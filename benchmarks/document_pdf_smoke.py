"""Optional PDF ingestion smoke using a previously evaluated MuSiQue context.

Requires reportlab in addition to the project's normal development dependencies.
This wraps dataset text into a PDF; it is not an original research-paper corpus.
"""
import argparse
import base64
import io
import json
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.utils import simpleSplit
from src.document_api import build, parse_inputs
from src.document_retrieval import document_search
from benchmarks.musique import load_rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default="data/musique_full_v1.0_dev.jsonl")
    p.add_argument("--out",default="results/document-pdf-smoke.json")
    args=p.parse_args()
    plan=json.loads(Path("results/answer-quality-manifest.json").read_text(encoding="utf-8"))
    row=next(r for r in load_rows(args.data) if r["id"]==plan["splits"]["pilot"][0] and r["answerable"])
    memory=io.BytesIO(); pdf=canvas.Canvas(memory)
    for passage in row["paragraphs"]:
        y=785; pdf.setFont("Helvetica-Bold",12)
        for line in simpleSplit(passage["title"],"Helvetica-Bold",12,510):
            pdf.drawString(40,y,line); y-=15
        pdf.setFont("Helvetica",10); y-=10
        for line in simpleSplit(passage["paragraph_text"],"Helvetica",10,510):
            if y<45: raise ValueError("passage exceeds one page")
            pdf.drawString(40,y,line); y-=12
        pdf.showPage()
    pdf.save()
    docs=parse_inputs({"files":[{"name":"corpus-smoke.pdf","data":base64.b64encode(memory.getvalue()).decode()}]})
    idx=build(docs,None)
    result=document_search(row["question"],idx,"Semantic + graph",top_k=5)
    if result["semantic_status"]!="MiniLM active": raise RuntimeError("MiniLM unavailable")
    if not result["evidence"] or not all(c["page"] and c["text"] in docs[0]["pages"][c["page"]-1]["text"] for c in result["evidence"]):
        raise RuntimeError("Could not locate exact evidence text on parsed PDF pages")
    out={"case_id":row["id"],"pdf_pages":len(docs[0]["pages"]),"indexed_chunks":len(idx["chunks"]),
         "evidence_count":len(result["evidence"]),"all_cited_passages_locatable":True,"semantic_status":result["semantic_status"],
         "reasoning_status":result["reasoning"]["status"],"scope":"PDF generated from a previously used MuSiQue pilot context; not original published research PDF or a held-out accuracy test."}
    Path(args.out).write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(out)
if __name__=="__main__": main()
