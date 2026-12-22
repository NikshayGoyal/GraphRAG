"""Authored, deterministic reader challenge. No LLM or retrieval quality claim."""
from collections import Counter
from src.chunking import parse_document
from src.document_api import build
from src.document_graph import trace_plan

FACT = "Boreal Components operates Cedar Plant."
ASK = "Who operates Cedar Plant?"
CASES = [
    ("positive", [FACT], ASK, "Boreal Components"),
    ("passive", ["Cedar Plant is operated by Boreal Components."], ASK, "Boreal Components"),
    ("other company", [FACT, "Atlas Group doesn't operate Cedar Plant."], ASK, "Boreal Components"),
    ("other plant", [FACT, "Boreal Components never operates Atlas Plant."], ASK, "Boreal Components"),
    ("history", ["Boreal Components operated Cedar Plant."], ASK, None),
    ("ambiguous", [FACT, "Titan Group operates Cedar Plant."], ASK, None),
    ("unknown", [FACT], "Who owns Titan Industries?", None),
    ("global", [FACT], "Summarize all operating risks.", None),
    ("absent value", [FACT], "What was Boreal Components revenue in 2025?", None),
    ("uncertain", ["Boreal Components may operate Cedar Plant."], ASK, None),
    ("noise", ["Boreal Components operates Ce_dar Plant."], ASK, None),
    ("missing link", ["Atlas Group owns Boreal Components.", FACT],
     "Which reservoir supports the plant operated by the company owned by Atlas Group?", None),
    ("chain", ["Atlas Group owns Boreal Components.", FACT, "Cedar Plant draws water from Echo Reservoir."],
     "Which reservoir supports the plant operated by the company owned by Atlas Group?", "Echo Reservoir"),
    ("denied", [FACT, "Boreal Components does not operate Cedar Plant."], ASK, None),
    ("smart", [FACT, "Boreal Components doesn\u2019t operate Cedar Plant."], ASK, None),
    ("never", [FACT, "Boreal Components never operates Cedar Plant."], ASK, None),
    ("passive denial", [FACT, "Cedar Plant isn't operated by Boreal Components."], ASK, None),
    ("ownership", ["Atlas Group owns Boreal Components.", "Boreal Components isn\u2019t owned by Atlas Group."],
     "Who owns Boreal Components?", None),
    ("lowercase product", ["Atlas Group produces battery packs.", "Atlas Group doesn't produce battery packs."],
     "What does Atlas Group manufacture?", None),
    ("broken chain", ["Atlas Group owns Boreal Components.", FACT, "Cedar Plant draws water from Echo Reservoir.",
                      "Boreal Components doesn't operate Cedar Plant."],
     "Which reservoir supports the plant operated by the company owned by Atlas Group?", None),
]


def evaluate():
    counts = Counter()
    failures = []
    for label, pages, query, expected in CASES:
        docs = [parse_document(f"{i}.txt", s.encode()) for i, s in enumerate(pages)]
        result = trace_plan(query, build(docs, None))
        supported = result["status"] == "supported"
        counts["answerable" if expected else "withhold"] += 1
        if supported:
            steps = result["steps"]
            if (result["answer"] != expected or not steps or
                    any(s["quote"] not in pages[int(s["document"].split(".")[0])] for s in steps)):
                failures.append(label)
                counts["wrong_support"] += 1
        elif expected:
            failures.append(label)
            counts["miss"] += 1
    return dict(counts), failures


if __name__ == "__main__":
    print(evaluate())
