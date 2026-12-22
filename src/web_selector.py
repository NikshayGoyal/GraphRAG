"""Bounded semantic-first passage collection and graph-assisted bridge selection.

Shared-term and title-mention edges are retrieval signals, not factual relationships.
Eligibility means permission to attempt cited synthesis, never answerability.
"""
import math
import re
from collections import Counter
from datetime import timedelta
from urllib.parse import urlsplit

from . import web_research as web

MAX_SOURCES = 24
MAX_PER_SOURCE = 4
BATCH = 12
K = 8
# Frozen after the separate development experiment; see the benchmark report.
POLICY = {"ranking": "dense_graph", "threshold": .50, "coverage": .70}


def collect(question, rows, days, today):
    anchors = web.words(question)
    leads, candidates, seen = [], [], set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        url = web.public_url(row.get("url"))
        if not url or url in seen or len(seen) >= MAX_SOURCES:
            continue
        seen.add(url)
        title = web.clean(row.get("title"), 180) or urlsplit(url).hostname
        published = web.publication_date(row.get("published_date"))
        date_ok = not days or (published and today - timedelta(days=days - 1) <= published <= today)
        source = {"url": url, "title": title, "published_date": str(published) if published else None}
        if not date_ok:
            leads.append({**source, "reason": "Unverified publication date"})
            continue
        passages = list(dict.fromkeys(p for p in web.excerpts(row.get("raw_content")) if p))
        if not passages:
            leads.append({**source, "reason": "No retrieved article text"})
            continue
        title_hits = len(anchors & web.words(title))
        scores = [(len(anchors & web.words(p)) + .25 * title_hits) / max(1, len(anchors)) for p in passages]
        # Always keep the first passage and highest lexical windows. Reserve a
        # non-lexical position for evidence outside the initial query terms.
        selected = list(dict.fromkeys([0] + sorted(range(len(passages)), key=lambda i: -scores[i])[:2]
                                      + [len(passages) - 1]))
        selected += [i for i in sorted(range(len(passages)), key=lambda i: -scores[i]) if i not in selected]
        for i in selected[:MAX_PER_SOURCE]:
            candidates.append({**source, "text": passages[i], "lexical": scores[i]})
    return candidates, leads[:12]


def scored_candidates(question, candidates, *, score=None):
    """Batch inference with one model lock. No scoring failure is presented as neural."""
    from . import semantic
    enriched = [dict(p) for p in candidates]
    if not enriched:
        return enriched, False
    if score is None:
        if not semantic.LOCK.acquire(blocking=False):
            return enriched, False
        try:
            encoder = semantic.public_encoder()
            scores = []
            for i in range(0, len(enriched), BATCH):
                scores.extend(semantic.similarities(encoder, question, [p["text"] for p in enriched[i:i+BATCH]]))
        except (ImportError, OSError, RuntimeError, ValueError):
            return enriched, False
        finally:
            semantic.LOCK.release()
    else:
        scores = score(question, [p["text"] for p in enriched])
    if len(scores) != len(enriched) or not all(math.isfinite(float(s)) and -1.01 <= float(s) <= 1.01 for s in scores):
        return enriched, False
    for p, s in zip(enriched, scores):
        p["semantic"] = round(float(s), 5)
    return enriched, True


def normalize(text):
    return " ".join(re.findall(r"[\w]+", text.casefold()))


def bridge_links(question, candidates):
    """Compare entities via literal titles and shared rare words across sources."""
    tokens = [web.words(p["text"]) - web.words(question) for p in candidates]
    freq = Counter(w for ts in tokens for w in ts)
    titles = [normalize(p["title"]) for p in candidates]
    texts = [" " + normalize(p["text"]) + " " for p in candidates]
    title_freq = Counter(titles)
    links = {}
    for i, a in enumerate(candidates):
        for j in range(i + 1, len(candidates)):
            b = candidates[j]
            if a["url"] == b["url"]:
                continue
            title = None
            for x, y in ((i, j), (j, i)):
                t = titles[x]
                # A literal, discriminative title mention; not extracted predicate.
                if t and title_freq[t] <= 2 and ((len(t.split()) >= 2 and len(t) >= 7) or len(t) >= 6):
                    if " " + t + " " in texts[y] and set(t.split()) - web.words(question):
                        title = candidates[x]["title"]
                        break
            common = sorted(w for w in tokens[i] & tokens[j]
                            if len(w) >= 5 and freq[w] <= max(2, len(candidates) // 4))
            if title:
                links[(i, j)] = (.10, "title mention: " + title[:40])
            elif len(common) >= 2:
                links[(i, j)] = (.05, "shared: " + ", ".join(common[:2]))
    return links


def diversify(order, candidates, limit):
    """Give different sources first chance, then fill with additional excerpts."""
    chosen, later, seen = [], [], set()
    for i in order:
        url = candidates[i]["url"]
        if url in seen:
            later.append(i)
        else:
            chosen.append(i)
            seen.add(url)
    return (chosen + later)[:limit]


def rank(question, candidates, *, neural, strategy=None):
    strategy = strategy or POLICY["ranking"]
    if not neural:
        # Fallback keeps the original conservative lexical matching behavior.
        candidates = [dict(p) for p in candidates if web.words(question) & web.words(p["text"])]
        evidence, edges = web.rank_candidates(question, candidates)
        ids = {p["id"] for p in evidence[:K]}
        return evidence[:K], [e for e in edges if e["from"] in ids and e["to"] in ids][:12]
    candidates = [dict(p) for p in candidates]
    if not candidates:
        return [], []
    base = [p["semantic"] for p in candidates]
    order = sorted(range(len(candidates)), key=lambda i: (-base[i], -candidates[i]["lexical"], i))
    links = bridge_links(question, candidates)
    boost = [0.0] * len(candidates)
    if strategy == "dense_graph":
        # First three semantic seeds establish a bounded expansion frontier.
        seeds = set(diversify(order, candidates, 3))
        for (i, j), (weight, _) in links.items():
            if i in seeds and j not in seeds and base[j] >= .16:
                boost[j] = max(boost[j], weight)
            if j in seeds and i not in seeds and base[i] >= .16:
                boost[i] = max(boost[i], weight)
    elif strategy != "dense":
        raise ValueError("Unrecognized semantic ranking")
    ranked = sorted(range(len(candidates)), key=lambda i: (-(base[i] + boost[i]), -base[i], i))
    selected = diversify(ranked, candidates, K)
    ids = {i: f"E{n+1}" for n, i in enumerate(selected)}
    evidence = [{**candidates[i], "id": ids[i], "graph_boost": boost[i],
                 "score": round(base[i] + boost[i], 5)} for i in selected]
    edges = [{"from": ids[i], "to": ids[j], "label": label}
             for (i, j), (_, label) in links.items() if i in ids and j in ids][:12]
    return evidence, edges


def eligibility(question, evidence, *, neural, days=None, ambiguous=False, policy=None, experimental_relaxation=False):
    """Gate *attempted* synthesis, not factual correctness or final abstention."""
    policy = policy or POLICY
    missing = web.missing_query_terms(question, evidence)
    anchors = web.words(question)
    coverage = 1 - len(missing) / max(1, len(anchors))
    peak = max((p.get("semantic", -1) for p in evidence), default=-1)
    if not evidence or ambiguous:
        return False, missing, "no_evidence_or_ambiguity"
    # Production keeps the exact-term gate: the experimental relaxation admitted
    # considerably more unanswerable contexts. Never relax news or fallback.
    if days or not neural or not experimental_relaxation:
        return not missing, missing, "strict_topic_terms"
    # Exact query coverage is one way to permit review; separately allow strong
    # semantic matches with partial lexical coverage. The verifier must still
    # reject missing relations, wrong entities, dates and incomplete answers.
    allow = not missing or (peak >= policy["threshold"] and coverage >= policy["coverage"])
    return bool(allow), missing, "semantic_eligibility" if allow else "weak_relevance"


def select(question, rows, days, today, *, ambiguous=False, score=None, policy=None, experimental_relaxation=False):
    policy = policy or POLICY
    candidates, leads = collect(question, rows, days, today)
    enriched, neural = scored_candidates(question, candidates, score=score)
    if not neural:
        evidence, leads = web.collect(question, rows, days, today)
        evidence, edges = rank(question, evidence, neural=False)
    else:
        evidence, edges = rank(question, enriched, neural=True, strategy=policy["ranking"])
    allow, missing, reason = eligibility(question, evidence, neural=neural, days=days,
                                         ambiguous=ambiguous, policy=policy, experimental_relaxation=experimental_relaxation)
    return {"candidate_count": len(candidates), "evidence": evidence, "edges": edges,
            "leads": leads, "neural": neural, "allow": allow, "missing": missing, "reason": reason}


def valid_alternative(question, candidate, days):
    """Allow one anchored subquestion for non-news bridge discovery, never an unanchored rewrite."""
    alternate = web.clean(candidate, 240)
    if not alternate or alternate.casefold() == question.casefold():
        return None
    original, other = web.words(question), web.words(alternate)
    if original <= other:
        return alternate
    if days:
        return None
    if len(original & other) >= 2 and set(re.findall(r"\d+", question)) <= set(re.findall(r"\d+", alternate)):
        return alternate
    return None
