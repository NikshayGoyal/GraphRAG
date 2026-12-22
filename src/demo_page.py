"""Render public, synthetic retrieval results independently of the private index."""
import json
from html import escape
from pathlib import Path
from string import Template
from urllib.parse import urlencode

from .demo_data import ROWS, demo_questions

ROOT = Path(__file__).parent
PAGE = Template((ROOT / 'demo.html').read_text(encoding='utf-8'))
STYLE = (ROOT / 'studio.css').read_text(encoding='utf-8')
SCRIPT = '\n'.join((ROOT / name).read_text(encoding='utf-8') for name in ('studio.js', 'public_facts.js', 'query_guard.js', 'discovery.js', 'briefing.js', 'research.js', 'documents.js'))

# Editorial annotations for the six fixed questions only, never model output.
NOTES = {
    'multi-1': ('Echo Reservoir', 'Aster owns Boreal Components, which operates Cedar Plant. The plant draws water from Echo Reservoir.'),
    'multi-2': ('Falcon Logistics', 'Falcon supplies transport services to Boreal Components, the company owned by Aster Holdings.'),
    'fact-1': ('Aster Holdings', 'The ownership statement appears in the Aster report.'),
    'fact-2': ('Delta Region', 'The Boreal operations report identifies the location of Cedar Plant.'),
    'theme-1': ('Drought and fuel-price volatility', 'Grove Foods shares drought risk with Cedar Plant and fuel-price risk with Falcon Logistics.'),
    'unknown-1': ('Insufficient evidence', 'No report gives this figure. A mention of Aster Holdings does not establish its revenue.'),
    'custom': ('Custom search', 'Inspect the retrieved text and relationships. Only preset questions have reviewed answers.'),
}


def evidence(run, required):
    rows = run['evidence']
    found = {row['source'] for row in rows}
    coverage = f'{len(required & found)}/{len(required)} required sources' if required else f'{len(rows)} passages'
    cards = []
    for rank, row in enumerate(rows, 1):
        title = row['source'][3:-4].replace('_', ' ').title()
        reasons = ' · '.join(escape(reason) for reason in row['reasons'])
        cards.append(f"""<article data-id="{escape(row['id'])}">
          <button class="doc" data-report="{escape(row['source'])}"><i>{rank:02}</i>{escape(title)}
          <svg><use href="#out"/></svg></button>
          <p>{escape(row['text'])}</p>
          <details><summary>Score {row['score']:.3f}</summary>{reasons}</details>
        </article>""")
    return f"""<section><div class="row stats">{coverage}<span>{run['retrieval_seconds']*1000:.1f} ms</span></div>
        {''.join(cards) or '<p class="blank">No matches. Try a company or facility from the sample reports.</p>'}</section>"""


def shell(content, page):
    reports = ''.join(f'<details id="{name}"><summary>{name}</summary><p>{escape(text)}</p></details>' for name, text, _ in ROWS)
    return PAGE.substitute(reports=reports, css=STYLE, js=SCRIPT, content=content, page=page)


def render_demo(data, selected, sample=True):
    required = set(data['required_sources'] or [])
    graph, baseline = data['results'][1], data['results'][0]
    links = ''.join(f'<a href="/samples?case={q["id"]}">{escape(q["question"])}</a>'
                    for q in demo_questions())
    edges = ''.join(f'<li data-ends="{escape(e["source"])}|{escape(e["target"])}" '
                    f'data-source="{escape(e["chunk_ids"][0])}">{escape(e["predicate"].replace("_"," "))}</li>'
                    for e in graph['edges'])
    params = {'q': data['question']} if selected == 'custom' else {'case': selected}
    title, note = NOTES[selected]
    empty = not graph['evidence'] and not baseline['evidence']
    if empty:
        title = 'No matches in the six sample reports'
        note = 'Choose Public graph above to research this question using Wikipedia and Wikidata.'
    refs = ''.join(f'<button class="ref" data-report="{name}" aria-label="Read {name}">Doc {name[:2]}</button>'
                   for name in sorted(required))
    return shell(f"""
    <div class="row intro"><h1 id="explorer-title">{"Sample reports" if sample else "Public Graph"}</h1>
    <button class="corpus" {"" if sample else "hidden"}><svg><use href="#stack"/></svg>6 sample reports</button></div>
    <div class="modes" hidden>
      <button id="local" aria-pressed="true">Sample reports</button>
      <button id="public" aria-pressed="false">Public graph</button>
    </div>
    <p id="disclosure" {"hidden" if sample else ""}>Public questions and passages are scored on this server. Wikipedia and Wikidata for encyclopedia research. For live events, counts and current rankings, enable optional Live web research. Avoid private information.</p>
    <form class="search" action="/samples">
      <svg><use href="#search"/></svg>
      <textarea rows="1" aria-label="Search sample reports" name="q" maxlength="240" required
        placeholder="Search six fictional reports" >{escape(data['question']) if sample else ""}</textarea>
      <button class="primary" aria-label="Search"><span>Search</span><svg><use href="#arrow"/></svg></button>
    </form>
    <div id="research" {"hidden" if sample else ""}>
      <div class="suggest"><span>Try</span><button>Where was the author of Hamlet born?</button><button>What is RAG?</button><button>Explain how retrieval-augmented generation works</button><button>Compare the population of France and Germany</button></div>
      <details class="panel web-options" id="web-options">
        <summary>Live web research · optional</summary>
        <div class="web-settings">
          <label class="web-toggle"><input id="web-enabled" type="checkbox"> Search the live web for the next question</label>
          <p>Uses Tavily for public article text and optional Gemini for a cited answer with a second model review. Supply your own keys. The standard graph search remains available without keys.</p>
          <div class="web-key-grid">
            <label>Web-search key <a href="https://app.tavily.com/" target="_blank" rel="noreferrer">Get Tavily key ↗</a>
              <input id="web-tavily-key" type="password" maxlength="256" autocomplete="off" spellcheck="false" placeholder="Required for live web search"></label>
            <label>Gemini key <a href="https://aistudio.google.com/app/apikey" target="_blank" rel="noreferrer">Get Gemini key ↗</a>
              <input id="web-gemini-key" type="password" maxlength="256" autocomplete="off" spellcheck="false" placeholder="Optional · enables synthesis"></label>
          </div>
          <p class="foot">Keys are sent to this server and their respective providers per request, never stored by the app or included in exports. Inputs clear when submitted. The query and public evidence may be sent to these providers. Their quotas, pricing and privacy policies apply. Avoid private information.</p>
        </div>
      </details>
      <div id="status" role="status"></div>
      <div id="findings"></div>
    </div>
    <div id="fixture" {"" if sample else "hidden"}>
    <div class="suggest"><span>Try</span><a href="?case=multi-1">Water supply</a>
    <a href="?case=multi-2">Transport supplier</a><a href="?case=theme-1">Shared risks</a>
    <button id="examples">All questions <svg><use href="#down"/></svg></button></div>
    <dialog id="samples"><form method="dialog"><button aria-label="Close">×</button></form>
    <h2>Sample questions</h2>{links}</dialog>
    <div class="insight"><div class="label">{'Retrieval only' if selected == 'custom' else 'Reviewed answer'}</div>
    <div><h2>{title} {refs}</h2><p>{note}</p></div></div>
    {'<button id="lookup">Research this question with Wikipedia and Wikidata</button>' if selected == 'custom' else ''}
    <div class="work" {"hidden" if empty else ""}>
      <div class="panel" id="panel">
        <div class="row head"><h2><svg><use href="#network"/></svg>Knowledge graph</h2>
          <button id="expand" aria-label="Expand graph" title="Expand graph"><svg><use href="#icon-expand"/></svg></button></div>
        <ul hidden id="edges">{edges}</ul>
        <div id="canvas"><svg id="plot" aria-label="Retrieved relationships"></svg>
          <div id="count"></div>
          <div class="controls"><button id="plus" aria-label="Zoom in">+</button><button id="minus" aria-label="Zoom out">−</button>
          <button id="fit" aria-label="Fit graph" title="Fit graph"><svg><use href="#icon-fit"/></svg></button></div>
          <div id="empty" hidden>No entity links matched this search. Check the text results or try “Cedar Plant”.</div>
        </div>
        <div class="legend"><span>Company</span><span>Facility or product</span><span>Water</span><span>Region</span><span>Risk</span></div>
        <div id="inspect" aria-live="polite">Select a node to trace its sources. Drag to pan.</div>
      </div>
      <div class="panel right">
        <div class="row head"><h2><svg><use href="#file"/></svg>Evidence</h2>
        <a class="json" href="/demo?format=json&amp;{escape(urlencode(params))}">JSON <svg><use href="#out"/></svg></a></div>
        <div class="tabs"><button aria-pressed="true">Graph + text</button><button aria-pressed="false">TF-IDF</button></div>
        {evidence(graph, required)}{evidence(baseline, required)}
      </div>
    </div>
    <p class="foot">Search terms appear in the URL. Avoid sensitive information. · Top three passages per method · Scores rank passages within each method. No model calls.</p>
    </div>
    """, 'Samples' if sample else 'Explorer')


def render_musique_benchmark():
    """Read the committed run, not a manually retyped result."""
    report_path = ROOT.parent / "results" / "musique-full-dev-600.json"
    if not report_path.is_file():
        return ""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    names = (("tfidf", "TF-IDF"), ("lexical", "Lexical"),
             ("lexical_graph", "Lexical + graph"), ("minilm", "MiniLM"),
             ("lexical_minilm", "Lexical + MiniLM"),
             ("lexical_minilm_graph", "Lexical + MiniLM + graph"))
    rows = []
    for key, label in names:
        value = report["full_pool_retrieval"].get(key)
        if value is None:
            continue
        rows.append(f'<tr><th scope="row">{escape(label)}</th><td>{value["recall@5"]*100:.1f}%</td>'
                    f'<td>{value["complete@5"]*100:.1f}%</td><td>{value["complete@8"]*100:.1f}%</td>'
                    f'<td>{value["latency_ms"]:.1f}</td></tr>')
    diff = report["graph_increment"]
    ci = diff["paired_bootstrap_95_pp"]
    baseline = dict(names)[diff["baseline"]]
    best = max(report["full_pool_retrieval"], key=lambda k: report["full_pool_retrieval"][k]["complete@5"])
    best_score = report["full_pool_retrieval"][best]["complete@5"]
    a = report["production_candidate_pipeline_answerable"]
    u = report["production_candidate_pipeline_unanswerable"]
    return f"""<section class="panel chart independent-benchmark">
      <div class="label">MuSiQue-Full · independent public development split</div>
      <h2>Multi-hop retrieval and answerability audit</h2>
      <p>{report['answerable_count']} answerable and {report['unanswerable_count']} matched unanswerable contexts · 2–4 hops · 20 supplied paragraphs per answerable retrieval question</p>
      <div class="benchmark-scroll"><table>
        <thead><tr><th scope="col">Method</th><th scope="col">Recall@5</th><th scope="col">Complete@5</th><th scope="col">Complete@8</th><th scope="col">Rank time (ms)</th></tr></thead>
        <tbody>{''.join(rows)}</tbody></table></div>
      <p><strong>{escape(dict(names)[best])}</strong> led on Complete@5 ({best_score*100:.1f}%). Graph increment over {escape(baseline)}: <strong>{diff['difference_pp']:+.2f} pp</strong> Complete@5 (paired bootstrap 95% interval {ci[0]:+.2f} to {ci[1]:+.2f} pp).</p>
      <h3>Web pipeline candidate and eligibility audit</h3>
      <p>Full evidence coverage at 8 passages: <strong>{a['complete@8']*100:.1f}%</strong> of answerable contexts.
      Lexical gate allows <strong>{a['allow']*100:.1f}%</strong> of answerable contexts and <strong>{u['allow']*100:.1f}%</strong> of unanswerable contexts. The lexical guard blocks {(1-a["allow"])*100:.1f}% of answerable contexts before synthesis.</p>
      <p>These are provided-context retrieval and pre-synthesis eligibility metrics, not live web retrieval, final abstention, answer accuracy or hallucination rates. Rank time excludes network, candidate preparation and model loading. The optional live generation evaluator requires user-owned credentials and human review.</p>
      <a href="https://github.com/StonyBrookNLP/musique">Dataset and license</a></section>"""


def render_musique_upgrade():
    report_path = ROOT.parent / "results" / "musique-upgrade.json"
    if not report_path.exists():
        return ""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    test, policy = report["evaluation"], report["policy"]
    old, new = test["retrieval"]["legacy"], test["retrieval"][policy["ranking"]]
    before, after = test["old_gate"], test["new_gate"]
    items = [("Candidate pool: all gold paragraphs", old["candidate_complete"], new["candidate_complete"]),
             ("Complete@5", old["complete@5"], new["complete@5"]),
             ("Complete@8", old["complete@8"], new["complete@8"]),
             ("Recall@8", old["recall@8"], new["recall@8"]),
             ("Experimental gate: answerable", before["answerable_allow"], after["answerable_allow"]),
             ("Experimental gate: unanswerable", before["unanswerable_allow"], after["unanswerable_allow"])]
    rows = "".join(f"<tr><th scope='row'>{label}</th><td>{a*100:.2f}%</td><td>{b*100:.2f}%</td></tr>"
                   for label, a, b in items)
    diff = test["complete8_change"]
    lo, hi = diff["paired_bootstrap_95_pp"]
    return f"""<section class="panel chart"><div class="label">MuSiQue-Full · untouched paired evaluation</div>
      <h2>Semantic-first web retrieval upgrade</h2>
      <p>{test['answerable']} answerable and {test['unanswerable']} matched unanswerable contexts.
      Policy selected on separate development pairs; the earlier 300 pairs were excluded.</p>
      <div class="benchmark-scroll"><table><thead><tr><th scope="col">Metric</th><th scope="col">Previous</th><th scope="col">New</th></tr></thead><tbody>{rows}</tbody></table></div>
      <p>Complete@8 change: <strong>{diff['difference_pp']:+.2f} pp</strong> (paired 95% interval {lo:+.2f} to {hi:+.2f} pp).
      The relaxed gate is experimental and is not enabled in production because it also admits more unanswerable contexts.</p>
      <p>Provided-context retrieval only. Eligibility means permission to attempt synthesis, not a claimed correct answer.
      Neither generated answers nor hallucination rates were measured; news-date and verification guards remain in place.</p>
      </section>"""


def render_document_audit():
    """Read the new document pipeline audit rather than retype its metrics."""
    path = ROOT.parent / "results" / "document-audit.json"
    if not path.is_file():
        return ""
    report = json.loads(path.read_text(encoding="utf-8"))
    plan = report["manifest"]
    modes = report["modes"]
    rows = []
    for label in ("TF-IDF baseline", "Graph + text", "Semantic + graph"):
        m = modes[label]
        answerable, unanswerable = m["answerable"], m["unanswerable"]
        exact = f'{m["matched_answerable"]}/{answerable}' if label != "TF-IDF baseline" else "—"
        false = f'{m["answered_unanswerable"]}/{unanswerable}' if label != "TF-IDF baseline" else "—"
        rows.append(f'<tr><th scope="row">{escape(label)}</th><td>{100*m["recall@5"]:.1f}%</td>'
                    f'<td>{m["complete_count"]}/{answerable} ({100*m["complete@5"]:.1f}%)</td>'
                    f'<td>{exact}</td><td>{false}</td>'
                    f'<td>{m["median_first_search_ms"]:.1f}</td>'
                    f'<td>{m["median_repeat_search_ms"]:.1f}</td></tr>')
    a = modes["Semantic + graph"]
    n = a["answerable"]
    diff = 100*(a["complete@5"] - modes["TF-IDF baseline"]["complete@5"])
    return f"""<section class="panel chart"><div class="label">MuSiQue-Full · Document Intelligence · local-only</div>
      <h2>Document retrieval and answer coverage</h2>
      <p>{n} answerable / {a['unanswerable']} matched unanswerable contexts, balanced across 2–4 hops.
      {plan['excluded_pair_count']} previously evaluated or reserved pair IDs excluded.
      Identical supplied passages, five-chunk budget, no Gemini.</p>
      <div class="benchmark-scroll"><table><thead><tr>
      <th scope="col">Method</th><th scope="col">Recall@5</th><th scope="col">Complete@5</th>
      <th scope="col">Exact answer*</th><th scope="col">Answers on unanswerable*</th>
      <th scope="col">First median ms</th><th scope="col">Repeat median ms</th></tr></thead>
      <tbody>{''.join(rows)}</tbody></table></div>
      <p>Semantic + graph Complete@5 change vs TF-IDF: <strong>{diff:+.1f} pp</strong>.
      Exact answer coverage: {a['matched_answerable']}/{n}, including abstentions.
      Rule-based answer coverage: {a['answered_answerable']}/{n} answered.
      First search includes passage encoding; repeating uses cached vectors. Model initialization,
      graph construction, networking and rendering are excluded.</p>
      <p>*TF-IDF does not generate answers. Exact-match results are not an entailment or hallucination
      evaluation. Zero returned answers on unanswerable cases is not proof of zero hallucinations.
      This uses new question IDs in the same public dev split; not a hidden test and not a PDF parser benchmark.</p>
      <a href="https://github.com/StonyBrookNLP/musique">Dataset and license</a></section>"""


def render_adaptive_audit():
    path=ROOT.parent/"results"/"document-adaptive.json"
    if not path.is_file():
        return ""
    report=json.loads(path.read_text(encoding="utf-8"))
    plan=report["manifest"]; modes=report["modes"]
    rows=[]
    for label in ("TF-IDF baseline","Graph + text","Semantic + graph","Adaptive graph"):
        m=modes[label]; n=m["answerable"]
        rows.append(f'<tr><th scope="row">{escape(label)}</th><td>{100*m["recall@5"]:.1f}%</td>'
                    f'<td>{m["complete_count"]}/{n} ({100*m["complete@5"]:.1f}%)</td>'
                    f'<td>{m["median_first_search_ms"]:.1f}</td><td>{m["median_repeat_search_ms"]:.1f}</td></tr>')
    a=modes["Adaptive graph"]; diff=report["complete5_vs_semantic"]
    lo,hi=diff["paired_bootstrap_95_pp"]
    return f"""<section class="panel chart">
      <div class="label">Document Intelligence · adaptive passage graph</div>
      <h2>Adaptive graph retrieval evaluation</h2>
      <p>Policy frozen on {len(plan['development_ids'])} development questions, then evaluated on
      {a['answerable']} answerable plus {a['unanswerable']} matched unanswerable contexts.
      {plan['excluded_pair_count']} previously used/reserved pair IDs excluded; same public MuSiQue dev split.</p>
      <div class="benchmark-scroll"><table><thead><tr><th scope="col">Method</th><th scope="col">Recall@5</th>
      <th scope="col">Complete@5</th><th scope="col">First median ms</th><th scope="col">Repeat median ms</th></tr>
      </thead><tbody>{''.join(rows)}</tbody></table></div>
      <p>Adaptive Complete@5 change vs Semantic + graph: <strong>{diff['difference_pp']:+.1f} pp</strong>
      (paired 95% bootstrap interval {lo:+.1f} to {hi:+.1f} pp).
      Retrieval improvement is descriptive; uncertainty includes zero.
      First search includes passage encoding and mention graph; repeat uses cached vectors.
      Model initialization, typed graph build, HTTP and rendering excluded.</p>
      <p>Local path answers: {a['matched_answerable']}/{a['answerable']} exact match including
      unanswered cases; {a['answered_unanswerable']}/{a['unanswerable']} answers on unanswerable contexts.
      No Gemini calls, no measured hallucination rate. Mention links are not factual relationships.
      Optional model-assisted planning and verified synthesis require a separate reviewed generation experiment.</p>
      <a class="doc-secondary" href="/documents">Try Adaptive graph in Document Intelligence</a></section>"""


def render_link_audit():
    root = ROOT.parent / "results"
    if not all((root / name / "summary.json").is_file() for name in ("links","transfer")):
        return ""
    main, extra = [json.loads((root / name / "summary.json").read_text(encoding="utf-8"))
                   for name in ("links","transfer")]
    rows = []
    for key, label in [("tfidf","TF-IDF"), ("minilm","MiniLM"), ("adaptive","Adaptive"),
                       ("no_links","Iterative without links"), ("iterative","Iterative with links")]:
        m, t = main["overall"][key], extra["overall"][key]
        rows.append(f'<tr><th scope="row">{label}</th><td>{100*m["recall"]:.2f}%</td>'
                    f'<td>{m["complete"]}/{m["n"]}</td><td>{t["complete"]}/{t["n"]}</td></tr>')
    contrast = main["iterative_minus"]["no_links"]
    low, high = contrast["ci95_pp"]
    return f"""<section class="panel chart"><div class="label">MuSiQue-Full dev / Document Intelligence</div>
    <h2>Do passage links help?</h2>
    <p>The same iterative ranker ran with and without mention links. Each method had up to five chunks
    and 12,000 characters per question. Complete means every gold paragraph was represented.</p>
    <div class="benchmark-scroll"><table><thead><tr><th>Method</th><th>Recall@5</th>
    <th>Complete@5</th><th>Separate two-hop Complete@5</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
    <p>On 120 questions, links gained {contrast["wins"]} complete sets and lost {contrast["losses"]}.
    Paired change {contrast["delta_pp"]:+.2f} percentage points (95% stratified bootstrap interval
    {low:+.2f} to {high:+.2f}). {main["prior_overlap"]["shared_support"]} questions reused support text
    from earlier pools. The separate two-hop set excludes prior exact supporting text and component IDs.</p>
    <p>Supplied candidates, retrieval only. The four-hop subset reached
    {main["by_hop"]["4"]["iterative"]["complete"]}/40 complete sets. No generated answers were scored here.</p></section>"""


def render_iterative_audit():
    path=ROOT.parent/"results"/"document-iterative.json"
    if not path.is_file():
        return ""
    report=json.loads(path.read_text(encoding="utf-8"))
    plan=report["manifest"]
    rows=[]
    for name in ("Adaptive graph","Iterative graph"):
        m=report["modes"][name]
        rows.append(f'<tr><th scope="row">{escape(name)}</th><td>{100*m["recall@5"]:.1f}%</td>'
                    f'<td>{m["complete_count"]}/{m["answerable"]} ({100*m["complete@5"]:.1f}%)</td>'
                    f'<td>{m["median_first_search_ms"]:.2f}</td></tr>')
    delta=report["complete5_vs_adaptive"];lo,hi=delta["paired_bootstrap_95_pp"]
    return f"""<section class="panel chart">
      <h2>Iterative evidence retrieval</h2>
      <p>Three candidate policies compared on {len(plan['development_ids'])} development questions.
      Frozen policy: {escape(report['selected'])}. Tested on {len(plan['evaluation_ids'])} fresh answerable MuSiQue question IDs:
      20 each of 2-, 3- and 4-hop questions. Both methods use five passages and at most 12,000 characters.</p>
      <div class="benchmark-scroll"><table><thead><tr><th scope="col">Method</th><th scope="col">Recall@5</th>
      <th scope="col">Complete@5</th><th scope="col">Median ranking ms</th></tr></thead>
      <tbody>{''.join(rows)}</tbody></table></div>
      <p>Complete@5 change: <strong>{delta['difference_pp']:+.1f} pp</strong> (stratified paired 95% bootstrap interval
      {lo:+.1f} to {hi:+.1f} pp). Shared feature preparation median: {report['median_shared_feature_ms']:.1f} ms.
      Ranking times exclude model initialization, feature preparation, indexing, HTTP and browser.</p>
      <p>Retrieval only, no Gemini calls. The same public development split is used with fresh question IDs;
      passages may overlap with earlier experiments. No generated answer accuracy or abstention improvement is established.</p>
      <a class="doc-secondary" href="/documents">Try Iterative graph in Document Intelligence</a></section>"""


def render_generation_pilot():
    path=ROOT.parent/"results"/"document-generation-reviewed-summary.json"
    if not path.is_file():
        return ""
    r=json.loads(path.read_text(encoding="utf-8")); n=r["answerable"];u=r["unanswerable"]
    return f"""<section class="panel chart">
      <h2>Adaptive graph · generation pilot</h2>
      <p>Historical {escape(r['model'])} pilot, {n} answerable and {u} matched unanswerable contexts.
      AI-assisted review, not independent human adjudication.</p>
      <div class="benchmark-scroll"><table><thead><tr><th scope="col">Metric</th><th scope="col">Result</th></tr></thead>
      <tbody><tr><th scope="row">Correct final answer</th><td>{r['final_answer_correct_count']}/{n}</td></tr>
      <tr><th scope="row">Fully grounded correct answer</th><td>{r['fully_grounded_correct_count']}/{n}</td></tr>
      <tr><th scope="row">Correct unanswerable abstentions</th><td>{r['correct_unanswerable_abstention_count']}/{u}</td></tr>
      <tr><th scope="row">Claim support</th><td>{100*r['claim_support_rate']:.1f}% of {r['reviewed_claims']} claims</td></tr>
      <tr><th scope="row">Citation support</th><td>{100*r['citation_support_rate']:.1f}% of {r['reviewed_citations']} citations</td></tr></tbody></table></div>
      <p>All cited quotes matched the retrieved text, but some claims were unsupported or uncertain.
      The cohort is small; this is diagnostic evidence, not a reliable population hallucination rate.
      The Iterative pilot below used different question IDs; the two pilots are not a controlled comparison.</p></section>"""


def render_iterative_generation_pilot():
    path=ROOT.parent/"results"/"document-iterative-generation-reviewed-summary.json"
    if not path.is_file():
        return ""
    r=json.loads(path.read_text(encoding="utf-8"))
    n,u=r["answerable"],r["unanswerable"]
    return f"""<section class="panel chart">
      <h2>Iterative graph · generation pilot</h2>
      <p>Historical {escape(r['model'])} run with {n} answerable and {u} unanswerable contexts
      (dataset labels, AI-assisted audit).</p>
      <div class="benchmark-scroll"><table><thead><tr><th scope="col">Metric</th><th scope="col">Result</th></tr></thead>
      <tbody><tr><th scope="row">Answerable contexts answered</th><td>0/{n}</td></tr>
      <tr><th scope="row">Unanswerable contexts abstained</th><td>{r['correct_unanswerable_abstention_count']}/{u}</td></tr>
      <tr><th scope="row">Complete@5 on answerable contexts</th><td>{r['retrieval_complete_count']}/{n}</td></tr>
      <tr><th scope="row">Provider requests</th><td>{r['total_attempted_calls']} (no provider errors)</td></tr>
      <tr><th scope="row">Claim/citation support</th><td>Not measurable (no answers)</td></tr></tbody></table></div>
      <p>All 12 contexts abstained. This is a coverage failure, not evidence of hallucination reduction.
      Early rejection causes were not recorded. Some dataset labels are ambiguous. The original
      Adaptive pilot used different questions. See the completed fixed-context diagnostic below.</p></section>"""


def render_generation_diagnostic():
    path=ROOT.parent/"results"/"document-generation-diagnostic-reviewed-summary.json"
    if not path.is_file():return ""
    r=json.loads(path.read_text(encoding="utf-8"));rows=[]
    for label,key in (("Original retrieved evidence","replay_retrieved"),("Annotated gold evidence","annotated_gold_oracle")):
        g=r["groups"][key];n=g["contexts"]
        rows.append(f"<tr><th scope='row'>{label}</th><td>{g['answered']}/{n}</td><td>{g['correct']}/{n}</td><td>{g['fully_grounded']}/{n}</td></tr>")
    return f"""<section class="panel chart">
      <h2>Generation failure diagnostic</h2>
      <p>Same six previously label-answerable questions under two supplied contexts; {r['provider_calls']} successful provider calls. AI-assisted source review.</p>
      <div class="benchmark-scroll"><table><thead><tr><th scope="col">Evidence input</th><th scope="col">Answered</th><th scope="col">Label-correct</th><th scope="col">Fully grounded</th></tr></thead>
      <tbody>{''.join(rows)}</tbody></table></div>
      <p>Of ten abstentions, {r['local_validation_rejections']} stopped at local validation, {r['model_abstentions']} at model abstention and {r['semantic_review_rejections']} at semantic review. Three source/reference pairs have substantive gaps; a local rejection is not necessarily incorrect.</p>
      <p><strong>Span-verified graph</strong> uses the same iterative retrieval and strict verifier, but reconstructs quotations from selected exact source spans rather than model-copied text. See the completed paired generation review below.</p>
      <a class="doc-secondary" href="/documents">Try Span-verified graph</a></section>"""


def render_span_paired_review():
    path=ROOT.parent/"results"/"document-generation-span-paired-reviewed-summary.json"
    if not path.is_file(): return ""
    r=json.loads(path.read_text(encoding="utf-8"))
    a,b=(r["groups"][m] for m in ("Iterative graph","Span-verified graph"))
    def count(g,metric,denom):
        return f"{round(g[metric]*g[denom])}/{g[denom]}"
    rows=[]
    for label,metric,denom in (
        ("Label-correct answer","strict_correct_all_answerable","answerable"),
        ("Fully grounded correct answer","fully_grounded_correct_rate","answerable"),
        ("Correct unanswerable abstention","correct_unanswerable_abstention_rate","unanswerable"),
        ("Supported claims","claim_support_rate","reviewed_claims"),
        ("Individually supported citations","citation_support_rate","reviewed_citations"),
    ):
        rows.append(f"<tr><th scope='row'>{label}</th><td>{count(a,metric,denom)}</td><td>{count(b,metric,denom)}</td></tr>")
    return f"""<section class="panel chart">
      <h2>Paired generation · source-span verification</h2>
      <p>24 completed jobs, identical 12 supplied contexts per method (six answerable, six unanswerable), same {escape(r['model'])} model. AI-assisted source review, not independent human grading or end-to-end retrieval accuracy.</p>
      <div class="benchmark-scroll"><table><thead><tr><th scope="col">Metric</th><th scope="col">Iterative graph</th><th scope="col">Span-verified graph</th></tr></thead>
      <tbody>{''.join(rows)}</tbody></table></div>
      <p>Span selection increased label-correct coverage, but not fully grounded correctness. All 19 citations match the source text exactly; individual semantic support is a separate test. One Span answer omitted a required named relationship in an unanswerable context.</p>
      <p>30 provider attempts (29 successful; one quota error resumed). Mixed pacing prevents a fair wall-clock comparison. The later app-only named-reference gate catches that observed failure in offline replay, but has not been independently evaluated.</p>
      <p>Source-backed paths remain the reliable demonstration for supported relation patterns. Span generation is experimental and opt-in.</p></section>"""


def render_benchmarks():
    rows = [('Graph + text', 81.0, 90.15), ('TF-IDF', 69.6, 84.25), ('MiniLM (quantized)', 67.1, 82.6)]
    charts = ''
    for i, label in enumerate(['Complete@5', 'Recall@5'], 1):
        bars = ''.join(f'<div class="row">{row[0]}<b>{row[i]:.2f}%</b></div>'
                       f'<div class="track"><div style="width:{row[i]}%"></div></div>' for row in rows)
        charts += f'<div class="panel chart"><h2>{label}</h2>{bars}</div>'
    return shell(f"""<div class="label">HotpotQA / Distractor split / Seed 43</div>
      <h1>Benchmark Lab</h1><p>1,000 held-out questions · Five passages per question · Same candidate pool</p>
      <div class="insight"><h2>+11.4 percentage points</h2><p>Graph reranking found every required source for 810 questions. TF-IDF did so for 696.</p></div>
      <div class="charts">{charts}</div>
      {render_link_audit()}
      {render_iterative_audit()}
      {render_generation_pilot()}
      {render_iterative_generation_pilot()}
      {render_generation_diagnostic()}
      {render_span_paired_review()}
      {render_adaptive_audit()}
      {render_document_audit()}
      {render_musique_upgrade()}
      {render_musique_benchmark()}
      <div class="panel chart"><h2>Interactive retrieval experiment</h2>
      <p>Compare Graph + text with TF-IDF on the same six fictional reports. Inspect source coverage, graph paths and a deliberately unanswerable example.</p>
      <a class="doc-secondary" href="/samples">Open sample reports →</a></div>
      <div class="panel chart"><h2>How to read the results</h2>
      <p>Complete@5 counts questions with all required sources in the first five results. Recall@5 averages the fraction of required sources retrieved per question.</p>
      <p>This experiment links candidate paragraphs by title mentions. The interactive demo uses a separate hand-authored graph. Neither metric measures generated answer accuracy.</p>
      </div>""", 'Benchmarks')


def render_documents():
    return shell((ROOT / "documents.html").read_text(encoding="utf-8"), "Documents")
