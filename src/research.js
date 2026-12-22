// Session-only public research. No private index or generation credentials.
const wiki = "https://en.wikipedia.org";
const dataSite = "https://www.wikidata.org";
const tokens = (text) =>
  [...new Set(text.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [])].filter(
    (w) =>
      !/^(?:a|an|the|of|in|be|on|at|to|is|it|or|are|for|and|with|was|were|can|do|does|did|who|what|when|please|me|about|tell|how|where|which|why|explain|describe)$/i.test(
        w,
      ),
  );
function subject(q) {
  const clean = q.trim().replace(/[?.!]+$/, "");
  const planned = planQuery(clean);
  if (planned) return planned.topic;
  const target =
    clean.match(
      /^(?:(?:what|who) (?:is|was) (?:the )?(?:capital|founder|author|population|director|creator) of|who (?:founded|wrote|invented|discovered)) (.+)$/i,
    ) ||
    clean.match(
      /^(?:when|where) (?:was|is) (.+?) (?:born|founded|located|invented)$/i,
    );
  if (target) return target[1];
  return (
    clean
      .replace(
        /^(?:please )?(?:tell me about|who (?:is|was)|what (?:is|was)|define|describe|explain|how (?:does|do|did)|where (?:is|was))\s+/i,
        "",
      )
      .replace(/\s+work$/i, "")
      .replace(/^(?:a|an|the) /i, "")
      .trim() || clean
  );
}
function relevance(text, words) {
  const bag = new Set(tokens(text));
  return words.filter((w) => bag.has(w)).length;
}
function cues(text) {
  return tokens(
    text
      .replace(/\bborn\b/gi, "born birth")
      .replace(/\bfounded\b/gi, "founded founded by founder")
      .replace(/\bwrote\b/gi, "wrote author")
      .replace(/\bdied\b/gi, "died death"),
  );
}
// Per-tab cache, bounded by count and time. Never store errors or query history on disk.
const publicCache = new Map();
async function apiCall(site, params, signal) {
  const url = new URL(site + "/w/api.php");
  url.search = new URLSearchParams({ ...params, format: "json", origin: "*" });
  const cached = publicCache.get(url.href);
  if (cached && cached.until > Date.now()) return cached.value;
  const response = await fetch(url, {
    signal,
    credentials: "omit",
    referrerPolicy: "no-referrer",
  });
  if (!response.ok) throw Error("Unavailable");
  const json = await response.json();
  if (json.error) throw Error("API error");
  if (publicCache.size >= 24)
    publicCache.delete(publicCache.keys().next().value);
  publicCache.set(url.href, { until: Date.now() + 300000, value: json });
  return json;
}
// The retrieval explorer defaults to the technical sense only for a bare
// abbreviation or an explicit AI context. Preserve other domain qualifiers.
const aliases = new Map([
  ["RAG", "Retrieval-augmented generation"],
  ["LLM", "Large language model"],
  ["NLP", "Natural language processing"],
  ["HNSW", "Hierarchical navigable small world"],
]);
function resolveTopic(question) {
  const term = subject(question);
  const match = term.match(
    /^([a-z]{2,8})(?: (?:in|for) (?:ai|ml|artificial intelligence|machine learning|nlp|llms?))?$/i,
  );
  const expansion = match && aliases.get(match[1].toUpperCase());
  return expansion || term;
}
function normalize(text) {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim();
}
function selectTopics(term, pages) {
  const key = normalize(term);
  const exact = pages.filter((p) => normalize(p.title) === key);
  if (exact.length)
    return [...exact, ...pages.filter((p) => !exact.includes(p))];
  if (!/^[A-Z]{2,8}$/.test(term)) {
    const terms = tokens(term);
    if (!terms.length) return pages;
    return pages
      .map((page) => {
        const title = relevance(page.title, terms);
        const lead = relevance(page.extract.slice(0, 520), terms);
        return { page, score: 3 * title + lead };
      })
      .filter((row) => row.score > 0)
      .sort((a, b) => b.score - a.score)
      .map((row) => row.page);
  }
  // A fragment such as "do-rag" is not evidence of an acronym expansion.
  return pages.filter((p) => {
    const initials = tokens(p.title.split("(")[0])
      .map((w) => w[0])
      .join("");
    return (
      initials === key ||
      new RegExp("\\b" + term + "\\b").test(p.extract.slice(0, 400))
    );
  });
}
function needsChoice(question, pages) {
  const topic = resolveTopic(question);
  const key = normalize(topic);
  const exact = normalize(pages[0].title) === key;
  if (planQuery(question) && !exact) return true;
  if (pages.length < 2 || aliases.has(subject(question).toUpperCase()))
    return false;
  if (/^[A-Z]{2,8}$/.test(topic) && !exact) return true;
  // Competing senses, for example Mercury (element) and Mercury (planet).
  const senses = pages.filter(
    (p) => normalize(p.title.replace(/\s*\([^)]*\)$/, "")) === key,
  );
  return !exact && senses.length > 1;
}
function bestPassage(question, pages, edges) {
  const page = pages[0];
  const term = resolveTopic(question);
  const definition =
    /^(?:what (?:is|are)|who (?:is|was)|define|tell me about)\s/i.test(
      question,
    ) || question === subject(question);
  const verifiedInitials =
    /^[A-Z]{2,8}$/.test(term) && selectTopics(term, [page]).length > 0;
  if (
    definition &&
    (normalize(page.title) === normalize(term) || verifiedInitials)
  ) {
    const text = page.extract.split(/(?<=[.!?])\s+|\n+/u)[0];
    if (text.length > 25)
      return {
        page,
        text,
        linked: edges.filter((e) =>
          text.toLowerCase().includes(e.name.toLowerCase()),
        ),
      };
  }
  // Keep the passage and graph anchored to the same selected subject.
  return rankPassages(
    term !== subject(question) ? term : question,
    [page],
    edges,
  )[0];
}
async function articles(q, signal) {
  const term = resolveTopic(q);
  const search = async (phrase) => {
    const json = await apiCall(
      wiki,
      {
        action: "query",
        generator: "search",
        gsrsearch: phrase,
        gsrlimit: 4,
        prop: "extracts|pageprops",
        exintro: 1,
        explaintext: 1,
        exlimit: 4,
        ppprop: "wikibase_item|disambiguation",
      },
      signal,
    );
    return Object.values(json.query?.pages || {})
      .filter((p) => p.extract && p.pageprops?.disambiguation === undefined)
      .sort((a, b) => a.index - b.index);
  };
  const pages = await search(term);
  if (pages.length) return selectTopics(term, pages);
  const simpler = tokens(term).join(" ");
  return simpler && simpler !== term
    ? selectTopics(term, await search(simpler))
    : [];
}

// Select distinct item-valued statements. Preserve the property and statement
// IDs so a reader can verify qualifiers, historical dates and references.
// Prefer domain facts over cataloguing, naming and Wikimedia maintenance.
const salient = new Set(
  "P39 P106 P27 P102 P19 P159 P112 P17 P36 P131 P279 P361 P527 P186 P366 P61 P50 P170 P101 P1269 P1376 P921 P880 P2283 P178 P127 P276 P31".split(
    " ",
  ),
);
const metadata = new Set(
  "P910 P935 P1343 P5008 P1889 P1344 P1659 P2354 P6104 P1424 P1151 P7867 P973 P735 P734 P1559 P898 P2093 P2633 P5125 P2184 P1423 P3876 P1792 P1687 P1629".split(
    " ",
  ),
);
function candidates(item, priority) {
  const buckets = [];
  for (const [property, claims] of Object.entries(item.claims || {})) {
    if (metadata.has(property)) continue;
    const values = claims
      .filter(
        (c) =>
          c.rank !== "deprecated" &&
          /^Q\d+$/.test(c.mainsnak?.datavalue?.value?.id),
      )
      .sort(
        (a, b) =>
          Number(b.rank === "preferred") - Number(a.rank === "preferred"),
      )
      .map((c) => ({
        property,
        target: c.mainsnak.datavalue.value.id,
        statement: c.id,
      }));
    if (values.length) buckets.push(values);
  }
  buckets.sort(
    (a, b) =>
      Number(salient.has(b[0].property)) - Number(salient.has(a[0].property)),
  );
  if (priority)
    buckets.sort(
      (a, b) =>
        Number(b[0].property === priority) - Number(a[0].property === priority),
    );
  const result = [];
  for (let round = 0; round < 3; round++) {
    for (const bucket of buckets) if (bucket[round]) result.push(bucket[round]);
  }
  return result.slice(0, 24);
}
function wikidataLoader(signal) {
  const requests = new Map();
  return function load(ids, props) {
    const key = props + ":" + ids;
    if (!requests.has(key))
      requests.set(
        key,
        apiCall(
          dataSite,
          {
            action: "wbgetentities",
            ids,
            props,
            sitefilter: "enwiki",
            languages: "en",
          },
          signal,
        ).then((data) => data.entities),
      );
    return requests.get(key);
  };
}
async function relations(
  page,
  question,
  signal,
  load = wikidataLoader(signal),
) {
  const id = page.pageprops?.wikibase_item;
  if (!/^Q\d+$/.test(id)) return [];
  const property = planQuery(question)?.steps[0];
  const item = (await load(id, "claims"))[id];
  const rows = candidates(item, property);
  if (!rows.length) return [];
  const ids = [...new Set(rows.flatMap((r) => [r.property, r.target]))];
  const entities = await load(ids.join("|"), "labels|sitelinks");
  const words = cues(question).filter((w) => !tokens(page.title).includes(w));
  const labels = (key) => entities[key]?.labels?.en?.value;
  const lead = page.extract.toLowerCase();
  const scored = rows
    .filter((r) => labels(r.property) && labels(r.target) && r.target !== id)
    .map((r) => {
      const label = labels(r.property),
        name = labels(r.target);
      const weight =
        100 * Number(property === r.property) +
        8 * relevance(label + " " + name, words) +
        3 * Number(salient.has(r.property)) +
        2 * Number(lead.includes(name.toLowerCase())) -
        Number(label === "instance of");
      return {
        ...r,
        label,
        name,
        weight,
        title: entities[r.target]?.sitelinks?.enwiki?.title,
      };
    })
    .sort((a, b) => b.weight - a.weight);
  const seen = new Set(),
    chosen = [];
  const props = new Set(),
    repeats = [];
  for (const row of scored) {
    if (props.has(row.property)) repeats.push(row);
    props.add(row.property);
  }
  scored.sort(
    (a, b) => Number(repeats.includes(a)) - Number(repeats.includes(b)),
  );
  for (const edge of scored) {
    if (
      seen.has(edge.target) ||
      /^(Category:|Wikimedia|Template:|List of )/i.test(edge.name) ||
      /category|bibliography|wiki|described by|identifier|maintained by/i.test(
        edge.label,
      )
    )
      continue;
    seen.add(edge.target);
    chosen.push(edge);
    if (chosen.length === 4) break;
  }
  return chosen;
}

// Expand the original query with one-hop labels. Re-rank actual source
// sentences, never concatenate a new factual assertion from unrelated edges.
function rankPassages(question, pages, edges) {
  const words = tokens(question);
  const focus = words.filter((w) => !tokens(pages[0].title).includes(w));
  const pool = [];
  for (const [index, page] of pages.entries()) {
    const sentences = page.extract
      .split(/(?<=[.!?])\s+|\n+/u)
      .filter((s) => s.length > 25);
    for (const [position, text] of sentences.slice(0, 20).entries()) {
      const hits = relevance(text, words);
      const linked = edges.filter((e) =>
        text.toLowerCase().includes(e.name.toLowerCase()),
      );
      const score =
        hits * 3 +
        relevance(text, focus) * 4 +
        Math.min(3, linked.length) * 1.5 +
        (position === 0 ? 2 : 0) +
        (index === 0 ? 2 : 0);
      if (
        hits ||
        (index === 0 && position === 0 && relevance(page.title, words))
      )
        pool.push({ page, text, linked, score });
    }
  }
  return pool.sort((a, b) => b.score - a.score);
}

if (typeof document !== "undefined" && $("#research")) {
  const field = $("textarea"),
    form = $(".search"),
    status = $("#status"),
    results = $("#findings");
  let active,
    dispose,
    generation = 0;
  const make = (tag, text, cls) => {
    const el = document.createElement(tag);
    if (text) el.textContent = text;
    if (cls) el.className = cls;
    return el;
  };
  function link(text, url) {
    const el = make("a", text);
    el.href = url;
    el.rel = "noreferrer";
    el.target = "_blank";
    return el;
  }
  const pageLink = (p) =>
    link(p.title, wiki + "/?curid=" + encodeURIComponent(p.pageid));
  function action(text, fn) {
    const b = make("button", text);
    b.onclick = fn;
    return b;
  }
  function clear() {
    generation++;
    active?.abort();
    dispose?.();
    results.replaceChildren();
    status.textContent = "";
  }
  function mode(publicMode) {
    clear();
    root.dataset.page = publicMode ? "Explorer" : "Samples";
    $("#explorer-title").textContent = publicMode
      ? "Public Graph"
      : "Sample reports";
    $("#research").hidden = $("#disclosure").hidden = !publicMode;
    $("#fixture").hidden = $(".corpus").hidden = publicMode;
    $("#public").setAttribute("aria-pressed", String(publicMode));
    $("#local").setAttribute("aria-pressed", String(!publicMode));
    $(".primary span").textContent = publicMode ? "Research" : "Search";
    field.setAttribute(
      "aria-label",
      publicMode ? "Ask about a public topic" : "Search sample reports",
    );
    field.placeholder = publicMode
      ? "Ask about a public topic"
      : "Search six fictional reports";
    if (publicMode && !$("#lookup") && field.value === field.defaultValue)
      field.value = "";
    field.dispatchEvent(new Event("input"));
    field.focus();
    field.select();
  }
  if (
    location.hash === "#public" ||
    document.documentElement.dataset.page === "Explorer"
  )
    mode(true);
  $("#local").onclick = () => {
    mode(false);
    field.value = field.defaultValue;
    field.dispatchEvent(new Event("input"));
  };
  $("#public").onclick = () => mode(true);
  if ($("#lookup"))
    $("#lookup").onclick = () => {
      mode(true);
      research(field.value);
    };
  all("#research .suggest button").forEach(
    (b) => (b.onclick = () => research(b.textContent)),
  );
  form.addEventListener("submit", (e) => {
    if ($("#research").hidden) return;
    e.preventDefault();
    research(field.value);
  });
  function exportButton(packet) {
    return action("Export evidence", () => {
      const url = URL.createObjectURL(
        new Blob([JSON.stringify(packet, null, 2)], {
          type: "application/json",
        }),
      );
      const a = make("a");
      a.href = url;
      a.download = "graphrag-evidence.json";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  }
  function exploreFields(page, id) {
    const box = make("details", null, "panel excerpt fields"),
      list = make("div", null, "suggest subjects");
    const signal = active.signal;
    box.append(
      make("summary", "Explore more properties of " + page.title),
      list,
    );
    box.ontoggle = async () => {
      if (!box.open || list.childNodes.length) return;
      list.textContent = "Looking up fields…";
      try {
        const load = wikidataLoader(signal);
        const fields = await catalog((await load(id, "claims"))[id], load);
        list.replaceChildren(
          ...fields
            .sort((a, b) => a.label.localeCompare(b.label))
            .map((f) =>
              action(f.label, () =>
                research(f.label + " of " + page.title, [], [page], null, f.id),
              ),
            ),
        );
        if (!fields.length) list.textContent = "No supported fields available.";
      } catch {
        list.textContent = "Could not load properties.";
      }
    };
    results.append(box);
  }

  async function compare(question, request, stamp, signal, picks) {
    const pages = [];
    for (const topic of request.topics) {
      const index = pages.length;
      if (picks[index]) {
        pages.push(picks[index]);
        continue;
      }
      const candidates = await rerankTopics(
        topic,
        await articles(topic, signal),
        signal,
      );
      if (stamp !== generation) return;
      const exact = candidates.find(
        (p) => normalize(p.title) === normalize(resolveTopic(topic)),
      );
      if (!exact) {
        status.textContent = candidates.length
          ? "Choose the article for " + topic
          : "Could not resolve " + topic + ". Try the full name.";
        const choices = make("div", null, "suggest subjects");
        for (const p of candidates)
          choices.append(
            action(p.title, () => research(question, [], [...pages, p])),
          );
        results.append(choices);
        return;
      }
      pages.push(exact);
    }
    const ids = pages.map((p) => p.pageprops?.wikibase_item);
    if (ids.some((id) => !/^Q\d+$/.test(id)) || ids[0] === ids[1]) {
      status.textContent = "Choose two distinct Wikidata entities.";
      return;
    }
    const load = wikidataLoader(signal);
    const fields = await sharedProperties(pages, load);
    if (stamp !== generation) return;
    status.textContent = "";
    const box = make("div", null, "panel excerpt fields"),
      select = make("select"),
      cards = make("div", null, "pair");
    select.setAttribute("aria-label", "Shared property");
    select.append(new Option("Choose a shared property", ""));
    for (const f of fields.sort((a, b) => a.label.localeCompare(b.label)))
      select.append(new Option(f.label, f.id));
    box.append(
      make("h2", pages.map((p) => p.title).join(" vs ")),
      select,
      make(
        "p",
        "Check observation dates, units and source qualifiers before comparing values.",
      ),
    );
    results.append(box, cards);
    let revision = 0;
    select.onchange = async () => {
      const turn = ++revision;
      const field = fields.find((f) => f.id === select.value);
      cards.replaceChildren();
      if (!field) return;
      cards.textContent = "Checking statements…";
      try {
        const answers = await Promise.all(
          pages.map(async (p, i) => {
            const targets = await readValues(records[ids[i]], field.id, load);
            return {
              article: p.title,
              property: field.id,
              label: field.label,
              targets,
              source: dataSite + "/wiki/" + ids[i] + "#" + field.id,
            };
          }),
        );
        if (turn !== revision || stamp !== generation) return;
        cards.replaceChildren();
        answers.forEach((a, i) => {
          const card = make("div", null, "panel excerpt");
          card.append(
            pageLink(pages[i]),
            make(
              "h2",
              a.targets.map((t) => t.text).join(", ") || "No supported value",
            ),
            link("Check source ↗", a.source),
          );
          cards.append(card);
        });
        cards.append(
          exportButton({
            question,
            retrievedAt: new Date().toISOString(),
            answers,
          }),
        );
      } catch {
        if (turn === revision)
          cards.textContent = "Could not verify both records.";
      }
    };
    const records = await load(ids.join("|"), "claims");
    const exact = fields.find(
      (f) => normalize(f.label) === normalize(request.property || ""),
    );
    if (exact) {
      select.value = exact.id;
      await select.onchange();
    } else if (!fields.length || request.property)
      box.append(
        make(
          "p",
          fields.length
            ? "No exact shared field matched. Select one above."
            : "No supported fields in common.",
        ),
      );
  }

  function renderNewsPanel(news) {
    const panel = make("div", null, "panel excerpt briefing newsBrief");
    panel.append(
      make("div", "Dated reporting", "label"),
      make("h2", "Reporting about " + news.topic),
    );
    if (news.unavailable) {
      panel.append(
        make(
          "p",
          "The news sources could not be reached. Retry, or provide the event name and approximate date. No event claim can be verified.",
          "notice",
        ),
      );
      results.append(panel);
      return;
    }
    panel.append(
      make(
        "p",
        news.from_date +
          " to " +
          news.to_date +
          " · Checked " +
          new Date(news.checked_at).toLocaleString(),
        "foot",
      ),
    );
    if (!news.events.length && !news.headlines.length) {
      panel.append(
        make("h3", "Insufficient event evidence"),
        make(
          "p",
          "No matching dated report was found for this topic. Check the spelling or specify the incident more precisely. An unrelated biography cannot establish what happened.",
          "notice",
        ),
      );
    }
    if (news.events.length) {
      panel.append(make("h3", "Reported developments"));
      for (const event of news.events) {
        const item = make("article", null, "briefSection");
        item.append(
          make("div", event.date + " · Wikipedia current events", "label"),
          make("p", event.text),
        );
        const refs = make("div", null, "briefRefs");
        refs.append(link("Calendar entry", event.portal));
        for (const source of event.sources)
          refs.append(link(source.label, source.url));
        item.append(refs);
        panel.append(item);
      }
      panel.append(
        make(
          "p",
          "Event descriptions are from Wikipedia’s dated calendar. The links identify its cited reports; the engine does not independently verify the publishers’ full articles.",
          "foot",
        ),
      );
    }
    if (news.headlines.length) {
      if (!news.events.length)
        panel.append(
          make(
            "p",
            "Only matching headlines were retrieved. There is not enough event text to explain what happened in detail.",
            "notice",
          ),
        );
      panel.append(make("h3", "Reporting leads"));
      for (const headline of news.headlines) {
        const item = make("article", null, "briefSection");
        item.append(
          link(headline.title, headline.url),
          make(
            "p",
            headline.publisher +
              " · Indexed " +
              headline.indexed_at.slice(0, 10),
            "foot",
          ),
        );
        panel.append(item);
      }
      panel.append(
        make(
          "p",
          "GDELT search results are headlines and indexing dates; read the reports for full details.",
          "foot",
        ),
      );
    }
    panel.append(
      make(
        "p",
        "Coverage: Wikipedia current-events calendar " +
          news.portal_days_checked +
          "/" +
          Math.min(7, news.window_days) +
          " recent days · Older calendar search " +
          (news.window_days <= 7
            ? "not requested"
            : news.archive_searched
              ? news.archive_days_checked + " older candidate days checked"
              : "unavailable") +
          " · GDELT " +
          (news.gdelt_available ? "queried" : "unavailable") +
          ".",
        "foot",
      ),
    );
    results.append(panel);
  }

  function renderNewsGraph(graph, title = "News evidence graph", disclosure = "Links show how a dated record or headline was retrieved and which publisher it cites. They do not establish independent verification.") {
    if (!graph.edges.length) return;
    const panel = make("div", null, "panel publicPanel");
    panel.append(make("h2", title, "head"));
    const canvas = make("div");
    canvas.id = "publicCanvas";
    const plot = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    plot.id = "publicPlot";
    plot.setAttribute("aria-label", title);
    const controls = make("div", null, "controls");
    for (const [cls, label, glyph] of [
      ["plus", "Zoom in", "+"],
      ["minus", "Zoom out", "−"],
      ["fit", "Fit graph", "⌖"],
    ]) {
      const b = make("button", glyph, cls);
      b.setAttribute("aria-label", label);
      controls.append(b);
    }
    canvas.append(plot, controls);
    const selection = make("div", null, "selection");
    panel.append(
      canvas,
      selection,
      make(
        "p",
        disclosure,
        "foot",
      ),
    );
    results.append(panel);
    const labels = new Map(graph.nodes.map((n) => [n.id, n.label]));
    const layout = graph.nodes.map((n, i) =>
      n.id === "query"
        ? [0, 0]
        : [320 * (n.id.includes("-source-") || /^C\d+$/.test(n.id) ? 2 : 1), (i - 1) * 190],
    );
    function inspect(key) {
      const node = graph.nodes.find((n) => n.id === key);
      selection.replaceChildren(node.label);
      if (node.url) selection.append(" ", link("Open evidence", node.url));
    }
    dispose = draw(
      graph.nodes.map((n) => n.id),
      graph.edges.map((e) => ({ ends: [e.from, e.to], label: e.label })),
      { plot, labels, layout, inspect, controls, chain: true },
    );
    inspect("query");
  }

  function renderBriefPanel(detail) {
    const panel = make("div", null, "panel excerpt briefing");
    panel.append(
      make(
        "div",
        detail.kind === "news"
          ? "Encyclopedia context · Wikipedia"
          : "Detailed briefing · Wikipedia excerpts",
        "label",
      ),
      make("h2", detail.article),
    );
    for (const block of detail.blocks) {
      const section = make("section", null, "briefSection");
      section.append(
        make("h3", block.heading),
        make("p", block.text),
        link("Read source section ↗", block.source),
      );
      panel.append(section);
    }
    if (!detail.blocks.length)
      panel.append(make("p", "Could not find enough article context."));
    panel.append(
      make(
        "p",
        detail.kind === "news"
          ? "Background excerpts are separate from dated reporting. Check cited sources before accepting recent claims."
          : "Selected passages are quoted from the article and grouped by its own sections. Review the linked source for the full context.",
        "foot",
      ),
    );
    if (detail.limited)
      panel.append(
        make(
          "p",
          "Only a limited extract was available for this article.",
          "foot",
        ),
      );
    if (detail.revision)
      panel.append(
        make(
          "p",
          "Wikipedia contributors · CC BY-SA 4.0 · revision " + detail.revision,
          "foot",
        ),
      );
    results.append(panel);
  }

  async function webResearch(question, intent, stamp, signal, progress) {
    const tavily = $("#web-tavily-key"), gemini = $("#web-gemini-key");
    if (!tavily.value.trim()) {
      $("#web-options").open = true;
      status.textContent = "Enter your Tavily key to enable live web research, or uncheck the option.";
      tavily.focus();
      return;
    }
    const payload = {
      question,
      tavily_key: tavily.value.trim(),
      gemini_key: gemini.value.trim(),
      window_days: intent?.kind === "news" ? intent.windowDays : null,
    };
    tavily.value = gemini.value = "";
    $("#web-enabled").checked = false;
    progress("Searching the live web and checking cited evidence…");
    const response = await fetch("/public/web", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload), signal, cache: "no-store",
    });
    payload.tavily_key = payload.gemini_key = "";
    if (stamp !== generation) return;
    const packet = await response.json();
    if (!response.ok) {
      status.textContent = packet.detail || "Live web research unavailable.";
      return;
    }
    status.textContent = "";
    const panel = make("section", null, "panel excerpt briefing");
    panel.append(make("div", "Live web research · " + packet.as_of, "label"));
    const answered = packet.status === "answered" && packet.claims.length;
    panel.append(make("h2", answered ? "Source-cited research briefing" :
      packet.status === "retrieved" ? "Retrieved evidence · no generated answer" :
      "Insufficient evidence for a verified answer"));
    if (packet.window_days) panel.append(make("p", "Estimated publication/update window: last " + packet.window_days + " days.", "foot"));
    if (answered) {
      for (const claim of packet.claims) {
        const section = make("section", null, "briefSection");
        section.append(make("p", claim.text));
        for (const citation of claim.citations) {
          const source = packet.evidence.find(p => p.id === citation.id);
          if (!source) continue;
          const proof = make("details");
          proof.append(make("summary", "[" + citation.id + "] " + source.title),
            make("p", citation.quote), link("Open source", source.url));
          section.append(proof);
        }
        panel.append(section);
      }
      panel.append(make("p", "Exact cited excerpts and a second model review passed. The review is not independent fact-checking; sources may be inaccurate.", "foot"));
    } else {
      panel.append(make("p", packet.status === "retrieved" ?
        "Inspect the article passages below. Add a Gemini key on your next request for generated synthesis." :
        "The available sources did not support a checked answer. No biography or guessed event has been substituted."));
    }
    if (packet.ambiguous) panel.append(make("p", "The query planner found an ambiguous topic. Specify the event, entity, or intended meaning and try again.", "foot"));
    if (packet.unmatched_terms.length) panel.append(make("p", "Unmatched query terms: " + packet.unmatched_terms.join(", ") + ". Exact-term coverage is a diagnostic, not proof of relevance. Clarify ambiguous wording if needed.", "foot"));
    const trace = make("details");
    trace.append(make("summary", "Research trace"), make("p", "Queries: " + packet.queries.join(" · ")),
      make("p", packet.steps.map(s => s.stage + ": " + s.status).join(" · ")),
      make("p", packet.retrieval_policy === "dense_graph" ? "Semantic-first MiniLM + bounded bridge expansion" :
        packet.retrieval_policy === "dense" ? "Semantic-first MiniLM ranking" :
        packet.semantic_matching ? "MiniLM + lexical + passage graph ranking" : "Lexical + passage graph ranking (neural matcher unavailable)"));
    if (Number.isInteger(packet.candidate_count)) trace.append(make("p", "Candidate passages: " + packet.candidate_count));
    panel.append(trace);
    results.append(panel);
    renderNewsGraph(packet.graph, "Web evidence graph",
      "Retrieved passages, literal title mentions, shared terms, and exact claim citations. Passage links are retrieval signals, not verified entity relationships.");
    const evidencePanel = make("section", null, "panel excerpt");
    evidencePanel.append(make("h2", "Retrieved excerpts"));
    for (const p of packet.evidence) {
      const item = make("section", null, "briefSection");
      item.append(make("h3", "[" + p.id + "] " + p.title),
        make("p", "Provider-estimated publication/update date: " + (p.published_date || "not supplied"), "foot"),
        make("p", p.text), link("Read original source", p.url));
      evidencePanel.append(item);
    }
    if (!packet.evidence.length) evidencePanel.append(make("p", "No qualifying article text was retrieved."));
    if (packet.leads.length) {
      evidencePanel.append(make("h3", "Unverified search leads"));
      for (const lead of packet.leads) {
        const p = make("p");
        p.append(link(lead.title, lead.url), " · " + lead.reason);
        evidencePanel.append(p);
      }
    }
    results.append(evidencePanel, exportButton(packet));
  }

  async function research(
    question,
    trail = [],
    selected = null,
    expectedId = null,
    choice = null,
    backgroundOnly = false,
    newsWindowOverride = null,
  ) {
    clear();
    question = question.trim();
    if (!question) return;
    field.value = question;
    field.dispatchEvent(new Event("input"));
    const stamp = generation;
    const controller = new AbortController();
    active = controller;
    const timer = setTimeout(() => controller.abort(), 75000);
    const started = performance.now();
    function progress(label) {
      status.replaceChildren(
        label + " ",
        action("Cancel", () => {
          clear();
          status.textContent = "Search cancelled.";
        }),
      );
    }
    const usingWeb = !backgroundOnly && !trail.length && !choice && $("#web-enabled")?.checked;
    progress("Finding Wikipedia articles…");
    try {
      const intent = backgroundOnly
        ? { kind: "overview", topic: question.replace(/^Explain\s+/i, "") }
        : briefingIntent(question);
      if (usingWeb) {
        return await webResearch(question, intent, stamp, controller.signal, progress);
      }
      if (intent?.kind === "news") {
        status.textContent = "This is a dated event question. Enable Live web research above and enter a Tavily key (and optionally Gemini) to retrieve a source-cited briefing. No unrelated biography will be substituted.";
        $("#web-options").open = true;
        $("#web-enabled").checked = true;
        return;
      }
      const comparison =
        !choice && !trail.length && comparisonRequest(question);
      if (comparison)
        return await compare(
          question,
          comparison,
          stamp,
          controller.signal,
          selected || [],
        );
      const briefRequest = choice ? null : intent;
      const route = choice ? null : sourceIntent(question);
      const plan = choice || briefRequest ? null : planQuery(question);
      let discovery = choice
        ? {
            topic: selected[0].title,
            phrase: question,
            steps: discoverQuestion(question)?.steps || [],
          }
        : !plan &&
            !briefRequest &&
            !trail.length &&
            (!route || (route === "unsupported" && /^how many/i.test(question)))
          ? discoverQuestion(question)
          : null;
      const searchTerm =
        discovery?.topic ||
        (briefRequest ? contextTopic(briefRequest) : question);
      if ((route === "unsupported" && !discovery) || plan?.unsupported) {
        status.textContent = plan?.unsupported
          ? "Please split this path into shorter questions."
          : "I can’t verify this count or ranking from the available sources. Try a more specific topic or a dated primary source.";
        return;
      }
      if (route && !discovery) {
        status.textContent = "This question needs an authoritative, current source. Enable Live web research to look for evidence; no number or ranking will be guessed.";
        $("#web-options").open = true;
        $("#web-enabled").checked = true;
        return;
      }
      const suggestion =
        !briefRequest && !discovery && !selected && !trail.length
          ? suggestIntent(question, controller.signal).catch(() => null)
          : null;
      let pages = selected;
      if (!pages) {
        const found = await articles(searchTerm, controller.signal);
        pages = await rerankTopics(searchTerm, found, controller.signal);
      }
      const rewrite = await suggestion;
      if (stamp !== generation) return;
      if (rewrite) {
        status.textContent = "Does this interpretation match your question?";
        results.append(action(rewrite, () => research(rewrite)));
        if (pages.length)
          results.append(
            action("Show related articles", () =>
              research(question, [], pages),
            ),
          );
        return;
      }
      if (expectedId) {
        const index = pages.findIndex(
          (p) => p.pageprops?.wikibase_item === expectedId,
        );
        if (index < 0) {
          if (stamp === generation)
            status.textContent =
              "The linked entity could not be confirmed. Search by its full name.";
          return;
        }
        pages.unshift(...pages.splice(index, 1));
      } else if (trail.length && !selected) {
        const match = pages.findIndex((p) => p.title === question);
        if (match < 0) {
          if (stamp === generation)
            status.textContent =
              "Could not confirm the linked article. Search by its title instead.";
          return;
        }
        pages.unshift(...pages.splice(match, 1));
      }
      if (stamp !== generation) return;
      if (!pages.length) {
        status.textContent =
          "No matching article. Try naming a person, place or concept in English.";
        return;
      }
      const uncertain =
        (discovery ||
          briefRequest?.kind === "event" ||
          pages[0].semantic < 0.4) &&
        normalize(pages[0].title) !== normalize(resolveTopic(searchTerm));
      if (
        !selected &&
        !trail.length &&
        (uncertain || needsChoice(searchTerm, pages))
      ) {
        status.textContent =
          briefRequest?.kind === "event"
            ? "Select the event you meant. Related subjects alone do not establish what happened."
            : "Choose the subject you meant before building its graph.";
        const choices = make("div", null, "suggest subjects");
        for (const p of pages)
          choices.append(
            action(p.title, () =>
              research(question, trail, [
                p,
                ...pages.filter((other) => other !== p),
              ]),
            ),
          );
        results.append(choices);
        return;
      }
      progress(
        briefRequest
          ? "Gathering article sections and source evidence…"
          : plan
            ? "Verifying " + plan.steps.length + " relationship(s)…"
            : "Checking article relevance and graph evidence…",
      );
      const load = wikidataLoader(controller.signal);
      if (!briefRequest && !plan && !discovery && !trail.length)
        discovery = inferField(question, pages[0].title);
      const [graph, trace, detailResult] = await Promise.allSettled([
        relations(pages[0], question, controller.signal, load),
        discovery
          ? discoveredFacts(
              discovery,
              pages[0],
              load,
              controller.signal,
              choice,
            )
          : traceFacts(plan, pages[0], load),
        briefRequest
          ? articleBrief(question, briefRequest, pages[0], controller.signal)
          : null,
      ]);
      const failed = graph.status === "rejected";
      const edges = failed ? [] : graph.value;
      const facts =
        trace.status === "fulfilled"
          ? trace.value
          : {
              complete: false,
              path: [],
              message: "Could not verify this fact. Retry or check the source.",
            };
      if (stamp !== generation) return;
      const detail =
        detailResult.status === "fulfilled" ? detailResult.value : null;
      const passage = (detail?.blocks?.length || briefRequest?.kind === "event")
        ? null
        : await supportedPassage(question, pages[0], edges, controller.signal);
      if (stamp !== generation) return;
      results.replaceChildren();
      status.textContent = failed
        ? "Graph unavailable. Check the evidence below."
        : edges.length || facts?.complete
          ? ""
          : "No usable Wikidata links for this article.";
      render(
        question,
        pages,
        edges,
        trail,
        facts,
        Math.round(performance.now() - started),
        passage,
        detail,
      );
    } catch {
      if (stamp !== generation) return;
      if (usingWeb) {
        status.textContent = "Live web research was unavailable. Enable it and re-enter your keys to retry; no alternative answer was generated.";
        return;
      }
      status.replaceChildren(
        "Could not verify the source. ",
        action("Retry", () => research(question, trail)),
      );
    } finally {
      clearTimeout(timer);
    }
  }

  function renderRecord(question, route, record, elapsed) {
    const wealth = route === "wealth";
    const title = wealth ? "Forbes wealth ranking" : "IIT (BHU) Varanasi";
    const date =
      new Date(record.asOf).toISOString().slice(0, 16).replace("T", " ") +
      " UTC";
    const answer = wealth
      ? record.leader
      : record.items.length + " engineering departments";
    const relation = wealth ? "ranked first" : "lists";
    const note =
      (record.snapshot ? "Saved source · " : "Source checked · ") + date;
    if (record.stale) {
      status.replaceChildren(
        "I can’t verify a current answer. The latest available record is dated " +
          date +
          ". ",
        link("Check the original source", record.source),
      );
      return;
    }
    const facts = {
      complete: true,
      answer,
      path: [
        {
          id: route,
          name: title,
          property: route,
          relation,
          source: record.source,
          targets: [{ text: answer, id: "answer" }],
        },
      ],
    };
    const page = {
      title,
      pageprops: { wikibase_item: route },
      record,
      note,
      extract: wealth
        ? "Forbes listed " +
          answer +
          " first at the stated time. Wealth rankings can change during the day."
        : record.items.join(" · "),
    };
    render(question, [page], [], [], facts, elapsed, null);
  }

  function render(
    question,
    pages,
    edges,
    trail,
    facts,
    elapsed,
    top,
    detail = null,
    news = null,
  ) {
    const page = pages[0],
      id = page.pageprops?.wikibase_item;
    const options = make("div", null, "suggest subjects");
    options.append("Article");
    pages.forEach((p, i) => {
      const b = action(p.title, () =>
        research(question, trail, [p, ...pages.filter((other) => other !== p)]),
      );
      b.setAttribute("aria-pressed", String(i === 0));
      options.append(b);
    });
    if (resolveTopic(question) !== subject(question)) {
      results.append(
        make(
          "p",
          "Interpreted “" +
            subject(question) +
            "” as “" +
            resolveTopic(question) +
            "”. Add a field or use the full name for another meaning.",
          "trail",
        ),
      );
    }
    if (news) renderNewsPanel(news);
    if (!page.record) results.append(options);
    if (detail) renderBriefPanel(detail);
    if (!page.record)
      results.append(
        make(
          "p",
          page.semantic !== undefined
            ? "MiniLM · semantic article matching"
            : "Semantic scoring unavailable · text matches only",
          "foot",
        ),
      );
    if (trail.length)
      results.append(
        make("p", trail.join(" → ") + " → " + page.title, "trail"),
      );
    const intent = cues(question).filter(
      (w) => !tokens(page.title).includes(w),
    );
    const direct = edges.find((edge) => relevance(edge.label, intent) > 0);
    if (facts) {
      const panel = make("div", null, "panel excerpt answerPath");
      panel.append(
        make(
          "div",
          page.record
            ? page.note
            : facts.complete
              ? "Wikidata · " +
                facts.path.length +
                " step" +
                (facts.path.length === 1 ? "" : "s")
              : "Incomplete evidence",
          "label",
        ),
        make("h2", facts.answer || facts.message),
      );
      if (facts.options?.length) {
        const picks = make("div", null, "suggest subjects");
        for (const f of facts.options)
          picks.append(
            action(f.label, () => research(question, trail, pages, null, f.id)),
          );
        panel.append(picks);
      }
      for (const step of facts.path) {
        const line = make("div", null, "step");
        line.append(
          link(step.name, page.record?.source || dataSite + "/wiki/" + step.id),
          make("span", step.relation + " →"),
          make("b", step.targets.map((t) => t.text).join(", ")),
          link("Check source ↗", step.source),
        );
        panel.append(line);
      }
      if (
        !facts.complete &&
        planQuery(question)?.steps.length === 2 &&
        facts.path.length === 1 &&
        facts.path[0].targets.length > 1
      ) {
        const choices = make("div", null, "suggest subjects");
        const next = planQuery(question).steps[1];
        for (const target of facts.path[0].targets) {
          const followUp = predicates[next] + " of " + target.text;
          choices.append(
            action("Continue with " + target.text, () =>
              research(
                followUp,
                [page.title, facts.path[0].relation],
                null,
                target.id,
              ),
            ),
          );
        }
        panel.append(choices);
      }
      if (page.record?.items) {
        const breakdown = make("details");
        breakdown.append(
          make("summary", "Show departments counted in the official directory"),
        );
        const numbered = make("ol");
        for (const department of page.record.items)
          numbered.append(make("li", department));
        breakdown.append(numbered);
        panel.append(breakdown);
      } else if (page.record) panel.append(make("p", page.extract));
      results.append(panel);
    }
    if (!page.record && /^Q\d+$/.test(id)) exploreFields(page, id);
    const overviewQuestion =
      /^(?:what (?:is|are)|who (?:is|was)|define|explain|tell me about|describe)\b/i.test(
        question,
      ) ||
      (subject(question) === question && !question.endsWith("?"));
    if (!detail && !facts && !overviewQuestion) {
      results.append(
        make(
          "p",
          "No verified direct answer. The following material is related context only.",
          "notice",
        ),
      );
    }
    if (!facts && direct && top && overviewQuestion) {
      const fact = make("div", null, "panel excerpt");
      fact.append(
        make("div", "Matching relationship · Wikidata", "label"),
        make("p", page.title + " → " + direct.label + " → " + direct.name),
        link(
          "Check statement and dates",
          dataSite + "/wiki/" + id + "#" + direct.property,
        ),
      );
      results.append(fact);
    }

    const insight = make("div", null, "panel excerpt");
    insight.append(
      make(
        "div",
        facts ? "Background · Wikipedia" : "Related passage · Wikipedia",
        "label",
      ),
    );
    if (top) {
      insight.append(make("p", top.text), pageLink(top.page));
      if (top.linked.length)
        insight.append(
          make(
            "p",
            "Graph matches · " + top.linked.map((e) => e.name).join(", "),
            "foot",
          ),
        );
    } else
      insight.append(
        make("p", "Insufficient matching evidence to answer this question."),
      );
    if (!detail && !page.record && (!facts || (facts.complete && top))) {
      results.append(insight);
      if (!facts && top)
        results.append(
          action("Read detailed briefing", () =>
            research("Explain " + page.title, [], pages),
          ),
        );
    }
    edges = visibleGraph(id, page.title, edges, facts);
    const chain = edges.some((e) => e.from !== id);
    const packet = {
      question,
      retrievedAt: new Date().toISOString(),
      article: page.title,
      source: page.record?.source || pageLink(page).href,
      record: page.record,
      semanticScore: page.semantic,
      passage: top?.text || null,
      briefing: detail,
      news,
      facts,
      trail,
      graph: edges.map((e) => ({
        source: e.from,
        property: e.property,
        relation: e.label,
        target: e.target,
        name: e.name,
        statement: e.statement,
      })),
      attribution: page.record
        ? page.title
        : "Wikipedia contributors (CC BY-SA 4.0), Wikidata (CC0)",
    };
    const tools = make("div", null, "row reportTools");
    tools.append(
      make(
        "span",
        (page.record ? "1 source · " : pages.length + " articles · ") +
          edges.length +
          " visible links · " +
          (elapsed / 1000).toFixed(1) +
          " s",
      ),
      exportButton(packet),
    );
    results.append(tools);
    const work = make("div", null, "work");
    const panel = make("div", null, "panel publicPanel");
    const list = make("div", null, "panel statements");
    list.append(
      make(
        "h2",
        page.record ? "Source evidence" : "Wikidata statements",
        "head",
      ),
    );
    if (edges.length) {
      panel.innerHTML =
        '<div class="row head"><h2>Knowledge graph</h2><button class="wide">Expand</button></div><div id="publicCanvas"><svg id="publicPlot" aria-label="Public topic graph"></svg><div class="controls"><button class="plus" aria-label="Zoom in">+</button><button class="minus" aria-label="Zoom out">−</button><button class="fit" aria-label="Fit graph">⌖</button></div></div><div class="selection"></div>';
      work.append(panel, list);
      results.append(work);
      const plot = $("#publicPlot");
      const labels = new Map([
        [id, page.title],
        ...edges.map((e) => [e.target, e.name]),
      ]);
      const inspect = (key) => {
        const entry = edges.find((e) => e.target === key);
        const box = panel.querySelector(".selection");
        for (const node of plot.querySelectorAll(".node"))
          node.setAttribute("aria-pressed", String(node.dataset.name === key));
        for (const card of list.querySelectorAll("article"))
          card.classList.toggle("chosen", card.dataset.key === key);
        box.replaceChildren(
          entry
            ? entry.subject + " → " + entry.label + " → " + entry.name
            : "Select a node to see its source or continue exploring.",
        );
        if (entry) {
          box.append(
            " ",
            link(
              "Source",
              page.record?.source ||
                dataSite + "/wiki/" + entry.from + "#" + entry.property,
            ),
          );
          if (entry.title)
            box.append(
              " ",
              action("Explore " + entry.name, () =>
                research(
                  entry.title,
                  [...trail, page.title, entry.label].slice(-8),
                ),
              ),
            );
        }
      };
      for (const e of edges) {
        const card = make("article");
        card.dataset.key = e.target;
        card.append(
          make("p", chain ? e.subject + " · " + e.label : e.label),
          action(e.name, () => inspect(e.target)),
          " ",
          link(
            "Source",
            page.record?.source ||
              dataSite + "/wiki/" + e.from + "#" + e.property,
          ),
        );
        list.append(card);
      }
      const wide = panel.querySelector(".wide");
      wide.onclick = () => {
        const full = panel.classList.toggle("full");
        wide.textContent = full ? "Collapse" : "Expand";
        if (full) wide.focus();
      };
      panel.onkeydown = (e) => {
        if (e.key === "Escape" && panel.classList.contains("full"))
          wide.click();
      };
      dispose = draw(
        [...labels.keys()],
        edges.map((e) => ({ ends: [e.from, e.target], label: e.label })),
        {
          plot,
          chain,
          labels,
          inspect,
          controls: panel.querySelector(".controls"),
        },
      );
      inspect(id);
    }
    if (page.record) return;
    const evidence = make("div", null, "panel excerpt");
    evidence.append(make("h2", "Article evidence"));
    for (const p of pages) {
      const item = make("details");
      item.append(make("summary", p.title), make("p", p.extract), pageLink(p));
      evidence.append(item);
    }
    evidence.append(
      make(
        "p",
        "Article matches may only partially address a question. Check Wikidata dates and qualifiers before treating statements as current.",
        "foot",
      ),
      link(
        "Wikipedia contributors · CC BY-SA 4.0",
        "https://creativecommons.org/licenses/by-sa/4.0/",
      ),
    );
    results.append(evidence);
  }
}
