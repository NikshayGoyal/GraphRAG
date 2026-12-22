// Detailed research uses article sections and dated leads. No claims are generated.
function briefingIntent(input) {
  const q = input
    .trim()
    .replace(/[?.!]+$/, "")
    .replace(/^please\s+/i, "")
    .replace(/(?:\.{2,}|…+)[\s]*/g, " ")
    .replace(/\s+/g, " ");
  if (!q) return null;
  const past =
    /\b(?:in|during|from|before|after)\s+(?:the\s+year\s+)?(?:19|20)\d{2}\b/i.test(
      q,
    );
  const newsStart = q.match(
    /^(?:(?:tell me|give me|show me|find me|summarize|explain|what (?:is|are)|what's)\s+(?:about\s+)?(?:the\s+)?)?(?:(?:recent|latest|current|breaking)\s+)?(?:news|updates|developments|headlines)(?:\s+(?:related to|about|on|regarding|for|of|from|in|around))?\s+(.+)$/i,
  );
  const inNews = q.match(
    /^(?:why is|why was|why are|why were)\s+(.+?)\s+in the news(?: today| recently)?$/i,
  );
  const happening = q.match(
    /^(?:what is|what's)\s+(?:happening|going on)\s+(?:with|in|around|to)\s+(.+)$/i,
  );
  const newsEnd = q.match(
    /^(?:(?:what (?:is|are)|tell me about|show me|give me)\s+)?(?:the\s+)?(?:recent|latest|current|breaking)\s+(.+?)\s+(?:news|updates|developments|headlines)(?: today| recently)?$/i,
  );
  const recentEvent = q.match(
    /^(?:what happened|what has happened)\s+(?:in|with|to|at)\s+(.+?)\s+(?:today|recently|this week)$/i,
  );
  const recent = newsStart || inNews || happening || newsEnd || recentEvent;
  const newsWord = /\b(?:news|headlines|news updates|breaking news)\b/i;
  const recency =
    /\b(?:recent|latest|current|breaking|today|recently|this week|right now)\b/i;
  // Search-engine-style or conversational questions need not begin with "news".
  // A bare definition of news or a compound such as "fake news" remains a definition.
  const broadWindow =
    /\b(?:last|past|previous)\s+(?:month|(?:30|90)\s+days|three months)\b/i;
  const weekWindow = /\b(?:last|past|previous)\s+(?:week|7\s+days)\b/i;
  const newsDefinition =
    /^(?:what (?:is|are)|define|explain)\s+(?:(?:fake|local|international|breaking|digital)\s+)?news(?: literacy| media| reporting)?$/i.test(
      q,
    );
  if (
    !past &&
    !newsDefinition &&
    (recent ||
      newsWord.test(q) ||
      (recency.test(q) &&
        /\b(?:incident|event|scandal|controversy|accident|resignation|happened|announced|development|update|developments|changes)\b/i.test(
          q,
        )) ||
      /^(?:what happened|what has happened)\s+(?:to|with)\s+/i.test(q) ||
      /\b(?:what happened|what has happened|what went wrong)$/i.test(q))
  ) {
    // Strip only request scaffolding. Preserve meaningful terms, including typos.
    let topic = (recent?.[1] || q)
      .replace(
        /^(?:tell me (?:more )?about|give me|show me|find me|summarize|explain|what (?:is|are)|what's|what happened|what has happened)\s+/i,
        "",
      )
      .replace(
        /\b(?:what happened|what has happened|what is happening|what's happening|what went wrong)\b/gi,
        " ",
      )
      .replace(
        /\b(?:last|past|previous)\s+(?:week|month|(?:7|30|90)\s+days|three months)\b/gi,
        " ",
      )
      .replace(
        /\b(?:recent|latest|current|breaking|today|recently|this week|right now|news|headlines|updates)\b/gi,
        " ",
      )
      .replace(
        /^(?:[\s,.;:?!-]|\b(?:the|a|an|to|with|in|about|on|of|for|regarding|related to)\b)+/i,
        "",
      )
      .replace(/\b(?:over|in|during|from|for|the)\s*$/i, "")
      .replace(/[\s,.;:?!-]+$/, "")
      .replace(/\s+/g, " ")
      .trim();
    // When no explicit recency was supplied, include a targeted archive lookup.
    const windowDays = broadWindow.test(q)
      ? /\b(?:90\s+days|three months)\b/i.test(q)
        ? 90
        : 30
      : recency.test(q) || weekWindow.test(q)
        ? 7
        : 90;
    return { kind: "news", topic, windowDays };
  }
  const event =
    q.match(
      /^(?:what happened|what took place)\s+(?:in|with|to|during|at|after|on)\s+(.+)$/i,
    ) ||
    q.match(
      /^(?:give me|tell me|explain)\s+(?:the\s+)?(?:background|timeline|history|details|causes|impact|consequences)\s+(?:of|behind|about)\s+(.+)$/i,
    );
  if (event || (recent && past))
    return { kind: "event", topic: (event || recent)[1].trim() };
  const broad = q.match(
    /^(?:tell me (?:more )?about|explain|describe|summarize|give me (?:an? )?(?:overview|detailed explanation) (?:of|about)|give (?:an? )?overview of|overview of|history of|timeline of)\s+(.+)$/i,
  );
  if (broad)
    return {
      kind: "overview",
      topic: broad[1]
        .replace(/^(?:the|a|an)\s+/i, "")
        .replace(/\s+(?:in detail|thoroughly)$/i, "")
        .replace(
          /^how\s+(.+?)\s+(?:works?|operates?|functions?|takes? place)$/i,
          "$1",
        ),
    };
  const whyHow = q.match(
    /^(?:how (?:does|do|did|is|are)|why (?:does|do|did|is|are))\s+(.+)$/i,
  );
  if (whyHow) {
    // Retain meaning-bearing verbs; a broad question is still a search query.
    const topic = whyHow[1].replace(
      /\s+(?:work|happen|occur|take place)$/i,
      "",
    );
    return { kind: "explanation", topic };
  }
  return null;
}

function contextTopic(request) {
  // Resolve organizational role context without assuming who currently holds it.
  if (request.kind !== "news") return request.topic;
  const suffix = request.topic.match(
    /^(.+?)(?:['’]s)?\s+(?:ceo|chief executive officer|chairperson|chairman|founder|president)$/i,
  );
  const prefix = request.topic.match(
    /^(?:ceo|chief executive officer|chairperson|chairman|founder|president)\s+of\s+(.+)$/i,
  );
  return (suffix || prefix)?.[1] || request.topic;
}

function splitSections(extract) {
  const sections = [{ heading: "Overview", level: 1, text: "" }];
  let current = sections[0];
  for (const line of extract.slice(0, 160000).split(/\n/)) {
    const match = line.match(/^\s*(={2,6})\s*(.+?)\s*\1\s*$/);
    if (match) {
      current = { heading: match[2].trim(), level: match[1].length, text: "" };
      sections.push(current);
    } else current.text += line + "\n";
  }
  return sections
    .map((s) => ({ ...s, text: s.text.trim() }))
    .filter(
      (s) =>
        s.text.length >= 45 &&
        !/^(?:references|citations|notes|bibliography|see also|external links|further reading|sources|footnotes)$/i.test(
          s.heading,
        ),
    );
}

function sentenceParts(text) {
  return typeof Intl !== "undefined" && Intl.Segmenter
    ? [...new Intl.Segmenter("en", { granularity: "sentence" }).segment(text)]
        .map((s) => s.segment.trim())
        .filter(Boolean)
    : text
        .split(/(?<=[.!?])\s+/)
        .map((s) => s.trim())
        .filter(Boolean);
}
function excerpt(text, maxChars = 780) {
  const sentences = sentenceParts(text.replace(/\s+/g, " ").trim());
  let value = "";
  for (const sentence of sentences) {
    if (sentence.length < 12) continue;
    if (value.length + sentence.length + 1 > maxChars) {
      if (value) break;
      continue;
    }
    value += (value ? " " : "") + sentence;
  }
  return value;
}

function sectionCandidate(section, question, request) {
  const qs = tokens(question + " " + request.topic);
  // Rank each paragraph separately so a long section can contribute its
  // relevant content rather than just its first sentence.
  const paragraphs = section.text
    .split(/\n+/)
    .map((t) => t.trim())
    .filter((t) => t.length >= 45);
  let best = null;
  for (const p of paragraphs.length ? paragraphs : [section.text]) {
    const clean = p.replace(/\s+/g, " ");
    // Use a contiguous window of whole sentences around the most relevant one.
    const parts = sentenceParts(clean);
    if (!parts.length) continue;
    let index = 0;
    for (let i = 1; i < parts.length; i++)
      if (relevance(parts[i], qs) > relevance(parts[index], qs)) index = i;
    let start = Math.max(0, index - 1);
    let value = excerpt(parts.slice(start, start + 5).join(" "), 780);
    if (!value) value = excerpt(clean, 780);
    if (!value) continue;
    const score = relevance(value, qs);
    if (!best || score > best.score) best = { text: value, score };
  }
  if (!best) return null;
  const priority =
    request.kind === "event" || request.kind === "news"
      ? /\b(?:background|event|incident|timeline|chronology|history|developments|response|reaction|aftermath|impact|investigation|resignation|consequences|controversy)\b/i
      : /\b(?:background|history|overview|principle|mechanism|process|architecture|method|application|use|benefit|advantage|limitation|challenge|significance|development|impact|career)\b/i;
  return {
    ...section,
    text: best.text,
    score:
      best.score +
      2 * relevance(section.heading, qs) +
      (priority.test(section.heading) ? 2 : 0),
  };
}

function revisionURL(page, section) {
  const base = page.lastrevid
    ? wiki + "/w/index.php?oldid=" + encodeURIComponent(page.lastrevid)
    : wiki + "/?curid=" + encodeURIComponent(page.pageid);
  return section.level === 1
    ? base
    : base + "#" + encodeURIComponent(section.heading.replaceAll(" ", "_"));
}

async function articleBrief(question, request, page, signal) {
  let full = page,
    limited = false;
  try {
    const data = await apiCall(
      wiki,
      {
        action: "query",
        pageids: page.pageid,
        prop: "extracts|info",
        explaintext: 1,
        exsectionformat: "wiki",
        exlimit: 1,
      },
      signal,
    );
    const fetched = Object.values(data.query?.pages || {})[0];
    if (fetched?.pageid !== page.pageid || !fetched.extract)
      throw Error("No full article");
    full = fetched;
  } catch (error) {
    if (signal.aborted) throw error;
    limited = true;
  }
  const sections = splitSections(full.extract || "");
  const intro = sections.find((s) => s.level === 1);
  const candidates = sections
    .map((s, i) => ({ s, i }))
    .filter(({ s }) => s.level > 1)
    .map(({ s, i }) => ({ ...sectionCandidate(s, question, request), i }))
    .filter((s) => s.text)
    .sort((a, b) => b.score - a.score || a.i - b.i)
    .slice(0, 10);
  if (candidates.length > 1) {
    const scores = await semanticScores(
      question,
      candidates.map((s) => s.heading + ". " + s.text.slice(0, 380)),
      signal,
    );
    if (scores)
      candidates.forEach((s, i) => {
        s.rank = s.score + Math.max(0, scores[i]) * 4;
      });
  }
  const selected = [];
  candidates.sort(
    (a, b) => (b.rank ?? b.score) - (a.rank ?? a.score) || a.i - b.i,
  );
  for (const c of candidates) {
    if (selected.length >= 4) break;
    // Skip near duplicate text (some sections repeat introductory material).
    const set = new Set(tokens(c.text)),
      overlap = (other) =>
        [...new Set(tokens(other.text))].filter((t) => set.has(t)).length /
        Math.max(1, Math.min(set.size, tokens(other.text).length));
    if (selected.some((s) => overlap(s) > 0.72)) continue;
    selected.push(c);
  }
  const overview = intro && excerpt(intro.text, 930);
  const blocks = [];
  if (overview)
    blocks.push({
      heading: "Overview",
      text: overview,
      source: revisionURL(full, intro),
    });
  selected
    .sort((a, b) => a.i - b.i)
    .forEach((s) =>
      blocks.push({
        heading: s.heading,
        text: s.text,
        source: revisionURL(full, s),
      }),
    );
  return {
    kind: request.kind,
    article: full.title || page.title,
    revision: full.lastrevid || null,
    limited: limited || !selected.length,
    blocks,
  };
}

async function retrieveNews(topic, signal, windowDays = 7) {
  try {
    const reply = await fetch("/public/news", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic, window_days: windowDays }),
      signal,
    });
    if (!reply.ok) throw Error("News unavailable");
    return await reply.json();
  } catch (error) {
    if (signal.aborted) throw error;
    return { topic, unavailable: true, events: [], headlines: [] };
  }
}

// Provenance graph, not inferred facts: the query matched an event entry, which
// links to a publisher. The existence of a cited link does not verify its claim.
function newsEvidenceGraph(news) {
  const nodes = [{ id: "query", label: news.topic, url: null }];
  const edges = [];
  for (const [i, event] of (news.events || []).slice(0, 3).entries()) {
    const id = "event-" + i;
    nodes.push({
      id,
      label: event.date + " · entry " + (i + 1),
      url: event.portal,
    });
    edges.push({ from: "query", to: id, label: "matched dated entry" });
    for (const [j, source] of event.sources.slice(0, 2).entries()) {
      const sourceId = id + "-source-" + j;
      nodes.push({ id: sourceId, label: source.label, url: source.url });
      edges.push({ from: id, to: sourceId, label: "cites" });
    }
  }
  for (const [i, headline] of (news.headlines || []).slice(0, 3).entries()) {
    const id = "headline-" + i;
    nodes.push({ id, label: headline.publisher, url: headline.url });
    edges.push({ from: "query", to: id, label: "matched headline" });
  }
  return { nodes: edges.length ? nodes : [], edges };
}
