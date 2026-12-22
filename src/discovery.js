// Resolve unknown fields against the chosen record. Never answer from a similarity score.
function discoverQuestion(question) {
  const q = question.trim().replace(/[?.!]+$/, "");
  if (
    /\b(?:not|except|excluding|before|after|between|during|as of|in \d{4}|current|latest|today|and|or|former)\b/i.test(
      q,
    )
  )
    return null;
  const count =
    q.match(/^how many (.+?) (?:does|did) (.+?) have$/i) ||
    q.match(/^how many (.+?) (?:are there |are )?(?:in|on|at) (.+)$/i);
  const indirect = q.match(
    /^(?:what|which) (.+?) (?:does|do|did) (.+?) (?:play|speak|use|follow|practice|have)$/i,
  );
  const possessive = q.match(
    /^(?:what|who|which) (?:is|are) (.+?)['’]s (.+)$/i,
  );
  const parts =
    count ||
    indirect ||
    q.match(
      /^(?:what|who|which|when|where) (?:is|are|was|were) (?:the )?(.+?) (?:of|for) (.+)$/i,
    );
  let phrase = possessive?.[2] || parts?.[1],
    topic = possessive?.[1] || parts?.[2];
  if (
    !phrase ||
    /^(?:a |an |theory|definition|meaning|history|concept|importance|purpose|example|use |role |difference)/i.test(
      phrase,
    )
  )
    return null;
  if (count) phrase = "number of " + phrase;
  const inner = planQuery(topic);
  if (inner?.unsupported || inner?.steps.length >= 6) return null;
  return {
    topic: inner?.topic || topic,
    steps: inner?.steps || [],
    phrase,
    confirm: !!indirect,
    count: !!count,
  };
}
function comparisonRequest(question) {
  const q = question.trim().replace(/[?.!]+$/, "");
  const match =
    q.match(
      /^compare (?:the )?(?:(.+?) of )?(.+?) (?:and|with|vs\.?|versus) (.+)$/i,
    ) || q.match(/^()(.+?) (?:vs\.?|versus) (.+)$/i);
  return match ? { property: match[1], topics: match.slice(2) } : null;
}
function observation(c) {
  const date = c.qualifiers?.P585?.[0]?.datavalue?.value;
  if (!date) return c.qualifiers?.P585 ? null : "";
  return literal(date, "") ? date.time.slice(1, 11) : null;
}
function usableClaims(item, id) {
  const today = new Date().toISOString().slice(0, 10);
  const rows = (item?.claims?.[id] || []).filter(
    (c) =>
      c.rank !== "deprecated" &&
      !c.qualifiers?.P582 &&
      observation(c) !== null &&
      observation(c) <= today,
  );
  const preferred = rows.filter((c) => c.rank === "preferred");
  return preferred.length ? preferred : rows;
}
function propertyKeys(item) {
  return Object.keys(item?.claims || {}).filter(
    (id) =>
      /^P\d+$/.test(id) &&
      !metadata.has(id) &&
      usableClaims(item, id).some(
        (c) =>
          [
            "wikibase-item",
            "quantity",
            "time",
            "string",
            "monolingualtext",
          ].includes(c.mainsnak?.datatype) && c.mainsnak.datavalue,
      ),
  );
}
async function catalog(item, load, allowed) {
  const keys = propertyKeys(item)
    .filter((k) => !allowed || allowed.has(k))
    .slice(0, 100);
  const fields = [];
  while (keys.length) {
    const ids = keys.splice(0, 50),
      entities = await load(ids.join("|"), "labels|aliases");
    for (const id of ids) {
      const label = entities[id]?.labels?.en?.value;
      if (label && !/\b(?:identifier|category|wiki\w*|ID|URL)\b/i.test(label))
        fields.push({
          id,
          label,
          aliases: (entities[id].aliases?.en || []).map((a) => a.value),
        });
    }
  }
  return fields;
}
async function resolveProperty(request, item, load, signal, choice) {
  const fields = await catalog(item, load),
    key = normalize(request.phrase);
  if (choice) return { match: fields.find((f) => f.id === choice) };
  const exact = fields.filter(
    (f) =>
      normalize(f.label) === key || f.aliases.some((a) => normalize(a) === key),
  );
  if (exact.length) {
    const [f] = exact;
    if (
      !request.confirm &&
      exact.length === 1 &&
      tokens(f.label).every((t) => tokens(key).includes(t))
    )
      return { match: f };
    return { options: exact };
  }
  const words = tokens(key);
  const shortlist = fields
    .map((f) => ({
      ...f,
      lexical: relevance([f.label, ...f.aliases].join(" "), words),
    }))
    .sort((a, b) => b.lexical - a.lexical)
    .slice(0, 24);
  for (let i = 0; i < shortlist.length; i += 12) {
    const batch = shortlist.slice(i, i + 12);
    const scores = await semanticScores(
      request.phrase,
      batch.map((f) => [f.label, ...f.aliases.slice(0, 3)].join(", ")),
      signal,
    );
    batch.forEach((f, j) => (f.score = scores?.[j] || 0));
  }
  return {
    options: shortlist
      .filter(
        (f) =>
          (f.score >= 0.47 || f.lexical) &&
          (!request.count || /number of|count|population/i.test(f.label)),
      )
      .sort((a, b) => b.score - a.score || b.lexical - a.lexical)
      .slice(0, 4),
  };
}
async function readValues(item, property, load) {
  let rows = usableClaims(item, property);
  const latest = rows.map(observation).sort().at(-1);
  if (latest) rows = rows.filter((c) => observation(c) === latest);
  if (!rows.length || rows.length > 8) return [];
  const values = rows.map((c) => c.mainsnak?.datavalue?.value);
  const unit = (v) => v?.unit?.split("/").pop();
  const ids = [
    ...new Set(
      values.flatMap((v) => [v?.id, unit(v)]).filter((k) => /^Q\d+$/.test(k)),
    ),
  ];
  const entities = ids.length
    ? await load(ids.join("|"), "labels|sitelinks")
    : {};
  const targets = [];
  for (const [i, v] of values.entries()) {
    if (!v) return [];
    let text = entities[v.id]?.labels?.en?.value || literal(v, property);
    if (typeof v === "string") text = v;
    if (v.language === "en") text = v.text;
    if (v.amount) {
      const suffix =
        unit(v) === "1" ? "" : entities[unit(v)]?.labels?.en?.value;
      if (suffix == null) return [];
      text = /^[+-]?\d+$/.test(v.amount)
        ? BigInt(v.amount).toLocaleString("en-US")
        : v.amount.replace(/^\+/, "");
      if (suffix) text += " " + suffix;
    }
    if (!text) return [];
    if (latest)
      text +=
        " (" + literal(rows[i].qualifiers.P585[0].datavalue.value, "") + ")";
    targets.push({
      text,
      id: v.id,
      statement: rows[i].id,
      title: entities[v.id]?.sitelinks?.enwiki?.title,
    });
  }
  return targets;
}
async function discoveredFacts(request, page, load, signal, choice) {
  const path = [];
  const missing = (message, options) => ({
    complete: false,
    path,
    message,
    options,
  });
  let id = page.pageprops?.wikibase_item,
    name = page.title;
  if (request.steps.length) {
    const prefix = await traceFacts(request, page, load);
    if (!prefix.complete) return prefix;
    path.push(...prefix.path);
    const last = path.at(-1).targets;
    if (last.length !== 1 || !last[0].id)
      return missing("Choose a single linked entity to continue.");
    id = last[0].id;
    name = last[0].text;
  }
  if (!/^Q\d+$/.test(id)) return missing("No matching Wikidata entity.");
  const item = (await load(id, "claims"))[id];
  const { match, options } = await resolveProperty(
    request,
    item,
    load,
    signal,
    choice,
  );
  if (!match)
    return missing(
      options?.length
        ? "Which property of " + name + " did you mean?"
        : "No verified property matched this question.",
      options,
    );
  const targets = await readValues(item, match.id, load);
  if (!targets.length)
    return missing("No unambiguous supported value for " + match.label + ".");
  path.push({
    id,
    name,
    property: match.id,
    relation: match.label,
    targets,
    source: dataSite + "/wiki/" + id + "#" + match.id,
  });
  return {
    path,
    complete: true,
    answer: targets.map((t) => t.text).join(", "),
  };
}
async function sharedProperties(pages, load) {
  const ids = pages.map((p) => p.pageprops.wikibase_item);
  const items = await load(ids.join("|"), "claims");
  return catalog(items[ids[0]], load, new Set(propertyKeys(items[ids[1]])));
}

// For unfamiliar wording, only propose fields if the question names the article.
function inferField(question, title) {
  const q = " " + normalize(question) + " ",
    subject = " " + normalize(title) + " ";
  if (
    !/^ (?:how|who|what|which|where|when) /.test(q) ||
    !q.includes(subject) ||
    /\b(?:not|except|before|after|during|between|and|or|\d{4})\b/.test(q)
  )
    return null;
  const phrase = tokens(q.replace(subject, " "))
    .filter((t) => !["s", "has", "have", "had", "there"].includes(t))
    .join(" ");
  return phrase ? { phrase, steps: [], confirm: true } : null;
}
