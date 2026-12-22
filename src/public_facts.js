// A bounded path planner for explicit factual questions. Wikidata facts
// are loaded at query time. Each step retains its subject and property.
const predicates = {
  P19: "place of birth",
  P20: "place of death",
  P569: "date of birth",
  P570: "date of death",
  P571: "inception",
  P577: "publication date",
  P36: "capital",
  P17: "country",
  P159: "headquarters location",
  P112: "founded by",
  P50: "author",
  P57: "director",
  P170: "creator",
  P61: "discoverer or inventor",
  P178: "developer",
  P1086: "atomic number",
  P37: "official language",
  P38: "currency",
};
const patterns = [
  [/^where was (?:the )?author of (.+?) born$/i, "P50", "P19"],
  [/^where was (?:the )?director of (.+?) born$/i, "P57", "P19"],
  [/^when was (?:the )?author of (.+?) born$/i, "P50", "P569"],
  [/^where was (?:the )?founder of (.+?) born$/i, "P112", "P19"],
  [
    /^(?:what|which) country (?:is home to|contains) (?:the )?birthplace of (.+)$/i,
    "P19",
    "P17",
  ],
  [/^(?:what|which) country is (.+?) headquartered in$/i, "P159", "P17"],
  [/^where (?:is|are) (.+?) (?:based|headquartered)$/i, "P159"],
  [/^where was (.+?) born$/i, "P19"],
  [/^when was (.+?) born$/i, "P569"],
  [/^when did (.+?) die$/i, "P570"],
  [/^where did (.+?) die$/i, "P20"],
  [/^when was (.+?) (?:founded|established|created)$/i, "P571"],
  [/^when was (.+?) (?:first )?published$/i, "P577"],
  [/^who (?:wrote|authored) (.+)$/i, "P50"],
  [/^who (?:founded|established) (.+)$/i, "P112"],
  [/^who directed (.+)$/i, "P57"],
  [/^who developed (.+)$/i, "P178"],
  [/^who (?:discovered|invented) (.+)$/i, "P61"],
  [/^who created (.+)$/i, "P170"],
  [/^(?:what|which) country is (.+?) (?:located )?in$/i, "P17"],
  [/^(?:what|which) (?:is the )?currency (?:is used in|of) (.+)$/i, "P38"],
];
const nounProperties = new Map([
  ["author", "P50"],
  ["founder", "P112"],
  ["capital", "P36"],
  ["country", "P17"],
  ["capital city", "P36"],
  ["director", "P57"],
  ["creator", "P170"],
  ["developer", "P178"],
  ["currency", "P38"],
  ["birthplace", "P19"],
  ["place of birth", "P19"],
  ["date of birth", "P569"],
  ["official language", "P37"],
  ["atomic number", "P1086"],
  ["headquarters", "P159"],
]);
function planQuery(input) {
  const text = input
    .trim()
    .replace(/[?.!]+$/, "")
    .replace(/^please\s+/i, "");
  const chain = text.match(
    /^(?:what is the )?capital of the country where (?:the )?(?:(author|director|founder) of )?(.+?) was born$/i,
  );
  if (chain)
    return {
      topic: chain[2],
      steps: [
        ...(chain[1] ? [nounProperties.get(chain[1].toLowerCase())] : []),
        "P19",
        "P17",
        "P36",
      ],
    };
  for (const [regex, ...steps] of patterns) {
    const match = text.match(regex);
    if (match) return { topic: match[1].trim(), steps };
  }
  function relationPrefix(phrase) {
    const part = phrase.replace(/^the\s+/i, "");
    for (const [label, property] of nounProperties) {
      const prefix = label + " of ";
      if (part.toLowerCase().startsWith(prefix) && part.length > prefix.length)
        return { property, topic: part.slice(prefix.length).trim() };
    }
    return null;
  }
  const outer = relationPrefix(
    text.replace(/^(?:what|who|where) (?:is|was) /i, ""),
  );
  if (!outer) return null;
  const steps = [outer.property];
  let topic = outer.topic;
  for (
    let inner = relationPrefix(topic);
    inner;
    inner = relationPrefix(topic)
  ) {
    if (steps.length >= 6 || ["P569", "P1086"].includes(inner.property))
      return { topic: inner.topic, steps: [], unsupported: true };
    steps.unshift(inner.property);
    topic = inner.topic;
  }
  return { topic, steps };
}
function statementValues(item, property) {
  const valid = (item.claims?.[property] || []).filter(
    (c) => c.rank !== "deprecated" && !c.qualifiers?.P582,
  );
  const preferred = valid.filter((c) => c.rank === "preferred");
  return (preferred.length ? preferred : valid)
    .map((c) => c.mainsnak?.datavalue?.value)
    .filter(Boolean);
}
function literal(value, property) {
  if (property === "P1086" && /^\+?\d+$/.test(value.amount))
    return value.amount.replace(/^\+/, "");
  if (
    !value.time ||
    value.precision < 9 ||
    !value.calendarmodel?.endsWith("/Q1985727")
  )
    return null;
  const date = value.time.match(/^\+0*(\d+)-(\d\d)-(\d\d)T/);
  if (!date) return null;
  const months =
    "January February March April May June July August September October November December".split(
      " ",
    );
  const year = date[1],
    month = months[Number(date[2]) - 1];
  return value.precision === 9
    ? year
    : value.precision === 10
      ? month + " " + year
      : Number(date[3]) + " " + month + " " + year;
}
async function traceFacts(plan, page, load) {
  if (!plan) return null;
  const path = [];
  const missing = (message) => ({ path, message, complete: false });
  let id = page.pageprops?.wikibase_item,
    name = page.title;
  if (!plan.steps.length || plan.steps.length > 6)
    return missing("Please split the question into shorter paths.");
  let prefetched;
  for (const property of plan.steps) {
    if (!/^Q\d+$/.test(id)) return missing("No matching Wikidata entity.");
    const item = prefetched || (await load(id, "claims"))[id];
    if (!item) return missing("This entity could not be verified.");
    const values = statementValues(item, property);
    const ids = [
      ...new Set(values.map((v) => v.id).filter((key) => /^Q\d+$/.test(key))),
    ];
    if (ids.length > 8)
      return missing("Too many possible matches to select one reliably.");
    const follow = path.length + 1 < plan.steps.length && ids.length === 1;
    const labels = ids.length
      ? await load(ids.join("|"), follow ? "labels|claims" : "labels")
      : {};
    prefetched = follow ? labels[ids[0]] : null;
    const targets = values.map((v) => ({
      id: v.id,
      text: labels[v.id]?.labels?.en?.value || literal(v, property),
    }));
    if (!targets.length || targets.some((t) => !t.text))
      return missing(
        "No supported " + predicates[property] + " statement found.",
      );
    path.push({
      id,
      name,
      property,
      relation: predicates[property],
      targets,
      source: dataSite + "/wiki/" + id + "#" + property,
    });
    if (path.length < plan.steps.length && ids.length !== 1)
      return missing(
        "Several entities match this step. Specify one to continue.",
      );
    id = targets[0].id;
    name = targets[0].text;
  }
  return {
    path,
    complete: true,
    answer: [...new Set(path.at(-1).targets.map((t) => t.text))].join(", "),
  };
}

// Both the SVG and downloadable evidence use these same directed edges.
function visibleGraph(id, title, edges, facts) {
  const context = edges.map((edge) => ({ ...edge, from: id, subject: title }));
  if (!facts?.path?.length) return context;
  const path = facts.path.flatMap((step) =>
    step.targets.map((target, i) => {
      const linked = context.find(
        (e) =>
          e.from === step.id &&
          e.property === step.property &&
          e.target === target.id,
      );
      return {
        ...linked,
        title: target.title || linked?.title,
        statement: target.statement || linked?.statement,
        from: step.id,
        subject: step.name,
        property: step.property,
        label: step.relation,
        target: target.id || "value-" + step.property + "-" + i,
        name: target.text,
      };
    }),
  );
  if (new Set([id, ...path.map((e) => e.target)]).size !== path.length + 1)
    return context;
  if (facts.path.length >= 2 && path.length === facts.path.length) return path;
  if (facts.path.length >= 2) return context;
  return [
    ...path,
    ...context.filter(
      (e) =>
        e.property !== path[0].property &&
        !path.some((t) => t.target === e.target),
    ),
  ].slice(0, 4);
}
