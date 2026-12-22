// A dense score is a retrieval signal, never proof that a statement is true.
async function semanticScores(question, candidates, signal) {
  if (!candidates.length) return null;
  try {
    const response = await fetch("/public/match", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        candidates: candidates.map((c) => c.slice(0, 512)),
      }),
      signal,
    });
    if (!response.ok) return null;
    const scores = (await response.json()).scores;
    return scores?.length === candidates.length && scores.every(Number.isFinite)
      ? scores
      : null;
  } catch (error) {
    if (signal.aborted) throw error;
    return null;
  }
}

const intentExamples = [
  ["Where was someone born? What is their birthplace?", "place of birth"],
  ["When was someone born? What is their birth date?", "date of birth"],
  ["Who wrote a book? Name the writer or author.", "author"],
  ["Who started or founded a company?", "founder"],
  ["What city is a company headquartered in?", "headquarters"],
  ["What money or currency do people use in a country?", "currency"],
  ["What is the seat of government or capital city?", "capital"],
  ["Which language is official in a country?", "official language"],
  ["Who directed a film?", "director"],
  ["Explain a topic and how it works.", null],
  ["How many items are there?", null],
  ["Who is a person or what is the definition?", null],
];
async function suggestIntent(q, signal) {
  // Only propose a rewrite. A user must confirm before traversal.
  const entities =
    q.match(/\b[A-Z][\p{L}\d'-]*(?:\s+[A-Z][\p{L}\d'-]*)*/gu) || [];
  const name = entities.at(-1);
  if (
    !name ||
    q.startsWith(name) ||
    name.length < 2 ||
    planQuery(q) ||
    /^(?:what is|tell me about|define|explain|describe|who is)\s/i.test(q)
  )
    return null;
  const scores = await semanticScores(
    q.replace(name, "someone"),
    intentExamples.map((x) => x[0]),
    signal,
  );
  if (!scores) return null;
  const sorted = scores
    .map((score, i) => ({ score, label: intentExamples[i][1] }))
    .sort((a, b) => b.score - a.score);
  const best = sorted[0];
  if (!best.label || best.score < 0.45 || best.score - sorted[1].score < 0.07)
    return null;
  return best.label + " of " + name;
}

function sourceIntent(question) {
  const q = normalize(question);
  const count =
    /\b(how many|number of|count of|total|count|quantity of)\b/.test(q) &&
    !/\batomic number of\b/.test(q);
  const recent =
    /\b(currently|today|latest|right now|as of|at present|this year|current)\b/.test(
      q,
    );
  const ranking =
    /\b(richest|wealthiest|highest net worth|most wealthy)\b/.test(q);
  const institute = q.replace(
    /\b(?:iit bhu|iitbhu|indian institute of technology (?:bhu|banaras hindu university))(?: varanasi)?\b/,
    "institute",
  );
  if (
    count &&
    institute !== q &&
    /^(?:how many|what is the number of|number of|total(?: number of)?|count of) engineering (?:departments?|depts?)(?: are there| exist| are)? (?:(?:at|in|of) institute|does institute have)$/.test(
      institute,
    )
  )
    return "departments";
  if (
    ranking &&
    /^(?:who (?:is|s) |name |tell me )?(?:the )?(?:(?:world s|worlds|current|currently the) )?(?:richest|wealthiest|most wealthy) (?:person|man|individual|billionaire|human)(?: on (?:the )?earth| in (?:the )?world| worldwide| globally| alive)?(?: right now| today| currently)?$/.test(
      q,
    )
  )
    return "wealth";
  if (
    count ||
    ranking ||
    recent ||
    /\b(tallest|fastest|biggest|largest|most populous|highest paid|top ranked)\b/.test(
      q,
    )
  )
    return "unsupported";
  return null;
}

async function rerankTopics(q, pages, signal) {
  if (!pages.length) return pages;
  const key = normalize(resolveTopic(q));
  const scores = await semanticScores(
    q,
    pages.map((p) => p.title + ". " + p.extract.slice(0, 360)),
    signal,
  );
  return pages
    .map((page, i) => {
      const exact = normalize(page.title) === key;
      const wrongType =
        /^who\b/i.test(q) &&
        !planQuery(q) &&
        /\b(?:is|was) (?:an? |the )?(?:song|album|film|novel|video game|television series)\b/i.test(
          page.extract.slice(0, 240),
        );
      return {
        ...page,
        semantic: scores?.[i],
        order: (exact ? 1 : 0) + (scores?.[i] || 0),
        wrongType,
      };
    })
    .filter((p) => !p.wrongType)
    .sort((a, b) => b.order - a.order);
}
async function supportedPassage(question, page, edges, signal) {
  const fallback = bestPassage(question, [page], edges);
  const exact = normalize(resolveTopic(question)) === normalize(page.title);
  if (
    exact &&
    (/^(?:what is|who (?:is|was)|define|tell me about)\b/i.test(question) ||
      question === subject(question))
  )
    return fallback;
  const rows = rankPassages(question, [page], edges).slice(0, 6);
  if (!rows.length) return null;
  const scores = await semanticScores(
    question,
    rows.map((r) => r.text),
    signal,
  );
  if (!scores) return exact ? fallback : null;
  const ranked = rows
    .map((r, i) => ({
      ...r,
      semantic: scores[i],
      rank: scores[i] + Math.min(r.score, 15) * 0.008,
    }))
    .sort((a, b) => b.rank - a.rank);
  return ranked[0].semantic >= 0.42 ? ranked[0] : null;
}
