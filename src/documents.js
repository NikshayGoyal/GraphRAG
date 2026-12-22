// Uploaded content is never inserted as HTML. Capabilities and keys live in this tab.
if ($("#doc-files")) {
  const el = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  let files = [],
    sample = false,
    session = null,
    workspace = null,
    packet = null;
  let locked = false,
    disposeGraph = null,
    viewEpoch = 0,
    expiresAt = 0,
    expiration = null;
  const input = $("#doc-files"),
    keyInput = $("#doc-key"),
    buildStatus = $("#build-status");
  const searchStatus = $("#search-status");
  const api = async (
    path,
    method = "GET",
    body = undefined,
    token = session,
  ) => {
    const headers = {};
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (token) headers["X-Document-Session"] = token;
    const res = await fetch("/documents/" + path, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: "no-store",
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      if (
        res.status === 404 &&
        token &&
        token === session &&
        path === "search"
      ) {
        resetView();
      }
      throw Error(
        typeof data.detail === "string"
          ? data.detail
          : "Request failed (" + res.status + ").",
      );
    }
    return data;
  };
  function action(text, fn, cls = "doc-secondary") {
    const button = el("button", text, cls);
    button.type = "button";
    button.onclick = fn;
    return button;
  }
  function running(value) {
    locked = value;
    for (const node of [
      input,
      $("#load-samples"),
      $("#build-index"),
      $("#extract-mode"),
      $("#delete-workspace"),
      $("#doc-search button"),
      $("#generate-answer"),
    ])
      node.disabled = value;
    if (!value && !files.length && !sample) $("#build-index").disabled = true;
    renderFiles();
  }
  function renderFiles() {
    const list = $("#file-list");
    list.replaceChildren();
    if (sample) list.append(el("li", "3 fictional company reports"));
    for (const [i, file] of files.entries()) {
      const info = el("div", file.name);
      info.append(
        el("small", Math.max(1, Math.round(file.size / 1024)) + " KiB"),
      );
      const remove = action(
        "×",
        () => {
          files.splice(i, 1);
          renderFiles();
        },
        "",
      );
      remove.disabled = locked;
      remove.setAttribute("aria-label", "Remove " + file.name);
      const item = el("li");
      item.append(info, remove);
      list.append(item);
    }
    $("#load-samples").textContent = sample
      ? "Remove sample documents"
      : "Try sample documents";
    $("#build-index").disabled = locked || (!files.length && !sample);
  }
  function choose(incoming) {
    if (locked) return;
    const selected = Array.from(incoming);
    if (!selected.length) return;
    const next = sample ? selected : [...files, ...selected];
    if (
      next.length > 5 ||
      next.reduce((n, f) => n + f.size, 0) > 6 * 1024 ** 2 ||
      next.some(
        (f) =>
          !f.size ||
          f.size > 3 * 1024 ** 2 ||
          !/\.(pdf|docx|txt|md)$/i.test(f.name),
      ) ||
      new Set(next.map((f) => f.name.toLowerCase())).size !== next.length
    ) {
      buildStatus.textContent =
        "Use up to 5 unique supported files, 3 MiB each and 6 MiB total.";
      return;
    }
    sample = false;
    files = next;
    buildStatus.textContent = session
      ? "Build again to replace your active workspace."
      : "";
    renderFiles();
  }
  input.onchange = () => {
    choose(input.files);
    input.value = "";
  };
  const drop = $("#dropzone");
  drop.ondragover = (e) => {
    e.preventDefault();
    if (!locked) drop.classList.add("dragging");
  };
  drop.ondragleave = () => drop.classList.remove("dragging");
  drop.ondrop = (e) => {
    e.preventDefault();
    drop.classList.remove("dragging");
    choose(e.dataTransfer.files);
  };
  $("#load-samples").onclick = () => {
    if (locked) return;
    sample = !sample;
    files = [];
    buildStatus.textContent = sample
      ? "Samples will be indexed from their text."
      : "";
    renderFiles();
  };
  $("#extract-mode").onchange = () => {
    const ai = $("#extract-mode").value === "ai";
    $("#mode-note").textContent = ai
      ? "Gemini extracts typed relationships with supporting source quotes. Up to 12 passages."
      : "Local indexing extracts explicit supported relationships and sentence-level named co-mentions.";
    if (ai) $("#provider-settings").open = true;
  };
  $("#generate-answer").onchange = () => {
    if ($("#generate-answer").checked) $("#provider-settings").open = true;
  };
  $("#clear-key").onclick = () => {
    keyInput.value = "";
  };
  function base64(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result.split(",")[1]);
      reader.onerror = () => reject(Error("Could not read " + file.name));
      reader.readAsDataURL(file);
    });
  }
  function resetView() {
    session = workspace = packet = null;
    viewEpoch++;
    clearTimeout(expiration);
    disposeGraph?.();
    disposeGraph = null;
    for (const selector of [
      "#doc-metrics",
      "#doc-answer",
      "#docPlot",
      "#doc-selection",
      "#doc-evidence",
    ]) {
      $(selector).replaceChildren();
    }
    $(".doc-graph-panel").classList.remove("full");
    $("#expand-doc-graph").textContent = "Expand";
    $("#focus-doc-path").hidden = true;
    $("#workspace").hidden = true;
    $("#doc-welcome").hidden = false;
    $("#download-evidence").disabled = true;
    $("#passage-dialog").close();
    $("#passage-text").textContent = "";
    $("#passage-title").textContent = "Source passage";
    $("#passage-meta").textContent = "";
  }
  function showWorkspace(data) {
    resetView();
    session = data.session;
    workspace = data;
    expiresAt = Date.now() + data.ttl_seconds * 1000;
    const token = session;
    expiration = setTimeout(() => {
      if (session === token) {
        resetView();
        buildStatus.textContent = "Workspace expired. Build a new index.";
      }
    }, data.ttl_seconds * 1000);
    $("#doc-welcome").hidden = true;
    $("#workspace").hidden = false;
    $("#session-note").textContent =
      (data.kind === "model_extracted"
        ? "AI-extracted relationships"
        : "Local evidence graph") +
      " · expires at " +
      new Date(expiresAt).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      });
    const metrics = $("#doc-metrics");
    for (const [label, value] of [
      ["Documents", data.stats.documents],
      ["Passages", data.stats.chunks],
      ["Nodes", data.stats.entities],
      ["Links", data.stats.relationships],
    ]) {
      const item = el("div", null, "doc-metric");
      item.append(el("strong", value.toLocaleString()), el("span", label));
      metrics.append(item);
    }
    $("#doc-summary").textContent = data.documents
      .map((d) => d.name + " (" + d.chunks + " passages)")
      .join(" · ");
    $("#doc-evidence").append(
      el("p", "Run a search to inspect ranked passages.", "foot"),
    );
    $("#doc-answer").hidden = true;
    $("#evidence-switch").hidden = true;
    $("#doc-question").value = sample
      ? "Which reservoir supports the plant operated by the company owned by Aster Holdings?"
      : "";
    graphView(
      data.graph.nodes.map((n) => n.name),
      data.graph.edges,
      "Collection graph",
    );
  }
  $("#build-index").onclick = async () => {
    if (locked) return;
    const ai = $("#extract-mode").value === "ai",
      key = ai ? keyInput.value.trim() : null;
    if (ai && !key) {
      $("#provider-settings").open = true;
      keyInput.focus();
      buildStatus.textContent =
        "Enter your Gemini key or select local graph construction.";
      return;
    }
    const old = session;
    running(true);
    buildStatus.textContent = ai
      ? "Parsing documents and extracting relationships… This can take a minute."
      : "Parsing documents and building the graph…";
    try {
      const body = sample
        ? { sample: true }
        : {
            files: await Promise.all(
              files.map(async (f) => ({ name: f.name, data: await base64(f) })),
            ),
          };
      if (key) body.gemini_key = key;
      const data = await api("index", "POST", body, null);
      if (old) await api("session", "DELETE", undefined, old).catch(() => {});
      showWorkspace(data);
      buildStatus.textContent =
        "Graph ready. " + data.stats.chunks + " passages indexed.";
    } catch (error) {
      buildStatus.textContent = error.message;
    } finally {
      running(false);
    }
  };
  $("#delete-workspace").onclick = async () => {
    if (!session || locked) return;
    running(true);
    try {
      await api("session", "DELETE");
      resetView();
      files = [];
      sample = false;
      keyInput.value = "";
      $("#doc-question").value = "";
      buildStatus.textContent = "Workspace deleted.";
    } catch (error) {
      buildStatus.textContent = "Could not confirm deletion. " + error.message;
    } finally {
      running(false);
    }
  };
  async function openPassage(cid) {
    const token = session,
      epoch = viewEpoch;
    const dialog = $("#passage-dialog");
    $("#passage-title").textContent = "Loading passage…";
    $("#passage-meta").textContent = "";
    $("#passage-text").textContent = "";
    if (!dialog.open) dialog.showModal();
    try {
      const c = await api("passage/" + encodeURIComponent(cid));
      if (epoch !== viewEpoch || token !== session) return;
      $("#passage-title").textContent = c.source;
      $("#passage-meta").textContent = locationLabel(c);
      $("#passage-text").textContent = c.text;
    } catch (error) {
      if (epoch === viewEpoch && token === session)
        $("#passage-title").textContent = error.message;
    }
  }
  function locationLabel(c) {
    return (
      (c.page == null ? "Extracted text" : "Page " + c.page) +
      " · characters " +
      c.start_char +
      "–" +
      c.end_char
    );
  }
  const relLabel = (edge) => edge.predicate.replaceAll("_", " ");
  function graphView(names, edges, title, focused = false) {
    disposeGraph?.();
    const plot = $("#docPlot"),
      selection = $("#doc-selection");
    plot.replaceChildren();
    selection.replaceChildren(
      el("p", "Select a node to inspect linked source passages."),
    );
    $("#doc-graph-title").textContent = title;
    const typed = edges.filter((e) => e.predicate !== "co_occurs_with");
    const links = focused || typed.length ? typed : edges;
    const endpoints = links.flatMap((e) => [e.source, e.target]);
    const nodes = [...new Set(focused ? names : [...endpoints, ...names])].slice(0, 12),
      set = new Set(nodes);
    const visible = links
      .filter((e) => set.has(e.source) && set.has(e.target))
      .slice(0, 20);
    const labels = new Map((workspace?.graph.nodes || []).map(n => [n.name, n.label || n.name]));
    const nameLabel = (name) => labels.get(name) || name;
    $("#graph-empty").hidden = !!nodes.length;
    $("#docCanvas .controls").hidden = !nodes.length;
    if (!nodes.length) return;
    const radius = Math.max(165, 32 * nodes.length);
    const layout = focused
      ? nodes.map((_, i) => [Math.floor(i / 2) % 2 === 0 ? (i % 2) * 340 : (1 - i % 2) * 340, Math.floor(i / 2) * 190])
      : nodes.map((_, i) =>
      nodes.length === 1
        ? [0, 0]
        : [
            radius * Math.cos((2 * Math.PI * i) / nodes.length - Math.PI / 2),
            radius *
              Math.sin((2 * Math.PI * i) / nodes.length - Math.PI / 2) *
              0.72,
          ],
    );
    disposeGraph = draw(
      nodes,
      visible.map((e) => ({
        ends: [e.source, e.target],
        label: relLabel(e) + (e.contested ? " (contested)" : ""),
        contested: !!e.contested,
        undirected: e.predicate === "co_occurs_with",
      })),
      {
        plot,
        layout,
        hideEdgeLabels: !focused && visible.length > 6,
        fullEdgeLabels: focused,
        labels: new Map(nodes.map((n) => [n, nameLabel(n)])),
        controls: $("#docCanvas .controls"),
        inspect: (name) => {
          selection.replaceChildren(el("strong", nameLabel(name)));
          for (const node of plot.querySelectorAll(".node"))
            node.setAttribute(
              "aria-pressed",
              String(node.dataset.name === name),
            );
          const matches = visible.filter(
            (e) => e.source === name || e.target === name,
          );
          if (!matches.length)
            selection.append(
              el(
                "p",
                "No visible links. Search for this term to retrieve passages.",
              ),
            );
          for (const edge of matches) {
            const line = el(
              "p",
              nameLabel(edge.source) +
                (edge.predicate === "co_occurs_with" ? " · " : " → ") +
                relLabel(edge) + (edge.contested ? " (contested)" : "") +
                (edge.predicate === "co_occurs_with" ? " · " : " → ") +
                nameLabel(edge.target),
            );
            for (const [i, cid] of edge.chunk_ids.slice(0, 3).entries())
              line.append(
                " ",
                action("Source " + (i + 1), () => openPassage(cid), "citation"),
              );
            selection.append(line);
          }
          selection.append(
            action("Search this term", () => {
              $("#doc-question").value = name;
              $("#doc-search").requestSubmit();
            }),
          );
        },
      },
    );
    if (focused) selection.append(el("p", "Only the cited relationships used to derive the answer are shown.", "foot"));
    else if (typed.length && links.length < edges.length)
      selection.append(el("p", "Co-mentions hidden in this view; they are retrieval hints, not facts. Included in evidence JSON.", "foot"));
    else if (!typed.length && edges.length)
      selection.append(el("p", "These links are co-mentions, not established relationships.", "foot"));
    if (names.length > nodes.length || links.length > visible.length)
      selection.append(
        el(
          "p",
          "Showing " +
            nodes.length +
            " nodes and " +
            visible.length +
            " links. Search a term for a focused view.",
          "foot",
        ),
      );
  }
  const graphPanel = $(".doc-graph-panel");
  const expandGraph = $("#expand-doc-graph");
  expandGraph.onclick = () => {
    const full = graphPanel.classList.toggle("full");
    expandGraph.textContent = full ? "Collapse" : "Expand";
  };
  graphPanel.onkeydown = (e) => {
    if (e.key === "Escape" && graphPanel.classList.contains("full"))
      expandGraph.click();
  };
  $("#show-overview").onclick = () => {
    if (workspace)
      graphView(
        workspace.graph.nodes.map((n) => n.name),
        workspace.graph.edges,
        "Collection graph",
      );
  };
  function showPath() {
    const reasoning = packet?.result.reasoning;
    if (reasoning?.status !== "supported" || !reasoning.steps?.length) return;
    const steps = reasoning.steps;
    graphView([steps[0].from, ...steps.map(s => s.to)],
      steps.map(s => ({source:s.source,target:s.target,predicate:s.predicate,chunk_ids:[s.chunk_id]})),
      "Cited reasoning path", true);
  }
  $("#focus-doc-path").onclick = showPath;
  function renderEvidence(run, baseline) {
    const pane = $("#doc-evidence");
    pane.replaceChildren(
      el(
        "p",
        run.evidence.length +
          " passages · " +
          (run.retrieval_seconds * 1000).toFixed(1) +
          " ms",
        "foot",
      ),
    );
    if (run.semantic_status && run.semantic_status !== "Not requested")
      pane.append(el("p", run.semantic_status, "foot"));
    if (run.retrieval_probes?.length) {
      const details = el("details");
      details.append(el("summary", run.query_planner || "Retrieval probes"));
      const list = el("ul");
      for (const q of run.retrieval_probes) list.append(el("li", q));
      details.append(list);
      pane.append(details);
    }
    if (run.retrieval_rounds?.length) {
      const details = el("details");
      details.append(el("summary", "Iterative retrieval · " + run.retrieval_rounds.length + " rounds"));
      for (const round of run.retrieval_rounds) {
        const passage = run.evidence.find(e => e.id === round.selected_chunk);
        const line = el("p", "Round " + round.round + (round.bridge ? " · via " + round.bridge : " · query relevance"));
        line.append(" ", action(passage?.source || "Read passage", () => openPassage(round.selected_chunk), "citation"));
        details.append(line);
        for (const probe of round.probes) details.append(el("p", "Probe: " + probe.query, "foot"));
      }
      details.append(el("p", "Mention links guide retrieval; they do not establish factual relationships.", "foot"));
      pane.append(details);
    }
    if (run.retrieval_bridges?.length) {
      const details = el("details");
      details.append(el("summary", "Mention-based evidence links"));
      for (const b of run.retrieval_bridges) {
        const line = el("p", b.mention + " · " + b.kind);
        line.append(" ", action("First passage", () => openPassage(b.from_chunk), "citation"),
          " ", action("Linked passage", () => openPassage(b.to_chunk), "citation"));
        details.append(line);
      }
      details.append(el("p", "Discovery hints only; not factual graph relationships.", "foot"));
      pane.append(details);
    }
    $("#retrieved-tab").setAttribute("aria-pressed", String(!baseline));
    $("#baseline-tab").setAttribute("aria-pressed", String(baseline));
    if (!run.evidence.length)
      pane.append(el("p", "No matching passages. Try a more specific query."));
    for (const [i, c] of run.evidence.entries()) {
      const row = el("article");
      row.append(
        el("h3", i + 1 + ". " + c.source),
        el("p", c.text),
        el("small", locationLabel(c), "foot"),
      );
      const reasons = el("details");
      reasons.append(
        el("summary", "Score " + c.score.toFixed(3)),
        el("p", c.reasons.join(" · ")),
      );
      row.append(
        reasons,
        action("Read passage", () => openPassage(c.id), "citation"),
      );
      pane.append(row);
    }
  }
  $("#retrieved-tab").onclick = () => {
    if (packet) renderEvidence(packet.result, false);
  };
  $("#baseline-tab").onclick = () => {
    if (packet) renderEvidence(packet.baseline, true);
  };
  function renderResult(data) {
    packet = data;
    const run = data.result,
      panel = $("#doc-answer");
    panel.hidden = false;
    const trace = run.reasoning;
    const supported = trace?.status === "supported";
    panel.replaceChildren();
    if (supported) {
      panel.append(el("h2", "Evidence-backed relationship answer"));
      panel.append(el("p", trace.answer, "path-answer"));
      const list = el("ol", null, "path-steps");
      for (const step of trace.steps) {
        const item = el("li");
        item.append(el("p", step.quote), action(step.document + (step.page ? " · p. " + step.page : ""), () => openPassage(step.chunk_id), "citation"));
        list.append(item);
      }
      panel.append(list, el("p", trace.note, "foot"));
    } else if (trace && trace.status !== "unsupported") {
      panel.append(el("h2", "No complete supported path"), el("p", trace.note));
    }
    if (run.generation === "live") panel.append(el("h2", run.mode === "Span-verified graph" ? "Gemini synthesis · exact source spans" : run.mode === "Iterative graph" ? "Gemini synthesis · checked evidence chain" : "Gemini synthesis"));
    else if (!supported && (!trace || trace.status === "unsupported")) panel.append(el("h2", "Retrieved evidence"));

    if (run.status === "error") {
      const messages = {
        authentication: "Gemini rejected authorization. Check that your Google Gemini API key is active and permitted to use the model.",
        bad_request: "Gemini rejected the request (HTTP 400). Check the API key and configured model.",
        model_unavailable: "Gemini model unavailable (HTTP 404). Check GEMINI_MODEL in the local server configuration.",
        quota: "Gemini quota or rate limit reached (HTTP 429). Check your provider quota before retrying.",
        provider_unavailable: "Gemini is temporarily unavailable. Try again later.",
        network: "Could not reach Gemini or the request timed out. Check your connection.",
        invalid_response: "Gemini did not return a complete structured response.",
        invalid_citations: "The generated response failed validation.",
      };
      panel.append(
        el("p", "Answer generation failed. Retrieved evidence remains available."),
        el("p", Object.hasOwn(messages, run.error_code) ? messages[run.error_code] : "Gemini could not complete the request."),
      );
    } else if (run.answer?.abstain)
      panel.append(
        el("p", "Insufficient evidence."),
        el("p", run.answer.reason),
      );
    else if (run.answer?.claims?.length) {
      if (run.answer.target) panel.append(el("p", run.answer.target, "path-answer"));
      for (const claim of run.answer.claims) {
        const text = el("p", (claim.id ? claim.id + " · " : "") + claim.text);
        for (const cid of claim.citation_ids) {
          const c = run.evidence.find((e) => e.id === cid);
          if (c)
            text.append(
              " ",
              action(
                c.source + (c.page ? " · p. " + c.page : ""),
                () => openPassage(cid),
                "citation",
              ),
            );
        }
        panel.append(text);
        if (claim.dependencies?.length)
          panel.append(el("p", "Linked to " + claim.dependencies.map(d => d.id + " via " + d.bridge).join("; "), "foot"));
        if (claim.quotes?.length) {
          const quotes = el("details");
          quotes.append(el("summary", "Verbatim supporting quotes"));
          for (const quote of claim.quotes) quotes.append(el("p", quote.text));
          panel.append(quotes);
        }
      }
      panel.append(
        el(
          "p",
          run.answer.verification_version ? "Exact quote and dependency checks passed, followed by model review of each claim and the complete answer. This is not independent fact-checking." : "Model-generated claims passed exact quote checks and a second model review. This is not independent fact-checking; inspect the source passages.",
          "foot",
        ),
      );
    } else if (!supported && (!trace || trace.status === "unsupported"))
      panel.append(
        el(
          "p",
          run.evidence.length
            ? (trace?.status === "unsupported"
                ? "The local reader could not match this question to a supported relationship. Review the passages below. They may still contain the answer."
                : "Inspect the ranked passages and graph. Enable Gemini to request a synthesized answer.")
            : "No matching evidence was retrieved.",
        ),
      );
    if (!run.answer && data.highlights?.length) {
      panel.append(el("h3", "Matching sentences · verbatim"));
      for (const quote of data.highlights) {
        const line = el("p", quote.text);
        line.append(
          " ",
          action(
            quote.source + (quote.page ? " · p. " + quote.page : ""),
            () => openPassage(quote.id),
            "citation",
          ),
        );
        panel.append(line);
      }
    }
    if (run.verification_diagnostics?.code) {
      const diagnostics = el("details");
      diagnostics.append(el("summary", "Verification diagnostics"));
      const d = run.verification_diagnostics;
      diagnostics.append(el("p", "Stage: " + d.stage + " · Outcome: " + d.code, "foot"));
      if (Array.isArray(d.missing_anchors) && d.missing_anchors.length) diagnostics.append(el("p", "Missing named references: " + d.missing_anchors.join(", "), "foot"));
      diagnostics.append(el("p", "This describes the last completed or rejected verification step, not independent proof of answer correctness.", "foot"));
      panel.append(diagnostics);
    }
    panel.append(el("p", "Question: " + run.query, "foot"));
    $("#evidence-switch").hidden = false;
    $("#retrieved-tab").textContent = run.mode;
    renderEvidence(run, false);
    const nodes = [...new Set(run.edges.flatMap((e) => [e.source, e.target]))];
    $("#focus-doc-path").hidden = !supported;
    if (supported) showPath();
    else graphView(nodes, run.edges, "Retrieved graph");
    $("#download-evidence").disabled = false;
  }
  $("#retrieval-mode").onchange = () => {
    const adaptive = $("#retrieval-mode").value === "Adaptive graph";
    $("#adaptive-note").hidden = !adaptive;
    $("#iterative-note").hidden = $("#retrieval-mode").value !== "Iterative graph";
    $("#span-note").hidden = $("#retrieval-mode").value !== "Span-verified graph";
  };
  $("#doc-search").onsubmit = async (e) => {
    e.preventDefault();
    if (!session || locked) return;
    const question = $("#doc-question").value.trim();
    if (!question) return;
    const key = $("#generate-answer").checked ? keyInput.value.trim() : null;
    if ($("#generate-answer").checked && !key) {
      $("#provider-settings").open = true;
      keyInput.focus();
      searchStatus.textContent =
        "Enter your own Gemini key or disable answer generation.";
      return;
    }
    const token = session;
    running(true);
    searchStatus.textContent = key
      ? "Retrieving and generating a cited answer…"
      : "Retrieving evidence and checking relationship paths…";
    try {
      const body = {
        question,
        mode: $("#retrieval-mode").value,
        top_k: Number($("#doc-top-k").value),
      };
      if (key) body.gemini_key = key;
      const data = await api("search", "POST", body, token);
      if (session !== token) return;
      renderResult(data);
      searchStatus.textContent = data.result.status === "error"
        ? "Evidence retrieved. Gemini generation failed; see details below."
        : "Search complete.";
    } catch (error) {
      searchStatus.textContent = error.message;
      if (!session)
        buildStatus.textContent = "Workspace expired. Build a new index.";
    } finally {
      running(false);
    }
  };
  $("#download-evidence").onclick = () => {
    if (!packet) return;
    const file = new Blob([JSON.stringify(packet, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(file);
    const a = el("a");
    a.href = url;
    a.download = "graphrag-document-evidence.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  // Never store the capability or key in cookies or localStorage.
  window.addEventListener("pagehide", () => {
    if (session)
      fetch("/documents/session", {
        method: "DELETE",
        headers: { "X-Document-Session": session },
        keepalive: true,
      }).catch(() => {});
    resetView();
    keyInput.value = "";
    files = [];
    sample = false;
    renderFiles();
  });
  renderFiles();
}
