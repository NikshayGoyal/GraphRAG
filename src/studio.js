const $ = (selector) => document.querySelector(selector);
const all = (selector) => Array.from(document.querySelectorAll(selector));
const root = document.documentElement;
function theme(light) {
  root.dataset.theme = light ? "light" : "dark";
  $("#theme use").setAttribute("href", light ? "#moon" : "#sun");
  $("#theme").setAttribute(
    "aria-label",
    light ? "Use dark theme" : "Use light theme",
  );
}
theme(root.dataset.theme === "light");
$("#theme").onclick = () => {
  theme(root.dataset.theme !== "light");
  try {
    localStorage.setItem("gr-theme", root.dataset.theme);
  } catch {}
};

if ($("#plot")) {
  $("#examples").onclick = () => $("#samples").showModal();
  function read(name) {
    all("#reports details").forEach((d) => (d.open = d.id === name));
    $("#reader").showModal();
    $("#reader").scrollTop = 0;
  }
  $(".corpus").onclick = () => read();
  all("[data-report]").forEach(
    (btn) => (btn.onclick = () => read(btn.dataset.report)),
  );
  function selectTab(index) {
    all(".tabs button").forEach((b, i) =>
      b.setAttribute("aria-pressed", String(i === index)),
    );
    all(".right section").forEach((s, i) => (s.hidden = i !== index));
  }
  selectTab(0);
  all(".tabs button").forEach((btn, i) => (btn.onclick = () => selectTab(i)));
  const field = $("textarea");
  function resize() {
    field.style.height = "auto";
    field.style.height = field.scrollHeight + "px";
  }
  field.oninput = resize;
  field.onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      field.form.requestSubmit();
    }
  };
  window.addEventListener("resize", resize);
  resize();
  $(".search").onsubmit = () => {
    if (!$("#research").hidden) return false;
    $(".primary span").textContent = "Searching…";
    $(".primary").setAttribute("aria-busy", "true");
  };
  window.addEventListener("pageshow", () => {
    $(".primary span").textContent = $("#research")?.hidden
      ? "Search"
      : "Research";
    $(".primary").removeAttribute("aria-busy");
  });
  const edges = all("#edges li").map((li) => ({
    ends: li.dataset.ends.split("|"),
    label: li.textContent,
    id: li.dataset.source,
  }));
  const names = [...new Set(edges.flatMap((e) => e.ends))];
  $("#count").textContent =
    names.length + " entities  /  " + edges.length + " links";
  $("#empty").hidden = !!names.length;
  $(".controls").style.display = names.length ? "flex" : "none";
  if (names.length) draw(names, edges);
  const panel = $("#panel");
  function expand() {
    const full = panel.classList.toggle("full");
    $("#expand").title = full ? "Exit expanded view" : "Expand graph";
    $("#expand").setAttribute("aria-label", $("#expand").title);
    document.body.style.overflow = full ? "hidden" : "";
  }
  $("#expand").onclick = expand;
  document.addEventListener("keydown", (e) => {
    if (
      e.key === "Escape" &&
      panel.classList.contains("full") &&
      !document.querySelector("dialog[open]")
    )
      expand();
  });
}

// The coordinates describe the public fixture only. Retrieval determines visibility.
function draw(names, edges, external) {
  const positions = {
    "ASTER HOLDINGS": [0, 150, "company", "accent"],
    "BOREAL COMPONENTS": [213, 40, "company", "accent"],
    "CEDAR PLANT": [437, 172, "plant", "blue"],
    "ECHO RESERVOIR": [663, 48, "water", "teal"],
    DROUGHT: [704, 325, "risk", "gold"],
    "DELTA REGION": [287, 345, "place", "pink"],
    "FALCON LOGISTICS": [-55, -90, "company", "accent"],
    "FUEL-PRICE VOLATILITY": [-180, 327, "risk", "gold"],
    "GROVE FOODS": [230, 565, "company", "accent"],
    "HARBOR SOFTWARE": [220, -333, "company", "accent"],
    "ACCOUNTING SOFTWARE": [480, -273, "file", "blue"],
    "EMPLOYEE RETENTION": [-40, -345, "risk", "gold"],
  };
  const compact = window.matchMedia("(max-width: 600px)").matches;
  if (compact) {
    const layout = [
      [0, 0],
      [260, 0],
      [0, 197],
      [260, 197],
      [260, 394],
      [0, 394],
      [260, -197],
      [0, -197],
      [130, 590],
      [130, -590],
      [0, -393],
      [260, -393],
    ];
    Object.values(positions).forEach((point, index) =>
      point.splice(0, 2, ...layout[index]),
    );
  }
  if (external) {
    const coords =
      external.layout ||
      (external.chain
        ? names.map((_, i) =>
            compact ? [0, i * 210] : [i * 285, i % 2 ? -75 : 85],
          )
        : compact
          ? [
              [0, 0],
              [-150, -235],
              [150, -235],
              [-150, 235],
              [150, 235],
            ]
          : [
              [0, 0],
              [-330, -140],
              [330, -140],
              [-330, 140],
              [330, 140],
            ]);
    names.forEach((key, i) => {
      positions[key] = [
        ...coords[i],
        i ? "file" : "network",
        i ? "teal" : "accent",
      ];
    });
  }
  const plot = external ? external.plot : $("#plot");
  function create(parent, tag, attrs, label) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs))
      el.setAttribute(key, value);
    if (label) el.textContent = label;
    parent.append(el);
    return el;
  }
  const layer = create(plot, "g", {});
  const marker = create(create(plot, "defs", {}), "marker", {
    id: external ? "publicTip" : "tip",
    viewBox: "0 0 9 9",
    markerWidth: 6,
    markerHeight: 6,
    refX: 8,
    refY: 4.5,
    orient: "auto",
  });
  create(marker, "path", { d: "M0 0L9 4.5L0 9Z", fill: "var(--accent)" });
  const title = (n) =>
    external
      ? external.labels.get(n)
      : n.toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
  function inspect(name) {
    if (external) return external.inspect(name);
    const matches = edges.filter((e) => e.ends.includes(name));
    all("#plot .node").forEach((n) =>
      n.setAttribute("aria-pressed", String(n.dataset.name === name)),
    );
    const box = $("#inspect");
    box.textContent = title(name);
    for (const id of new Set(matches.map((e) => e.id))) {
      const original = all(".right article")
        .find((a) => a.dataset.id === id)
        .querySelector(".doc");
      const button = document.createElement("button");
      button.textContent = original.textContent.trim().slice(2).trim();
      button.onclick = () => original.click();
      box.append(button);
    }
  }
  for (const {
    ends: [s, t],
    label,
    undirected,
    contested,
  } of edges) {
    const [x, y] = positions[s],
      [a, b] = positions[t];
    if (s === t) continue;
    const len = Math.hypot(a - x, b - y),
      dx = (a - x) / len,
      dy = (b - y) / len;
    const path =
      "M" +
      (x + dx * 38) +
      " " +
      (y + dy * 38) +
      " L" +
      (a - dx * 41) +
      " " +
      (b - dy * 41);
    create(layer, "path", {
      d: path,
      stroke: "var(--accent)",
      opacity: 0.62,
      "stroke-dasharray": undirected || contested ? "5 5" : "none",
      "stroke-width": 2,
      "marker-end":
        undirected || external?.undirected
          ? "none"
          : external
            ? "url(#publicTip)"
            : "url(#tip)",
    });
    if (!undirected && !contested) create(layer, "path", {
      d: path,
      stroke: "var(--accent)",
      "stroke-width": 3,
      "stroke-linecap": "round",
      class: "flow",
    });
    if (external?.hideEdgeLabels) continue;
    const mx = (x + a) / 2,
      my = (y + b) / 2 + (compact && a === x ? 16 : 0);
    const caption = !external?.fullEdgeLabels && label.length > 17 ? label.slice(0, 16) + "…" : label;
    const w = caption.length * 8 + 24;
    create(layer, "rect", {
      x: mx - w / 2,
      y: my - 14,
      width: w,
      height: 28,
      rx: 9,
      fill: "var(--map)",
      stroke: "var(--line)",
    });
    create(layer, "text", { x: mx, y: my + 5, class: "edge" }, caption);
  }
  for (const name of names) {
    const [x, y, icon, color] = positions[name];
    const g = create(layer, "g", {
      transform: "translate(" + x + " " + y + ")",
      class: "node",
      role: "button",
      tabindex: 0,
      "aria-label": title(name),
      "aria-pressed": "false",
      "data-name": name,
      style: "color:var(--" + color + ")",
    });
    create(g, "circle", { r: 40, fill: "currentColor", opacity: 0.09 });
    create(g, "circle", {
      r: 33,
      fill: "var(--map)",
      stroke: "currentColor",
      "stroke-width": 1.8,
      class: "orb",
    });
    create(g, "circle", { r: 32, fill: "currentColor", opacity: 0.16 });
    create(g, "use", {
      href: "#" + icon,
      x: -15,
      y: -15,
      width: 30,
      height: 30,
    });
    create(
      g,
      "text",
      {
        y:
          !compact && ["BOREAL COMPONENTS", "ECHO RESERVOIR"].includes(name)
            ? -48
            : 62,
      },
      external && title(name).length > 21
        ? title(name).slice(0, 20) + "…"
        : title(name),
    );
    g.onclick = () => inspect(name);
    g.onkeydown = (e) => {
      if (["Enter", " "].includes(e.key)) {
        e.preventDefault();
        inspect(name);
      }
    };
  }
  const xs = names.map((n) => positions[n][0]),
    ys = names.map((n) => positions[n][1]);
  const minX = Math.min(...xs),
    maxX = Math.max(...xs),
    minY = Math.min(...ys),
    maxY = Math.max(...ys);
  let scale, tx, ty, drag;
  function update() {
    layer.setAttribute(
      "transform",
      "translate(" + tx + " " + ty + ") scale(" + scale + ")",
    );
  }
  function fit() {
    scale = Math.min(
      1.35,
      plot.clientWidth / (maxX - minX + 206),
      (plot.clientHeight - 98) / (maxY - minY + 140),
    );
    tx = (plot.clientWidth - scale * (minX + maxX)) / 2;
    ty = (plot.clientHeight - 14 - scale * (minY + maxY + 8)) / 2;
    update();
  }
  function zoom(factor) {
    const next = Math.max(0.24, Math.min(3, scale * factor));
    tx = ((tx - plot.clientWidth / 2) * next) / scale + plot.clientWidth / 2;
    ty = ((ty - plot.clientHeight / 2) * next) / scale + plot.clientHeight / 2;
    scale = next;
    update();
  }
  const control = (id) =>
    external ? external.controls.querySelector("." + id) : $("#" + id);
  control("fit").onclick = fit;
  control("plus").onclick = () => zoom(1.3);
  control("minus").onclick = () => zoom(1 / 1.3);
  plot.onpointerdown = (e) => {
    if (e.target.closest(".node")) return;
    plot.setPointerCapture(e.pointerId);
    drag = [e.clientX - tx, e.clientY - ty];
  };
  plot.onpointermove = (e) => {
    if (!drag) return;
    tx = e.clientX - drag[0];
    ty = e.clientY - drag[1];
    update();
  };
  plot.onlostpointercapture = () => (drag = null);
  const observer = new ResizeObserver(fit);
  observer.observe(plot);
  fit();
  return () => observer.disconnect();
}
