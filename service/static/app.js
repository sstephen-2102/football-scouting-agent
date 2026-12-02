const ARTIFACT_FOR_PAGE = {
  archetypes: "archetypes",
  forecast: "forecast",
  experiments: "scores",
  scores: "scores",
  search: "search",
  squad: "squad",
  policy: "policy",
  simplex: "simplex",
  sensitivity: "sensitivity",
};

const cache = {};

async function api(path, options) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options && options.headers) },
    ...options,
  });
  let body = {};
  try {
    body = await response.json();
  } catch (_error) {
    body = {};
  }
  return { ok: response.ok, status: response.status, body };
}

function detail(body) {
  return body.detail || body;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function notReadyCard(info) {
  const row = info.detail || info;
  return (
    `<div class="empty"><h3>Not ready</h3>` +
    `<p>Missing artifact <code>${escapeHtml(row.artifact || "unknown")}</code> ` +
    `(owner: ${escapeHtml(row.owner || "unassigned")}).</p>` +
    `<p>Run <code>${escapeHtml(row.producer || "python -m src.pipeline status")}</code>, then retry.</p></div>`
  );
}

function resultCard(title, payload) {
  return (
    `<div class="result"><h3>${escapeHtml(title)}</h3>` +
    `<pre>${escapeHtml(JSON.stringify(payload, null, 2))}</pre></div>`
  );
}

async function loadCore() {
  if (!cache.meta) {
    cache.meta = (await api("/v1/meta")).body;
    cache.agent = (await api("/v1/agent")).body;
    cache.status = (await api("/v1/status")).body;
  }
  return cache;
}

function currentPage() {
  const hash = window.location.hash.replace(/^#\/?/, "");
  return hash || "dashboard";
}

function showPage(name) {
  document.querySelectorAll(".page").forEach((node) => {
    const active = node.id === `page-${name}`;
    node.classList.toggle("active", active);
    node.hidden = !active;
  });
  document.querySelectorAll(".nav-group a").forEach((link) => {
    link.classList.toggle("active", link.dataset.page === name);
  });
}

function renderDashboard(core) {
  const artifacts = core.status.artifacts || {};
  const ready = Object.values(artifacts).filter((row) => row.ready).length;
  const total = Object.keys(artifacts).length;
  document.getElementById("dash-metrics").innerHTML = [
    ["Snapshot", core.meta.snapshot_date],
    ["Artifacts ready", `${ready} / ${total}`],
    ["Min appearances", core.meta.min_appearances],
    ["Leagues", core.meta.big5.join(" · ")],
  ]
    .map(
      ([label, value]) =>
        `<div class="metric"><div class="label">${escapeHtml(label)}</div>` +
        `<div class="value">${escapeHtml(value)}</div></div>`,
    )
    .join("");

  document.getElementById("dash-artifacts").innerHTML = Object.entries(artifacts)
    .map(
      ([name, row]) =>
        `<tr><td>${escapeHtml(name)}</td>` +
        `<td class="${row.ready ? "ready" : "missing"}">${row.ready ? "ready" : "missing"}</td>` +
        `<td>${escapeHtml(row.owner)}</td></tr>`,
    )
    .join("");

  document.getElementById("dash-disclaimer").innerHTML =
    `<h3>Methodology notes</h3><p>${escapeHtml(core.agent.disclaimer)}</p>` +
    `<p>Negative results are in scope. This lab does not recommend buying or selling players.</p>`;
}

function renderAgent(core) {
  const peas = core.agent.peas || {};
  document.getElementById("peas-cards").innerHTML = Object.entries(peas)
    .map(
      ([key, value]) =>
        `<div class="card"><h2>${escapeHtml(key)}</h2><p>${escapeHtml(value)}</p></div>`,
    )
    .join("");
  document.getElementById("dimension-rows").innerHTML = Object.entries(
    core.agent.dimensions || {},
  )
    .map(
      ([axis, text]) =>
        `<tr><td>${escapeHtml(axis)}</td><td>${escapeHtml(text)}</td></tr>`,
    )
    .join("");
}

function renderData(core) {
  document.getElementById("data-metrics").innerHTML = [
    ["Dataset", core.meta.dataset],
    ["Train seasons", core.meta.train_seasons.join(", ")],
    ["Validation", core.meta.val_seasons.join(", ")],
    ["Test", core.meta.test_seasons.join(", ")],
  ]
    .map(
      ([label, value]) =>
        `<div class="metric"><div class="label">${escapeHtml(label)}</div>` +
        `<div class="value">${escapeHtml(value)}</div></div>`,
    )
    .join("");
}

function artifactBanner(page, core) {
  const name = ARTIFACT_FOR_PAGE[page];
  if (!name) return;
  const row = core.status.artifacts[name];
  const host = document.getElementById(`${page}-status`);
  if (!host || !row) return;
  if (row.ready) {
    host.innerHTML = `<div class="result"><h3>Artifact ready</h3><p><code>${escapeHtml(row.path)}</code></p></div>`;
    return;
  }
  host.innerHTML = notReadyCard({ ...row, artifact: name });
}

function parseIds(raw) {
  return raw
    .split(/[,\s]+/)
    .map((item) => Number(item.trim()))
    .filter((item) => Number.isInteger(item) && item > 0);
}

function metricCards(rows) {
  return rows
    .map(
      ([label, value]) =>
        `<div class="metric"><div class="label">${escapeHtml(label)}</div>` +
        `<div class="value">${escapeHtml(value)}</div></div>`,
    )
    .join("");
}

function tableHtml(columns, rows) {
  const head = `<tr>${columns.map((name) => `<th>${escapeHtml(name)}</th>`).join("")}</tr>`;
  const body = rows
    .map((row) => `<tr>${row.map((cell) => `<td>${escapeHtml(cell)}</td>`).join("")}</tr>`)
    .join("");
  return { head, body };
}

function millions(value, digits = 1) {
  return value === null || value === undefined ? "-" : (value / 1e6).toFixed(digits);
}

function showNotReady(page, response) {
  document.getElementById(`${page}-body`).hidden = true;
  if (response.status === 503) {
    document.getElementById(`${page}-status`).innerHTML = notReadyCard(detail(response.body));
  } else {
    document.getElementById(`${page}-status`).innerHTML = resultCard("Error", response.body);
  }
}

async function renderSimplex() {
  const response = await api("/v1/simplex");
  if (!response.ok) return showNotReady("simplex", response);
  const demo = response.body;
  const names = demo.variables;
  document.getElementById("simplex-body").hidden = false;
  document.getElementById("simplex-metrics").innerHTML = metricCards([
    ["Status", demo.solver_status],
    ["Objective value", Number(demo.objective_value).toFixed(2)],
    ["Pivots", demo.pivots],
  ]);
  const term = (coefs) =>
    coefs
      .map((coef, index) => (coef ? `${coef}·${names[index]}` : null))
      .filter(Boolean)
      .join(" + ");
  document.getElementById("simplex-story").textContent = demo.story;
  document.getElementById("simplex-objective").textContent = `Maximise ${term(demo.objective)}, subject to:`;
  document.getElementById("simplex-constraints").innerHTML = demo.constraints
    .map((row) => `<li>${escapeHtml(term(row.coefficients))} ≤ ${escapeHtml(row.rhs)} (${escapeHtml(row.label)})</li>`)
    .join("");
  document.getElementById("simplex-optimum").textContent =
    "Optimum: " + names.map((name, index) => `${name} = ${demo.x[index]}`).join(", ");

  const history = demo.tableau_history;
  const slacks = Array.from({ length: history[0][0].length - names.length - 1 }, (_, i) => `s${i + 1}`);
  const columns = ["", ...names, ...slacks, "RHS"];
  const labels = [...demo.constraints.map((row) => row.label), "objective row (z)"];
  const slider = document.getElementById("simplex-step");
  slider.max = history.length - 1;
  const draw = () => {
    const step = Number(slider.value);
    document.getElementById("simplex-step-label").textContent = step;
    const rows = history[step].map((row, index) => [labels[index], ...row.map((v) => Number(v).toFixed(2))]);
    const table = tableHtml(columns, rows);
    document.getElementById("simplex-head").innerHTML = table.head;
    document.getElementById("simplex-rows").innerHTML = table.body;
    document.getElementById("simplex-hint").textContent =
      step < history.length - 1
        ? "A negative value in the objective row means that column can still raise the objective."
        : "No negative values left in the objective row, so this tableau is optimal.";
  };
  slider.oninput = draw;
  draw();
}

async function renderSensitivity() {
  const response = await api("/v1/sensitivity");
  if (!response.ok) return showNotReady("sensitivity", response);
  const { budget, caps, budget_figure_url: budgetFigure, cap_figure_url: capFigure } = response.body;
  document.getElementById("sensitivity-body").hidden = false;
  const minimum = budget.map((row) => row.min_feasible_budget_eur).find((v) => v !== null);
  const feasible = budget.filter((row) => row.mip_status === "optimal").length;
  const mostBought = Math.max(...budget.map((row) => row.greedy_n_players));
  document.getElementById("sensitivity-metrics").innerHTML = metricCards([
    ["Cheapest legal XI", minimum === undefined ? "n/a" : `€${millions(minimum)}M`],
    ["Budgets with a feasible MIP", `${feasible} / ${budget.length}`],
    ["Most players greedy bought", `${mostBought} / 11`],
  ]);
  document.getElementById("sensitivity-budget-figure").src = budgetFigure;
  const budgetTable = tableHtml(
    ["Budget (€M)", "MIP status", "MIP players", "MIP quality (€M)", "Greedy players", "Greedy quality (€M)", "Comparable", "Gap (€M)"],
    budget.map((row) => [
      millions(row.budget_eur, 0), row.mip_status, row.mip_n_players, millions(row.mip_quality),
      row.greedy_n_players, millions(row.greedy_quality), row.comparable ? "yes" : "no", millions(row.quality_gap),
    ]),
  );
  document.getElementById("sensitivity-budget-head").innerHTML = budgetTable.head;
  document.getElementById("sensitivity-budget-rows").innerHTML = budgetTable.body;

  const capImage = document.getElementById("sensitivity-cap-figure");
  capImage.hidden = caps.length === 0;
  if (caps.length) capImage.src = capFigure;
  const capTable = tableHtml(
    ["Node cap", "BFS quality (€M)", "BFS hit cap", "A* quality (€M)", "A* hit cap"],
    caps.map((row) => [row.expansion_cap, millions(row.bfs_quality), row.bfs_hit_cap ? "yes" : "no", millions(row.astar_quality), row.astar_hit_cap ? "yes" : "no"]),
  );
  document.getElementById("sensitivity-cap-head").innerHTML = capTable.head;
  document.getElementById("sensitivity-cap-rows").innerHTML = capTable.body;
}

function wireForms() {
  document.getElementById("scores-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const playerId = event.target.player_id.value;
    const response = await api(`/v1/scores/${playerId}`);
    const host = document.getElementById("scores-result");
    host.innerHTML = response.ok
      ? resultCard("Score", response.body)
      : response.status === 503
        ? notReadyCard(detail(response.body))
        : resultCard("Error", response.body);
  });

  document.getElementById("search-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const ids = parseIds(event.target.shortlist.value);
    const response = await api("/v1/search/xi", {
      method: "POST",
      body: JSON.stringify({
        club_id: Number(event.target.club_id.value),
        season: Number(event.target.season.value),
        shortlist_player_ids: ids,
      }),
    });
    const host = document.getElementById("search-result");
    host.innerHTML = response.ok
      ? resultCard("XI search", response.body)
      : response.status === 503
        ? notReadyCard(detail(response.body))
        : resultCard("Error", response.body);
  });

  document.getElementById("squad-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const response = await api("/v1/squad/allocate", {
      method: "POST",
      body: JSON.stringify({
        club_id: Number(event.target.club_id.value),
        season: Number(event.target.season.value),
        budget_eur: Number(event.target.budget_eur.value),
      }),
    });
    const host = document.getElementById("squad-result");
    host.innerHTML = response.ok
      ? resultCard("Allocation", response.body)
      : response.status === 503
        ? notReadyCard(detail(response.body))
        : resultCard("Error", response.body);
  });

  document.getElementById("policy-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const response = await api("/v1/policy/bid", {
      method: "POST",
      body: JSON.stringify({
        player_id: Number(event.target.player_id.value),
        remaining_budget_eur: Number(event.target.remaining_budget_eur.value),
        position_hole: event.target.position_hole.value,
      }),
    });
    const host = document.getElementById("policy-result");
    host.innerHTML = response.ok
      ? resultCard("Policy", response.body)
      : response.status === 503
        ? notReadyCard(detail(response.body))
        : resultCard("Error", response.body);
  });
}

async function render() {
  const page = currentPage();
  showPage(page);
  const core = await loadCore();
  renderDashboard(core);
  renderAgent(core);
  renderData(core);
  Object.keys(ARTIFACT_FOR_PAGE).forEach((name) => artifactBanner(name, core));
  if (page === "simplex") await renderSimplex();
  if (page === "sensitivity") await renderSensitivity();
}

window.addEventListener("hashchange", render);
wireForms();
render();
